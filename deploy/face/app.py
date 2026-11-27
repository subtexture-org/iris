"""face — find every face in an image and fingerprint it, on katoptron's CPU.

    POST /face      image=<file> [affect=true]  → {"faces":[…],"width","height"} + provenance
    GET  /healthz                        → 200 once the models are loaded, 503 before

One entry per face found, largest first; `faces` is [] when there are none:

    {"bbox": [x1, y1, x2, y2],           pixels, floats
     "score": 0.87,                      detector confidence
     "kps": [[x, y] × 5],                left eye, right eye, nose, mouth left, mouth right
     "landmark_2d_106": [[x, y] × 106],  face outline, brows, eyes, nose, lips
     "landmark_3d_68": [[x, y, z] × 68],
     "pose": [pitch, yaw, roll],         degrees
     "age": 39, "sex": "M",              estimates; rough on renders
     "embedding": [512 floats]}          L2-normalised ArcFace vector: cosine = dot product,
                                         same person ≳ 0.4

With affect=true (off by default, so existing callers see no change) each face also gets
facial expression, read from the face's own box (clipped to the image, no margin, RGB,
resized to 224x224 bilinear, ImageNet mean/std, exactly as the HSEmotion package does):

     "affect": {"valence": 0.41,         HSEmotion regression outputs, roughly -1..1
                "arousal": 0.12,
                "expression": {"anger": p, "contempt": p, "disgust": p, "fear": p,
                               "happiness": p, "neutral": p, "sadness": p, "surprise": p},
                                         softmax of the 8 logits, sums to 1
                "features": [1280 floats], raw, unnormalised: the network's pooled
                                         features just before its classifier, for a
                                         projection decided later (Punctum face-affect-v1)
                "crop": [w, h]}          pixel size of the box it read; tiny faces read badly

Added 2026-11-26 for Punctum (goodlux; research use, see licences below).

Errors follow Pan's perception contract (pan/docs/2026_10_08_PAN_PERCEPTION_CONTRACT.md):
422 when the image cannot be decoded, 500 when the model fails on a readable image, 503
while loading.

Models: InsightFace `buffalo_l` (SCRFD-10G detector, ArcFace R50 trained on WebFace600K,
106/68-point landmarks, gender-age), kept in deploy/face/models. The code is MIT, the
models are licensed for non-commercial research only.
Affect model: HSEmotion `enet_b0_8_va_mtl` (Savchenko, EfficientNet-B0 multi-task: 8
expressions + valence + arousal), deploy/face/models/hsemotion/enet_b0_8_va_mtl.onnx,
16 MB, sha256 c43e056a…e812, from github.com/HSE-asavchenko/face-emotion-recognition.
The code is Apache-2.0; the weights are trained on AffectNet, whose terms are research /
non-commercial only. The `features` output is added to the graph at load time (the
GlobalAveragePool→Flatten tensor feeding the final Gemm); the file on disk is unchanged.

Run on katoptron (Intel i9-9900K, onnxruntime CPU), from deploy/face:
    .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1220
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

app = FastAPI(title="face", description="face detection + recognition on CPU")

MODEL_PACK = os.environ.get("FACE_MODEL_PACK", "buffalo_l")
MODEL_ROOT = os.environ.get("FACE_MODEL_ROOT", str(Path(__file__).parent / "models"))
DET_SIZE = int(os.environ.get("FACE_DET_SIZE", "640"))
PROVIDER = os.environ.get("FACE_PROVIDER", "katoptron")
AFFECT_MODEL = "hsemotion/enet_b0_8_va_mtl"
AFFECT_FILE = Path(MODEL_ROOT) / "hsemotion" / "enet_b0_8_va_mtl.onnx"
AFFECT_FEATURES = "onnx::Gemm_952"                    # pooled 1280-d, input to the classifier
EXPRESSIONS = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
_PROVENANCE = {"model": f"insightface/{MODEL_PACK}", "precision": "fp32-onnx-cpu",
               "provider": PROVIDER}

_lock = threading.Lock()
_model = None
_affect = None
_boot_error: Optional[str] = None


def _log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} face: {msg}", file=sys.stderr, flush=True)


def _boot() -> None:
    global _model, _affect, _boot_error
    try:
        import onnx
        import onnxruntime as ort
        from insightface.app import FaceAnalysis
        t = time.time()
        fa = FaceAnalysis(name=MODEL_PACK, root=MODEL_ROOT, providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=-1, det_size=(DET_SIZE, DET_SIZE))
        g = onnx.load(str(AFFECT_FILE))
        g.graph.output.append(onnx.helper.make_tensor_value_info(AFFECT_FEATURES,
                                                                 onnx.TensorProto.FLOAT, None))
        _affect = ort.InferenceSession(g.SerializeToString(), providers=["CPUExecutionProvider"])
        _model = fa
        _log(f"{MODEL_PACK} + {AFFECT_MODEL} loaded in {time.time() - t:.1f} s")
    except Exception as e:                                     # noqa: BLE001
        _boot_error = f"{type(e).__name__}: {str(e)[:200]}"
        _log(f"boot failed: {_boot_error}")


@app.on_event("startup")
def _startup():
    threading.Thread(target=_boot, name="face-boot", daemon=True).start()


def _read_affect(img: np.ndarray, bbox) -> Optional[dict]:
    """HSEmotion on one face box. img is BGR (OpenCV); the model wants RGB."""
    import cv2
    h, w = img.shape[:2]
    x1, y1 = max(0, int(bbox[0])), max(0, int(bbox[1]))
    x2, y2 = min(w, int(round(bbox[2]))), min(h, int(round(bbox[3])))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    crop = cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    x = cv2.resize(crop, (224, 224)) / 255
    x = (x - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    out, feats = _affect.run(["output", AFFECT_FEATURES],
                             {"input": x.transpose(2, 0, 1).astype("float32")[None]})
    logits = out[0, :8].astype(np.float64)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return {"valence": round(float(out[0, 8]), 4), "arousal": round(float(out[0, 9]), 4),
            "expression": {k: round(float(v), 4) for k, v in zip(EXPRESSIONS, p)},
            "features": [float(v) for v in feats[0]], "crop": [x2 - x1, y2 - y1]}


def _faces(img: np.ndarray, affect: bool = False) -> list[dict]:
    with _lock:
        found = _model.get(img)
    found.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    out = []
    for f in found:
        out.append({
            "bbox": [round(float(v), 1) for v in f.bbox],
            "score": round(float(f.det_score), 4),
            "kps": np.round(f.kps.astype(float), 1).tolist(),
            "landmark_2d_106": np.round(f.landmark_2d_106.astype(float), 1).tolist(),
            "landmark_3d_68": np.round(f.landmark_3d_68.astype(float), 1).tolist(),
            "pose": [round(float(v), 2) for v in f.pose],
            "age": int(f.age),
            "sex": f.sex,
            "embedding": [float(v) for v in f.normed_embedding],
        })
        if affect:
            with _lock:
                a = _read_affect(img, f.bbox)
            if a is not None:                  # None: the box is empty once clipped to the image
                out[-1]["affect"] = a
    return out


@app.get("/healthz")
async def healthz():
    ok = _model is not None
    body = {"ok": ok, "role": "face", "model": _PROVENANCE["model"]}
    if _boot_error:
        body["error"] = _boot_error
    return JSONResponse(body, status_code=200 if ok else 503)


@app.post("/face")
async def face(image: Optional[UploadFile] = File(None), affect: bool = Form(False)):
    if _model is None:
        raise HTTPException(503, _boot_error or "face models still loading",
                            headers={"Retry-After": "10"})
    if image is None:
        raise HTTPException(400, "image upload required")
    import cv2
    data = np.frombuffer(await image.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        _log("image unreadable")
        raise HTTPException(422, "face: image could not be decoded")
    try:
        faces = await run_in_threadpool(_faces, img, affect)
    except Exception as e:                                     # noqa: BLE001
        _log(f"failed ({type(e).__name__}: {str(e)[:160]})")
        raise HTTPException(500, f"face: model failed ({type(e).__name__})")
    extra = {"affect_model": AFFECT_MODEL} if affect else {}
    return {"faces": faces, "width": int(img.shape[1]), "height": int(img.shape[0])} | _PROVENANCE | extra
