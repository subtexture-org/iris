"""face — find every face in an image and fingerprint it, on katoptron's CPU.

    POST /face      image=<file>         → {"faces":[…],"width","height"} + provenance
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

Errors follow Pan's perception contract (pan/docs/2026_10_08_PAN_PERCEPTION_CONTRACT.md):
422 when the image cannot be decoded, 500 when the model fails on a readable image, 503
while loading.

Models: InsightFace `buffalo_l` (SCRFD-10G detector, ArcFace R50 trained on WebFace600K,
106/68-point landmarks, gender-age), kept in deploy/face/models. The code is MIT, the
models are licensed for non-commercial research only.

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
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

app = FastAPI(title="face", description="face detection + recognition on CPU")

MODEL_PACK = os.environ.get("FACE_MODEL_PACK", "buffalo_l")
MODEL_ROOT = os.environ.get("FACE_MODEL_ROOT", str(Path(__file__).parent / "models"))
DET_SIZE = int(os.environ.get("FACE_DET_SIZE", "640"))
PROVIDER = os.environ.get("FACE_PROVIDER", "katoptron")
_PROVENANCE = {"model": f"insightface/{MODEL_PACK}", "precision": "fp32-onnx-cpu",
               "provider": PROVIDER}

_lock = threading.Lock()
_model = None
_boot_error: Optional[str] = None


def _log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} face: {msg}", file=sys.stderr, flush=True)


def _boot() -> None:
    global _model, _boot_error
    try:
        from insightface.app import FaceAnalysis
        t = time.time()
        fa = FaceAnalysis(name=MODEL_PACK, root=MODEL_ROOT, providers=["CPUExecutionProvider"])
        fa.prepare(ctx_id=-1, det_size=(DET_SIZE, DET_SIZE))
        _model = fa
        _log(f"{MODEL_PACK} loaded in {time.time() - t:.1f} s")
    except Exception as e:                                     # noqa: BLE001
        _boot_error = f"{type(e).__name__}: {str(e)[:200]}"
        _log(f"boot failed: {_boot_error}")


@app.on_event("startup")
def _startup():
    threading.Thread(target=_boot, name="face-boot", daemon=True).start()


def _faces(img: np.ndarray) -> list[dict]:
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
    return out


@app.get("/healthz")
async def healthz():
    ok = _model is not None
    body = {"ok": ok, "role": "face", "model": _PROVENANCE["model"]}
    if _boot_error:
        body["error"] = _boot_error
    return JSONResponse(body, status_code=200 if ok else 503)


@app.post("/face")
async def face(image: Optional[UploadFile] = File(None)):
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
        faces = await run_in_threadpool(_faces, img)
    except Exception as e:                                     # noqa: BLE001
        _log(f"failed ({type(e).__name__}: {str(e)[:160]})")
        raise HTTPException(500, f"face: model failed ({type(e).__name__})")
    return {"faces": faces, "width": int(img.shape[1]), "height": int(img.shape[0])} | _PROVENANCE
