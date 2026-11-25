"""dino — DINOv3 ViT-B/16 image vectors, on katoptron's CPU.

    POST /embed     image=<file> [patches=true]  → {"vector":[768], "dim", ...} + provenance
    GET  /healthz                                → 200 once the model is loaded, 503 before

Chosen 2026-11-25 by goodlux for Punctum (image scoring and exploring the space around
images), over DreamSim: DINOv3 has ONNX, CoreML and MLX exports, so the same vector can
come from katoptron, the Mac or a Salad card.

The answer:
    "vector"   pooler_output (the CLS token after the final layer norm), 768 floats,
               L2-normalised here so cosine similarity is a plain dot product (Punctum's
               ask, tr1pl3x 2026-11-25; the same convention as /percept/embed and /face).
    "patches"  (only with patches=true; off by default) last_hidden_state without the CLS
               token and the 4 register tokens: one raw 768-float vector per 16x16 patch,
               row by row, `grid` = [rows, cols]. For region search later.

Preprocessing is the model's own (preprocessor_config.json of the export): RGB, resize to
SIZE x SIZE (bilinear), scale to 0..1, ImageNet mean/std. SIZE is 256, DINOv3's training
resolution (timm's config) and tr1pl3x's choice for global composition, light, palette
and framing; 512 costs about 5x and only helps patch-level work. The export's own config
says 224. Every machine that makes these vectors must use the same SIZE, or the vectors
are not comparable.

Model: onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX, fp32 (`onnx/model.onnx`,
343 MB), the export of facebook/dinov3-vitb16-pretrain-lvd1689m. Licence: Meta's DINOv3
License (commercial use allowed; military, weapons and espionage uses banned). fp32, not
the int8 file, so the vectors match an fp32 run anywhere else.

Errors follow Pan's perception contract (pan/docs/2026_10_08_PAN_PERCEPTION_CONTRACT.md):
422 when the image cannot be decoded, 500 when the model fails on a readable image, 503
while loading.

Run on katoptron (Intel i9-9900K, onnxruntime CPU), from deploy/dino:
    .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1226
"""
from __future__ import annotations

import io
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

app = FastAPI(title="dino", description="DINOv3 ViT-B/16 image vectors on CPU")

REPO = os.environ.get("DINO_REPO", "onnx-community/dinov3-vitb16-pretrain-lvd1689m-ONNX")
MODEL_DIR = os.environ.get("DINO_MODEL_DIR", str(Path(__file__).parent / "models"))
SIZE = int(os.environ.get("DINO_SIZE", "256"))
THREADS = int(os.environ.get("DINO_THREADS", "0"))           # 0 = onnxruntime's default
PROVIDER = os.environ.get("DINO_PROVIDER", "katoptron")
REGISTERS = 4                                                  # num_register_tokens in config.json
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
_PROVENANCE = {"model": "facebook/dinov3-vitb16-pretrain-lvd1689m", "precision": "fp32-onnx-cpu",
               "provider": PROVIDER, "size": SIZE}

_lock = threading.Lock()
_sess = None
_boot_error: Optional[str] = None


def _log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} dino: {msg}", file=sys.stderr, flush=True)


def _boot() -> None:
    global _sess, _boot_error
    try:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        t = time.time()
        d = snapshot_download(REPO, allow_patterns=["onnx/model.onnx", "onnx/model.onnx_data",
                                                    "*.json"], local_dir=MODEL_DIR)
        so = ort.SessionOptions()
        if THREADS > 0:
            so.intra_op_num_threads = THREADS
        _sess = ort.InferenceSession(str(Path(d) / "onnx" / "model.onnx"), so,
                                     providers=["CPUExecutionProvider"])
        _log(f"{REPO} loaded in {time.time() - t:.1f} s; outputs "
             f"{[o.name for o in _sess.get_outputs()]}")
    except Exception as e:                                     # noqa: BLE001
        _boot_error = f"{type(e).__name__}: {str(e)[:200]}"
        _log(f"boot failed: {_boot_error}")


@app.on_event("startup")
def _startup():
    threading.Thread(target=_boot, name="dino-boot", daemon=True).start()


def _pixels(data: bytes) -> np.ndarray:
    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None].astype(np.float32)


def _embed(x: np.ndarray, patches: bool) -> dict:
    with _lock:
        hidden, pooled = _sess.run(["last_hidden_state", "pooler_output"], {"pixel_values": x})
    v = pooled[0].astype(np.float64)
    v /= np.linalg.norm(v)
    out = {"vector": [float(x) for x in v], "dim": int(pooled.shape[1])}
    if patches:
        g = SIZE // 16
        out["patches"] = hidden[0, 1 + REGISTERS:].tolist()
        out["grid"] = [g, g]
    return out


@app.get("/healthz")
async def healthz():
    ok = _sess is not None
    body = {"ok": ok, "role": "dino", "model": _PROVENANCE["model"], "size": SIZE}
    if _boot_error:
        body["error"] = _boot_error
    return JSONResponse(body, status_code=200 if ok else 503)


@app.post("/embed")
async def embed(image: Optional[UploadFile] = File(None), patches: bool = Form(False)):
    if _sess is None:
        raise HTTPException(503, _boot_error or "dino model still loading",
                            headers={"Retry-After": "10"})
    if image is None:
        raise HTTPException(400, "image upload required")
    try:
        x = _pixels(await image.read())
    except Exception as e:                                     # noqa: BLE001
        _log(f"image unreadable ({type(e).__name__})")
        raise HTTPException(422, "dino: image could not be decoded")
    t = time.time()
    try:
        out = await run_in_threadpool(_embed, x, patches)
    except Exception as e:                                     # noqa: BLE001
        _log(f"failed ({type(e).__name__}: {str(e)[:160]})")
        raise HTTPException(500, f"dino: model failed ({type(e).__name__})")
    return out | {"elapsed_seconds": round(time.time() - t, 3)} | _PROVENANCE
