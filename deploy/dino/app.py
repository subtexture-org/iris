"""dino — DINOv3 ViT-H+/16 image vectors, the permanent standard `dinov3-vith16plus-s512-clsmean`.

    POST /embed     image=<file> [patches=true]  → {"vector":[2560], "dim", "model", ...}
    GET  /healthz                                → 200 once the model is loaded, 503 before

The standard (goodlux, 2026-11-25, recipe by tr1pl3x for Punctum). It is fixed: every
machine that makes these vectors runs exactly this code with these constants. If any of
them changes, the `model` string must change too, because old and new vectors would no
longer be comparable.

Input size. The short side is scaled to 512 with the aspect ratio kept. If that makes the
long side more than 1024, the whole picture is scaled so the long side is 1024 instead
(still keeping the aspect ratio). Each side is then rounded to the nearest multiple of 16
(the patch size). Pictures smaller than that are scaled up. Nothing is ever cropped.
Examples: 768x1024 → 512x688, 1024x1536 → 512x768, 1000x3000 → 336x1024.
Then RGB, bilinear resampling, scale to 0..1, ImageNet mean and standard deviation (all as
in the model's own preprocessor_config.json, apart from its fixed 224x224 size).

The vector, 2560 floats:
    concat( L2(CLS token), L2(mean of the patch tokens) ) / sqrt(2)
taken from last_hidden_state (after the final layer norm). The mean leaves out the CLS
token and the 4 register tokens. The result has length 1, so cosine similarity is a dot
product.

"patches" (only with patches=true; off by default): last_hidden_state without the CLS and
register tokens, one raw 1280-float vector per 16x16 patch, row by row; `grid` = [rows, cols].

Model: onnx-community/dinov3-vith16plus-pretrain-lvd1689m-ONNX, fp32 (`onnx/model.onnx` +
`model.onnx_data`, 3.4 GB), the export of facebook/dinov3-vith16plus-pretrain-lvd1689m.
fp32 on the CPU everywhere, so the vector is the same on every machine. Licence: Meta's
DINOv3 License (commercial use allowed; military, weapons and espionage uses banned).

Errors follow Pan's perception contract (pan/docs/2026_10_08_PAN_PERCEPTION_CONTRACT.md):
422 when the image cannot be decoded, 500 when the model fails on a readable image, 503
while loading.

Two ways to run the same model (DINO_BACKEND):
    onnx-cpu   (default) ONNX Runtime on the main processor. katoptron, about 7 s a picture.
    torch-mps  PyTorch on the Apple graphics chip, from the weights copied out of the ONNX
               file by to_torch.py. Measured 2026-11-25 on 4 picture shapes against
               katoptron's vectors: fp32 cosine 1.0000000 (largest difference 5e-7), about
               1 s a picture; DINO_DTYPE=fp16 cosine 0.999998 (largest difference 3e-4),
               about 0.5 s. goodlux ruled fp16 fine for the back-fill (2026-11-25), under
               the same model string; `precision` records which ran.

Runs on katoptron (steady state) and on chora, the M2 Ultra (only for the one-time
back-fill, then stopped). From deploy/dino:
    katoptron:  DINO_PROVIDER=katoptron .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1226
    chora:      DINO_BACKEND=torch-mps DINO_DTYPE=fp16 .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1226
"""
from __future__ import annotations

import io
import math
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

app = FastAPI(title="dino", description="DINOv3 ViT-H+/16 image vectors (dinov3-vith16plus-s512-clsmean)")

# ── the standard: do not change any of these without changing MODEL ──
MODEL = "dinov3-vith16plus-s512-clsmean"
WEIGHTS = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
REPO = "onnx-community/dinov3-vith16plus-pretrain-lvd1689m-ONNX"
SHORT, LONG_CAP, PATCH, REGISTERS = 512, 1024, 16, 4
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)

# ── per machine ──
MODEL_DIR = os.environ.get("DINO_MODEL_DIR", str(Path(__file__).parent / "models" / "vith16plus"))
THREADS = int(os.environ.get("DINO_THREADS", "0"))           # 0 = onnxruntime's default
PROVIDER = os.environ.get("DINO_PROVIDER", os.uname().nodename.split(".")[0])
BACKEND = os.environ.get("DINO_BACKEND", "onnx-cpu")          # onnx-cpu | torch-mps
DTYPE = os.environ.get("DINO_DTYPE", "fp32")                   # fp32 | fp16 (torch-mps only)
if BACKEND != "torch-mps" and DTYPE != "fp32":
    raise SystemExit("dino: DINO_DTYPE=fp16 needs DINO_BACKEND=torch-mps")
_PROVENANCE = {"model": MODEL, "weights": WEIGHTS, "precision": f"{DTYPE}-{BACKEND}",
               "provider": PROVIDER}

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
        if BACKEND == "torch-mps":
            import torch
            from transformers import DINOv3ViTModel
            dt = torch.float16 if DTYPE == "fp16" else torch.float32
            m = DINOv3ViTModel.from_pretrained(MODEL_DIR + "-torch", dtype=dt).to("mps").eval()

            def run(x: np.ndarray) -> np.ndarray:
                with torch.inference_mode():
                    h = m(pixel_values=torch.from_numpy(x).to("mps", dt)).last_hidden_state
                    return h.float().cpu().numpy()
            _sess = run
        else:
            so = ort.SessionOptions()
            if THREADS > 0:
                so.intra_op_num_threads = THREADS
            ort_sess = ort.InferenceSession(str(Path(d) / "onnx" / "model.onnx"), so,
                                            providers=["CPUExecutionProvider"])
            _sess = lambda x: ort_sess.run(["last_hidden_state"], {"pixel_values": x})[0]   # noqa: E731
        _log(f"{REPO} loaded in {time.time() - t:.1f} s on {PROVIDER} ({BACKEND})")
    except Exception as e:                                     # noqa: BLE001
        _boot_error = f"{type(e).__name__}: {str(e)[:200]}"
        _log(f"boot failed: {_boot_error}")


@app.on_event("startup")
def _startup():
    threading.Thread(target=_boot, name="dino-boot", daemon=True).start()


def input_size(w: int, h: int) -> tuple[int, int]:
    """(width, height) fed to the model: short side 512, long side at most 1024, aspect
    kept, each side rounded to the nearest multiple of 16."""
    s = min(SHORT / min(w, h), LONG_CAP / max(w, h))
    return (max(PATCH, round(w * s / PATCH) * PATCH), max(PATCH, round(h * s / PATCH) * PATCH))


def _pixels(data: bytes) -> np.ndarray:
    from PIL import Image
    img = Image.open(io.BytesIO(data)).convert("RGB")
    img = img.resize(input_size(*img.size), Image.BILINEAR)
    x = np.asarray(img, np.float32).transpose(2, 0, 1) / 255.0
    return ((x - MEAN) / STD)[None].astype(np.float32)


def _embed(x: np.ndarray, patches: bool) -> dict:
    with _lock:
        hidden = _sess(x)
    h = hidden[0].astype(np.float64)
    cls, grid = h[0], h[1 + REGISTERS:]
    mean = grid.mean(axis=0)
    v = np.concatenate([cls / np.linalg.norm(cls), mean / np.linalg.norm(mean)]) / math.sqrt(2)
    out = {"vector": [float(f) for f in v], "dim": int(v.shape[0]),
           "input_size": [int(x.shape[3]), int(x.shape[2])]}
    if patches:
        out["patches"] = grid.astype(np.float32).tolist()
        out["grid"] = [int(x.shape[2]) // PATCH, int(x.shape[3]) // PATCH]
    return out


@app.get("/healthz")
async def healthz():
    ok = _sess is not None
    body = {"ok": ok, "role": "dino", "model": MODEL, "provider": PROVIDER, "backend": BACKEND}
    if _boot_error:
        body["error"] = _boot_error
    return JSONResponse(body, status_code=200 if ok else 503)


@app.post("/embed")
async def embed(image: Optional[UploadFile] = File(None), patches: bool = Form(False)):
    if _sess is None:
        raise HTTPException(503, _boot_error or "dino model still loading",
                            headers={"Retry-After": "30"})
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
