"""depth — monocular depth from Depth Anything V2 Base, on a CPU.

    POST /depth     image=<file>   → {"depth_png_b64","min","max","width","height"} + provenance
    GET  /healthz                  → 200 once the model is loaded, 503 before

The same answer as the Salad percept node's POST /depth (deploy/salad-percept/app.py), so
Iris can send a depth gaze to either: the raw relative depth is resized back to the
picture's own size, then stretched to 0..255 between its min and max and written as an
8-bit grey PNG; min and max are the raw values before that stretch.

Preprocessing is the model's own (DPTImageProcessor, preprocessor_config.json): RGB, scaled
so the side whose scale to 518 is closer to 1 becomes 518 with the aspect ratio kept, each
side rounded to a multiple of 14, PIL bicubic, scale to 0..1, ImageNet mean and standard
deviation. The output is resized back with bicubic interpolation (half-pixel centres), as
the processor's post_process_depth_estimation does.

Model: onnx-community/depth-anything-v2-base, `onnx/model.onnx` (fp32, 389 MB), the export of
depth-anything/Depth-Anything-V2-Base-hf. The Salad node runs the same weights in fp16 on a
GPU, so the two depth maps are close but not identical; `precision` says which ran.
Licence: CC-BY-NC-4.0 (the Base model).

Errors: 422 when the image cannot be decoded, 500 when the model fails on a readable image,
503 while loading.

DEPTH_PROVIDER names the machine in every answer (default: this machine's short host name);
DEPTH_THREADS sets the ONNX Runtime thread count (default: its own choice). From deploy/depth:
    .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1227
"""
from __future__ import annotations

import base64
import io
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image

REPO = "onnx-community/depth-anything-v2-base"
MODEL_FILE = "onnx/model.onnx"
MODEL_NAME = "depth-anything/Depth-Anything-V2-Base-hf"
SIZE, MULTIPLE = 518, 14
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
HERE = Path(__file__).resolve().parent
PROVIDER = os.environ.get("DEPTH_PROVIDER") or socket.gethostname().split(".")[0]
PROVENANCE = {"model": MODEL_NAME, "precision": "fp32-onnx-cpu", "provider": PROVIDER}

app = FastAPI(title="depth")
_session = None
_lock = threading.Lock()
_queue = 0
_error: Optional[str] = None


def _log(msg: str) -> None:
    print(f"depth: {msg}", file=sys.stderr, flush=True)


def _load() -> None:
    global _session, _error
    try:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        path = hf_hub_download(REPO, MODEL_FILE, cache_dir=str(HERE / "models"))
        opts = ort.SessionOptions()
        if os.environ.get("DEPTH_THREADS"):
            opts.intra_op_num_threads = int(os.environ["DEPTH_THREADS"])
        _session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
        _log(f"model loaded in {time.time() - t0:.0f}s from {path}")
    except Exception as e:                                     # noqa: BLE001
        _error = f"{type(e).__name__}: {str(e)[:300]}"
        _log(f"LOAD FAILED {_error}")


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_load, name="depth-load", daemon=True).start()


def _multiple(val: float) -> int:
    """transformers' constrain_to_multiple_of with no bounds: the nearest multiple."""
    return int(round(val / MULTIPLE) * MULTIPLE)


def input_size(width: int, height: int) -> tuple[int, int]:
    """(width, height) the model sees, as DPTImageProcessor picks it with keep_aspect_ratio:
    the scale closer to 1 is used for both sides."""
    sh, sw = SIZE / height, SIZE / width
    if abs(1 - sw) < abs(1 - sh):
        sh = sw
    else:
        sw = sh
    return _multiple(sw * width), _multiple(sh * height)


def estimate(img: Image.Image) -> dict:
    w, h = img.size
    iw, ih = input_size(w, h)
    x = np.asarray(img.resize((iw, ih), Image.BICUBIC), dtype=np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None]
    name = _session.get_inputs()[0].name
    raw = _session.run(None, {name: x})[0]
    raw = np.asarray(raw, dtype=np.float32).reshape(raw.shape[-2], raw.shape[-1])
    depth = cv2.resize(raw, (w, h), interpolation=cv2.INTER_CUBIC)
    d_min, d_max = float(depth.min()), float(depth.max())
    u8 = ((depth - d_min) / (d_max - d_min + 1e-8) * 255.0).astype(np.uint8)
    ok, buf = cv2.imencode(".png", u8)
    if not ok:
        raise RuntimeError("cv2.imencode could not write the depth PNG")
    return {"depth_png_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
            "min": round(d_min, 4), "max": round(d_max, 4), "width": w, "height": h}


@app.get("/healthz")
def healthz():
    body = {"ok": _session is not None, "models": {"depth": _session is not None},
            "queue": {"depth": _queue}, "error": _error} | PROVENANCE
    if _session is None:
        raise HTTPException(503, body)
    return body


@app.post("/depth")
async def depth(image: Optional[UploadFile] = File(None)):
    global _queue
    if _session is None:
        raise HTTPException(503, {"error": "loading", "detail": _error})
    if image is None:
        raise HTTPException(400, {"error": "no image"})
    data = await image.read()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(422, {"error": "unreadable image", "detail": str(e)[:200]})
    import asyncio

    def work():
        global _queue
        with _lock:
            try:
                return estimate(img)
            finally:
                _queue -= 1
    _queue += 1
    try:
        return await asyncio.to_thread(work) | PROVENANCE
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(500, {"error": "depth failed", "detail": f"{type(e).__name__}: {str(e)[:200]}"})
