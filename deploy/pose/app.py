"""pose — whole-body pose (RTMW-x-l, 133 COCO-WholeBody joints), on a CPU.

    POST /pose      image=<file> [with_keypoints=true]  → {"skeleton_png_b64", "keypoints"} + provenance
    GET  /healthz                                       → 200 once the models are loaded, 503 before

The same answer as the Salad percept node's POST /pose (deploy/salad-percept/app.py), so
Iris can send a pose gaze to either: a skeleton PNG on black, and one [[x, y, c], ...]
list of 133 joints per person; `keypoints` is [] when nobody is in the picture. The
person detector (YOLOX-m) runs first; with no person found there is no pose, rather than
the made-up whole-frame skeleton the library's own call would return.

Models: rtmlib's Wholebody in "performance" mode (YOLOX-m detector + RTMW-x-l at
384x288), ONNX Runtime on the CPU; rtmlib downloads them on first start. The Salad node
runs the same ONNX files on a GPU; `precision` says which ran. Licence: Apache-2.0.

Errors: 400 with no image, 422 when the image cannot be decoded, 500 when the model fails
on a readable image, 503 while loading.

POSE_PROVIDER names the machine in every answer (default: this machine's short host name).
From deploy/pose:
    .venv/bin/uvicorn app:app --host 0.0.0.0 --port 1228
"""
from __future__ import annotations

import asyncio
import base64
import os
import socket
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

PROVIDER = os.environ.get("POSE_PROVIDER") or socket.gethostname().split(".")[0]
PROVENANCE = {"model": "rtmlib/RTMW-x-l", "precision": "onnx-cpu", "provider": PROVIDER}

app = FastAPI(title="pose")
_model = None
_lock = threading.Lock()
_queue = 0
_error: Optional[str] = None


def _log(msg: str) -> None:
    print(f"pose: {msg}", file=sys.stderr, flush=True)


def _load() -> None:
    global _model, _error
    try:
        from rtmlib import Wholebody
        t0 = time.time()
        _model = Wholebody(mode="performance", to_openpose=False,
                           backend="onnxruntime", device="cpu")
        _log(f"models loaded in {time.time() - t0:.0f}s")
    except Exception as e:                                     # noqa: BLE001
        _error = f"{type(e).__name__}: {str(e)[:300]}"
        _log(f"LOAD FAILED {_error}")


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=_load, name="pose-load", daemon=True).start()


def estimate(img: np.ndarray, with_keypoints: bool) -> dict:
    from rtmlib import draw_skeleton
    boxes = _model.det_model(img)
    if len(boxes):
        keypoints, scores = _model.pose_model(img, bboxes=boxes)   # (N,133,2), (N,133)
    else:
        keypoints, scores = np.zeros((0, 133, 2)), np.zeros((0, 133))
    result: dict = {}
    try:
        canvas = draw_skeleton(np.zeros_like(img), keypoints, scores, kpt_thr=0.3)
        ok, buf = cv2.imencode(".png", canvas)
        if ok:
            result["skeleton_png_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception as e:                                     # noqa: BLE001
        _log(f"skeleton draw failed ({type(e).__name__})")
    if with_keypoints:
        result["keypoints"] = [[[float(x), float(y), float(c)]
                                for (x, y), c in zip(kp, sc)]
                               for kp, sc in zip(keypoints, scores)]
    return result


@app.get("/healthz")
def healthz():
    body = {"ok": _model is not None, "models": {"pose": _model is not None},
            "queue": {"pose": _queue}, "error": _error} | PROVENANCE
    if _model is None:
        raise HTTPException(503, body)
    return body


@app.post("/pose")
async def pose(image: Optional[UploadFile] = File(None), with_keypoints: bool = Form(True)):
    global _queue
    if _model is None:
        raise HTTPException(503, {"error": "loading", "detail": _error})
    if image is None:
        raise HTTPException(400, {"error": "no image"})
    data = np.frombuffer(await image.read(), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise HTTPException(422, {"error": "unreadable image"})

    def work():
        global _queue
        with _lock:
            try:
                return estimate(img, with_keypoints)
            finally:
                _queue -= 1
    _queue += 1
    try:
        return await asyncio.to_thread(work) | PROVENANCE
    except Exception as e:                                     # noqa: BLE001
        raise HTTPException(500, {"error": "pose failed", "detail": f"{type(e).__name__}: {str(e)[:200]}"})
