"""vecserver — the frame shared by the small image-vector sidecars.

embed8b, siglip2 and iqa are each one model behind one POST route that takes a
multipart `image` and/or `text` and answers a vector. This module holds what they
share: the settings read from a config section, the single worker thread a model loads
and runs on, and the FastAPI app with /health and the one route.

Each sidecar supplies two functions: `load()` returns its model state, and
`compute(state, image_path, text)` returns the answer fields. Everything runs on one
thread, so calls never overlap and an MLX model keeps the thread it was loaded on.

Errors: 400 for a call with the wrong inputs, 422 for an upload that is not a readable
image (do not retry), 500 when the model fails on a readable input, 503 while the model
loads or after it failed to load.
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import config


class Unreadable(Exception):
    """The upload is not an image the decoder can open."""


class BadInput(Exception):
    """The call's inputs are not ones this model takes."""


def settings(section: str, default_url: str, default_model: str) -> dict:
    s = dict(config.get(section, default=None) or {})
    u = urlparse(str(s.get("url") or default_url))
    return s | {
        "enabled": bool(s.get("enabled")),
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or urlparse(default_url).port),
        "model": str(s.get("model") or default_model),
    }


def open_image(path: str):
    """The upload as an RGB PIL image, or Unreadable."""
    from PIL import Image
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:                            # noqa: BLE001
        raise Unreadable(f"{type(e).__name__}: {e}") from e


class Worker:
    """Loads one model and runs every call on ONE thread."""

    def __init__(self, role: str, load: Callable[[], object]):
        self.role = role
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=role)
        self.loaded = threading.Event()
        self.error: str | None = None
        self.state: object = None
        self.pool.submit(self._load, load)

    def _load(self, load: Callable[[], object]) -> None:
        try:
            self.state = load()
            self.loaded.set()
            print(f"iris.{self.role}: ready", file=sys.stderr)
        except Exception as e:                        # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"iris.{self.role}: FAILED to load: {self.error}", file=sys.stderr)

    def run(self, fn: Callable, *args) -> tuple[dict, float, float]:
        """(answer, seconds queued behind earlier calls, seconds of compute)."""
        t_in = time.time()

        def call():
            t_start = time.time()
            out = fn(self.state, *args)
            return out, t_start - t_in, time.time() - t_start
        return self.pool.submit(call).result()


def make_app(role: str, route: str, s: dict, provenance: dict, load: Callable[[], object],
             compute: Callable[[object, str | None, str | None], dict]) -> FastAPI:
    """The sidecar's app: GET /health and POST `route` (multipart `image` and/or `text`).
    The answer is what `compute` returns, plus queued_seconds, elapsed_seconds and
    `provenance` (model, precision, provider)."""
    worker = Worker(role, load)
    app = FastAPI(title=role, description=f"{s['model']} behind POST {route}")
    app.state.worker = worker              # for a sidecar that adds a route of its own

    @app.get("/health")
    def health():
        return {"ok": worker.loaded.is_set(), "role": role, "model": s["model"],
                "loaded": worker.loaded.is_set(), "error": worker.error}

    @app.post(route)
    async def run(image: UploadFile | None = File(None), text: str | None = Form(None)):
        if not worker.loaded.is_set():
            raise HTTPException(503, f"{role}: model "
                                     f"{'failed: ' + worker.error if worker.error else 'loading'}")
        text = text or None
        if image is None and text is None:
            raise HTTPException(400, f"{role}: image or text required")
        path = None
        try:
            if image is not None:
                suffix = os.path.splitext(image.filename or "")[1] or ".png"
                with tempfile.NamedTemporaryFile(suffix=suffix, prefix=f"iris-{role}-",
                                                 delete=False) as tmp:
                    while chunk := await image.read(8 << 20):
                        tmp.write(chunk)
                    path = tmp.name
            try:
                out, queued, elapsed = await run_in_threadpool(worker.run, compute, path, text)
            except BadInput as e:
                raise HTTPException(400, f"{role}: {e}")
            except Unreadable as e:
                raise HTTPException(422, f"{role}: image could not be decoded ({e})")
            except Exception as e:                    # noqa: BLE001
                print(f"iris.{role}: failed: {type(e).__name__}: {e}", file=sys.stderr)
                raise HTTPException(500, f"{role}: model failed ({type(e).__name__})")
        finally:
            if path:
                os.unlink(path)
        print(f"iris.{role}: {'image' if path else 'text'}{'+text' if path and text else ''} "
              f"queued {queued:.3f} s compute {elapsed:.3f} s", file=sys.stderr)
        return out | {"queued_seconds": round(queued, 3), "elapsed_seconds": round(elapsed, 3)} | provenance

    return app


def serve(role: str, route: str, s: dict, app: FastAPI) -> None:
    import uvicorn
    print(f"iris.{role}: POST {route} on http://{s['host']}:{s['port']} ({s['model']})",
          file=sys.stderr)
    uvicorn.run(app, host=s["host"], port=s["port"], log_level="warning")
