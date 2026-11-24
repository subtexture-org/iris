"""gliner — GLiNER2.5-Decide text classification, on the Mac's processor.

fastino/GLiNER2.5-Decide (340M parameters, Apache 2.0, English): labels are passed at
call time, may carry descriptions, and an ordinal scale scores in the same call. One
forward pass per text, no generated tokens. Added 2026-11-24 at goodlux's ask, for
ravel's prompt tagging.

A separate process, not part of irisd: it is PyTorch on the CPU, so it never waits on
irisd's MLX thread or on the Bonsai caption server, and it leaves the Apple GPU to
Bonsai. The door relays POST /gliner2-decide here verbatim.

    .venv/bin/python -m iris.gliner     # POST /classify on gliner.url (1225)

    POST /classify  {"texts": [...], "tasks": {...}, ...}
                 →  {"results": [<one per text, in order>], "model",
                     "queued_seconds" (waiting behind earlier batches), "elapsed_seconds" (compute)}
    GET  /health    →  {"ok", "role": "gliner", "model", "loaded", "error"}

A pure pass-through to the library: `tasks` is exactly the dict `classify_text` takes
(see the model card), and the optional keys `threshold`, `include_confidence`,
`include_spans`, `batch_size` and `max_len` are its own keyword arguments, passed only
when the caller sends them. Each result is what `batch_classify_text` returns for that
text. Nothing is defaulted, capped or reshaped here; pacing a backfill is the caller's
job. One batch runs at a time.

Errors: 400 for a body the library rejects (bad tasks, wrong types), 500 when the model
fails on a valid body, 503 while the model loads.
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import config

DEFAULT_URL = "http://127.0.0.1:1225"
DEFAULT_MODEL = "fastino/GLiNER2.5-Decide"
# batch_classify_text's own keyword arguments that a caller may set
PASS_KWARGS = ("threshold", "include_confidence", "include_spans", "batch_size", "max_len")


def settings() -> dict:
    s = dict(config.get("gliner", default=None) or {})
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    return {
        "enabled": bool(s.get("enabled")),
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or 1225),
        "model": str(s.get("model") or DEFAULT_MODEL),
        "threads": int(s.get("threads") or 0),       # 0 = torch's own default
    }


class Decider:
    """Loads and runs on ONE worker thread, so batches never overlap."""

    def __init__(self, s: dict):
        self.s = s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gliner")
        self.loaded = threading.Event()
        self.error: str | None = None
        self.pool.submit(self._load)

    def _load(self) -> None:
        try:
            import torch
            from gliner2 import AutoExtractor
            if self.s["threads"] > 0:
                torch.set_num_threads(self.s["threads"])
            print(f"iris.gliner: loading {self.s['model']} on cpu ...", file=sys.stderr)
            self.model = AutoExtractor.from_pretrained(self.s["model"])
            self.model.eval()
            self.loaded.set()
            print("iris.gliner: ready", file=sys.stderr)
        except Exception as e:                        # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"iris.gliner: FAILED to load: {self.error}", file=sys.stderr)

    def classify(self, texts: list, tasks: dict, kwargs: dict) -> tuple[list, float, float]:
        """(results, seconds queued behind earlier batches, seconds of compute)."""
        t_in = time.time()

        def run():
            t_start = time.time()
            out = self.model.batch_classify_text(texts, tasks, **kwargs)
            return out, t_start - t_in, time.time() - t_start
        return self.pool.submit(run).result()


def _app(s: dict):
    dec = Decider(s)
    app = FastAPI(title="gliner", description="GLiNER2.5-Decide classification, labels at call time")

    @app.get("/health")
    def health():
        return {"ok": dec.loaded.is_set(), "role": "gliner", "model": s["model"],
                "loaded": dec.loaded.is_set(), "error": dec.error}

    @app.post("/classify")
    async def classify(request: Request):
        if not dec.loaded.is_set():
            raise HTTPException(503, f"gliner: model {'failed: ' + dec.error if dec.error else 'loading'}")
        try:
            body = await request.json()
        except Exception:                             # noqa: BLE001
            raise HTTPException(400, "gliner: body is not JSON")
        if not isinstance(body, dict):
            raise HTTPException(400, "gliner: body must be a JSON object")
        texts, tasks = body.get("texts"), body.get("tasks")
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise HTTPException(400, "gliner: `texts` must be a list of strings")
        if not isinstance(tasks, dict) or not tasks:
            raise HTTPException(400, "gliner: `tasks` must be a non-empty object, as classify_text takes it")
        unknown = sorted(set(body) - {"texts", "tasks", *PASS_KWARGS})
        if unknown:
            raise HTTPException(400, f"gliner: unknown keys {unknown}; allowed: texts, tasks, {', '.join(PASS_KWARGS)}")
        kwargs = {k: body[k] for k in PASS_KWARGS if k in body}
        try:
            results, queued, compute = (await run_in_threadpool(dec.classify, texts, tasks, kwargs)
                                        if texts else ([], 0.0, 0.0))
        except (ValueError, TypeError, KeyError) as e:
            # the library validates tasks and arguments with these; the caller's body is wrong
            raise HTTPException(400, f"gliner: {type(e).__name__}: {e}")
        except Exception as e:                        # noqa: BLE001
            print(f"iris.gliner: failed on {len(texts)} texts: {type(e).__name__}: {e}", file=sys.stderr)
            raise HTTPException(500, f"gliner: model failed ({type(e).__name__})")
        print(f"iris.gliner: {len(texts)} texts queued {queued:.3f} s compute {compute:.3f} s",
              file=sys.stderr)
        return {"results": results, "model": s["model"], "queued_seconds": round(queued, 3),
                "elapsed_seconds": round(compute, 3)}

    return app


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    import uvicorn
    print(f"iris.gliner: POST /classify on http://{s['host']}:{s['port']} ({s['model']})", file=sys.stderr)
    uvicorn.run(_app(s), host=s["host"], port=s["port"], log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
