"""embed8b — Qwen3-VL-Embedding-8B: images and text in one 4096-float space.

The larger sibling of the model behind /percept/embed, and a different space: keep its
vectors in an index of their own, keyed on `model`. A process of its own (MLX, on one
thread), so it never waits on irisd. The door relays POST /percept/embed-8b here.

    .venv/bin/python -m iris.embed8b      # POST /embed on embed8b.url (7509)

    POST /embed   multipart: image and/or text (image + text is ONE joint vector;
                  text alone is a search query)
               →  {"vector": [...4096], "dim", "normalized": true, "model", "precision",
                   "provider", "queued_seconds", "elapsed_seconds"}
    GET  /health  →  {"ok", "role": "embed8b", "model", "loaded", "error"}

`embed8b.weights` is what is loaded: an MLX copy of the model, as a folder or a
Hugging Face id. There is no published MLX copy, so make one from the official weights:

    python -m mlx_embeddings.convert --hf-path Qwen/Qwen3-VL-Embedding-8B \
        --mlx-path <folder> -q --q-bits 8

`embed8b.model` is the name answers carry; `embed8b.precision` says how the copy was
made. The vector is L2-normalised, so cosine is the dot product.
"""
from __future__ import annotations

import os
import sys

from . import vecserver

SECTION = "embed8b"
DEFAULT_URL = "http://127.0.0.1:7509"
DEFAULT_MODEL = "Qwen/Qwen3-VL-Embedding-8B"
ROUTE = "/embed"


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {
        "weights": os.path.expanduser(str(s.get("weights") or "")),
        "precision": str(s.get("precision") or "8bit-mlx"),
        "cache_limit_gb": float(s.get("cache_limit_gb") or 2),
    }


def config_error() -> str | None:
    return None if settings()["weights"] else "embed8b.weights is not set (an MLX copy of the model)"


def _load(s: dict):
    import mlx.core as mx
    from mlx_embeddings.utils import load
    mx.set_cache_limit(int(s["cache_limit_gb"] * 1024 ** 3))
    print(f"iris.embed8b: loading {s['weights']} ...", file=sys.stderr)
    return load(s["weights"])


def _compute(state, image_path: str | None, text: str | None) -> dict:
    import mlx.core as mx
    import numpy as np
    model, processor = state
    if image_path:
        vecserver.open_image(image_path)              # 422 here, not a model failure below
    item = ({"image": image_path} if image_path else {}) | ({"text": text} if text else {})
    out = model.embed([item], processor)
    mx.eval(out)
    v = np.asarray(out, dtype=np.float32).ravel()
    v /= np.linalg.norm(v)                            # the model normalises in 16-bit
    return {"vector": v.tolist(), "dim": int(v.shape[0]), "normalized": True}


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    provenance = {"model": s["model"], "precision": s["precision"], "provider": "local"}
    vecserver.serve("embed8b", ROUTE, s, vecserver.make_app(
        "embed8b", ROUTE, s, provenance, lambda: _load(s), _compute))


if __name__ == "__main__":
    main(sys.argv[1:])
