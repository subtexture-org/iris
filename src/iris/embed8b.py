"""embed8b — Qwen3-VL-Embedding-8B: images and text in one 4096-float space, and videos.

The larger sibling of the model behind /percept/embed, and a different space: keep its
vectors in an index of their own, keyed on `model`. A process of its own (MLX, on one
thread), so it never waits on irisd. The door relays POST /percept/embed-8b here.

    .venv/bin/python -m iris.embed8b      # POST /embed on embed8b.url (7509)

    POST /embed   multipart: image and/or text (image + text is ONE joint vector;
                  text alone is a search query)
               →  {"vector": [...4096], "dim", "normalized": true, "model", "precision",
                   "provider", "queued_seconds", "elapsed_seconds"}
    POST /embed-video  multipart: video [text] [fps] [max_frames]
               →  {"vector": [...4096], "dim", "frames", "frame_times", "duration_seconds",
                   "input_tokens", "truncated", "model", "precision", "provider",
                   "queued_seconds", "elapsed_seconds"}
    GET  /health  →  {"ok", "role": "embed8b", "model", "loaded", "error"}

One copy of the weights serves both routes. The door sends every video here
(/percept/video-embed), so a large clip never crosses the network; pictures and text
may go to a remote 8B node first (/percept/embed-8b). Video vectors get an index of
their own. The video half is iris/video_embed.py; embed8b.fps, max_frames and
total_pixels set its defaults.

`embed8b.weights` is what is loaded: an MLX copy of the model, as a folder or a
Hugging Face id. There is no published MLX copy, so make one from the official weights
(about 16 GB to download, about 9 GB kept):

    .venv/bin/python -m iris.embed8b --make-weights <folder>

`embed8b.model` is the name answers carry; `embed8b.precision` says how the copy was
made. The vector is L2-normalised, so cosine is the dot product.
"""
from __future__ import annotations

import os
import sys
import tempfile

# module level, not inside add_video_route: under `from __future__ import annotations`
# FastAPI resolves the endpoint's annotations by name, and a function-local UploadFile
# is not found
from fastapi import File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import vecserver, video_embed

SECTION = "embed8b"
DEFAULT_URL = "http://127.0.0.1:7509"
DEFAULT_MODEL = "Qwen/Qwen3-VL-Embedding-8B"
ROUTE = "/embed"
VIDEO_ROUTE = "/embed-video"


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {
        "weights": os.path.expanduser(str(s.get("weights") or "")),
        "precision": str(s.get("precision") or "8bit-mlx"),
        "cache_limit_gb": float(s.get("cache_limit_gb") or 2),
        "fps": float(s.get("fps") or video_embed.FPS),
        "max_frames": int(s.get("max_frames") or video_embed.MAX_FRAMES),
        "total_pixels": int(s.get("total_pixels") or video_embed.TOTAL_PIXELS),
    }


def config_error() -> str | None:
    return None if settings()["weights"] else "embed8b.weights is not set (an MLX copy of the model)"


def _load(s: dict):
    import mlx.core as mx
    from mlx_embeddings.utils import load
    mx.set_cache_limit(int(s["cache_limit_gb"] * 1024 ** 3))
    print(f"iris.embed8b: loading {s['weights']} ...", file=sys.stderr)
    model, processor = load(s["weights"])
    return model, processor, video_embed.attach_video_processor(processor, s["model"])


def _compute(state, image_path: str | None, text: str | None) -> dict:
    import mlx.core as mx
    import numpy as np
    model, processor, _ = state
    if image_path:
        vecserver.open_image(image_path)              # 422 here, not a model failure below
    item = ({"image": image_path} if image_path else {}) | ({"text": text} if text else {})
    out = model.embed([item], processor)
    mx.eval(out)
    v = np.asarray(out, dtype=np.float32).ravel()
    v /= np.linalg.norm(v)                            # the model normalises in 16-bit
    return {"vector": v.tolist(), "dim": int(v.shape[0]), "normalized": True}


def stage_source(snapshot: str, stage: str) -> None:
    """A folder the converter can load: links to every file of the downloaded model, and
    its config with `tie_word_embeddings` set. The published config leaves it unset, so
    the loader expects an output head the embedding model does not ship; embedding never
    uses that head."""
    import json
    os.makedirs(stage, exist_ok=True)
    for name in os.listdir(snapshot):
        if name != "config.json" and not os.path.lexists(os.path.join(stage, name)):
            os.symlink(os.path.join(snapshot, name), os.path.join(stage, name))
    with open(os.path.join(snapshot, "config.json")) as f:
        cfg = json.load(f)
    cfg["tie_word_embeddings"] = True
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"]["tie_word_embeddings"] = True
    with open(os.path.join(stage, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)


def make_weights(out: str, source: str = DEFAULT_MODEL, bits: int = 8) -> None:
    """Download `source` and write a quantised MLX copy to `out`, with the chat template
    the processor needs (the converter does not copy it)."""
    import shutil
    import tempfile
    from huggingface_hub import snapshot_download
    from mlx_embeddings.convert import convert
    out = os.path.expanduser(out)
    snapshot = snapshot_download(source)
    with tempfile.TemporaryDirectory(prefix="iris-embed8b-") as stage:
        stage_source(snapshot, stage)
        convert(hf_path=stage, mlx_path=out, quantize=True, q_bits=bits)
    shutil.copyfile(os.path.join(snapshot, "chat_template.jinja"),
                    os.path.join(out, "chat_template.jinja"))
    print(f"iris.embed8b: wrote {out}; set embed8b.weights to it", file=sys.stderr)


def main(argv: list[str]) -> None:
    if argv[:1] == ["--make-weights"]:
        if len(argv) != 2:
            sys.exit("usage: python -m iris.embed8b --make-weights <folder>")
        return make_weights(argv[1])
    s = settings()
    provenance = {"model": s["model"], "precision": s["precision"], "provider": "local"}
    app = vecserver.make_app("embed8b", ROUTE, s, provenance, lambda: _load(s), _compute)
    add_video_route(app, s, provenance)
    vecserver.serve("embed8b", ROUTE, s, app)


def add_video_route(app, s: dict, provenance: dict) -> None:
    """POST /embed-video on the same worker, so it shares the loaded model. Errors: 400
    with no video, 422 when ffmpeg gets no frames (do not retry), 500 when the model
    fails on a readable video, 503 while loading."""
    worker = app.state.worker

    def compute(state, path, text, fps, max_frames):
        model, _, hf = state
        return video_embed.embed(model, hf, path, text, fps, max_frames, s["total_pixels"])

    @app.post(VIDEO_ROUTE)
    async def embed_video(video: UploadFile | None = File(None), text: str | None = Form(None),
                          fps: float | None = Form(None), max_frames: int | None = Form(None)):
        if not worker.loaded.is_set():
            raise HTTPException(503, "embed8b: model "
                                     f"{'failed: ' + worker.error if worker.error else 'loading'}")
        if video is None:
            raise HTTPException(400, "embed8b: video required")
        f = fps if fps and fps > 0 else s["fps"]
        m = max_frames if max_frames and max_frames >= 2 else s["max_frames"]
        suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, prefix="iris-video-") as tmp:
            while chunk := await video.read(8 << 20):
                tmp.write(chunk)
            tmp.flush()
            try:
                out, queued, _ = await run_in_threadpool(worker.run, compute, tmp.name,
                                                         text or None, f, m)
            except video_embed.Unreadable as e:
                raise HTTPException(422, f"embed8b: video could not be decoded ({e})")
            except Exception as e:                    # noqa: BLE001
                print(f"iris.embed8b: video failed: {type(e).__name__}: {e}", file=sys.stderr)
                raise HTTPException(500, f"embed8b: model failed ({type(e).__name__})")
        print(f"iris.embed8b: video {out['frames']} frames {out['input_tokens']} tokens "
              f"queued {queued:.3f} s compute {out['elapsed_seconds']} s", file=sys.stderr)
        return out | {"queued_seconds": round(queued, 3)} | provenance


if __name__ == "__main__":
    main(sys.argv[1:])
