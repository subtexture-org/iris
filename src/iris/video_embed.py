"""video_embed — one recall vector for a whole video, on the Mac.

Qwen3-VL-Embedding run on frames pulled out of the video by ffmpeg, as an MLX copy on
this machine. `video_embed.model` names the model (and is where the video processor
comes from); `video_embed.weights` is the MLX copy to load, for a model with no
published one, such as the 8B (made with `python -m iris.embed8b --make-weights`). The
vector uses the model's own instruction, last-token pooling and L2 norm. A video vector
gets an index of its own; it is never mixed with picture vectors.

A separate process, not part of irisd and not the remote perception nodes: only videos
need it, a large clip need not cross the network to be embedded, and the remote
perception image stays small. The door relays POST /percept/video-embed
here verbatim.

    .venv/bin/python -m iris.video_embed     # POST /embed on video_embed.url (7503)

    POST /embed   video=<file> [text=<str>] [fps] [max_frames]
               →  {"vector": [...dim], "dim", "frames", "frame_times", "duration_seconds",
                   "input_tokens", "truncated", "elapsed_seconds", "model", "precision", "provider"}
    GET  /health  →  {"ok", "role": "video-embed", "model", "loaded"}

Frames follow Qwen3-VL-Embedding's own video defaults (QwenLM/Qwen3-VL-Embedding,
src/models/qwen3_vl_embedding.py): 1 frame per second, at most 64 frames spread evenly
over the clip, and about 7.9 megapixels across all frames together. A long clip
therefore gets more, smaller frames: a 12 s portrait clip is 12 frames at about
928x672, a 193 s one is 64 frames at about 384x288. Each frame carries its time in
the prompt ("<3.5 seconds>"), as the model was trained.

mlx_embeddings 0.1.0 refuses video ("not supported by the custom MLX processor"), and
mlx_vlm's position code treats a video as ONE block of tokens where Qwen3-VL's own code
splits it per frame (the timestamps sit between frames). So this module brings the
transformers video processor and passes the grid one frame per row, matching the
bf16 PyTorch model on the same frames.

Errors: 422 when the video cannot be decoded (the caller stops asking), 500 when the
model fails on a readable video (ask again later), 503 while the model loads.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

# module level, not inside _app: under `from __future__ import annotations` FastAPI
# resolves the endpoint's annotations by name, and a function-local UploadFile is not found
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import config

DEFAULT_URL = "http://127.0.0.1:7503"
DEFAULT_MODEL = "mlx-community/Qwen3-VL-Embedding-2B-8bit"
INSTRUCTION = "Represent the user's input."       # the model's default; same as /embed
MAX_LENGTH = 32768                                # the model's documented context
MIN_PIXELS = 128 * 32 * 32                        # across all frames, Qwen's video floor


def settings() -> dict:
    s = dict(config.get("video_embed", default=None) or {})
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    return {
        "enabled": bool(s.get("enabled")),
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or 7503),
        "model": str(s.get("model") or DEFAULT_MODEL),
        # the MLX copy to load (a folder or a Hugging Face id); `model` is the name answers
        # carry and the repo the video processor comes from. Unset: `model` itself.
        "weights": os.path.expanduser(str(s.get("weights") or s.get("model") or DEFAULT_MODEL)),
        "precision": str(s.get("precision") or "8bit-mlx"),
        "fps": float(s.get("fps") or 1.0),
        "max_frames": int(s.get("max_frames") or 64),
        "total_pixels": int(s.get("total_pixels") or 10 * 768 * 32 * 32),
        "cache_limit_gb": float(s.get("cache_limit_gb") or 2),
    }


class Unreadable(Exception):
    """ffmpeg could not get frames out of the upload."""


def _tail(err: str, path: str) -> str:
    """ffmpeg's complaint without the temp file's path."""
    return err.replace(path, "<upload>").strip().splitlines()[-1][:160] if err.strip() else ""


def _probe(path: str) -> tuple[int, int, float, float]:
    """(width, height, fps, duration) as ffmpeg will DECODE it: a phone clip stored
    sideways with a rotation tag comes out of ffmpeg upright, so width and height swap."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate:stream_side_data=rotation"
                        ":stream_tags=rotate:format=duration,format_name", "-of", "json", path],
                       capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        st = d["streams"][0]
        fmt = d["format"]
    except Exception as e:                            # noqa: BLE001
        raise Unreadable(f"no video stream found ({_tail(r.stderr, path) or type(e).__name__})")
    if "image2" in fmt.get("format_name", "") or fmt.get("format_name", "").endswith("_pipe"):
        raise Unreadable(f"this is a still image ({fmt['format_name']}), not a video; "
                         "images go to /percept/embed")
    try:
        num, den = st["avg_frame_rate"].split("/")
        w, h, fps, dur = int(st["width"]), int(st["height"]), float(num) / float(den), float(fmt["duration"])
    except Exception as e:                            # noqa: BLE001
        raise Unreadable(f"no usable video stream ({type(e).__name__})")
    rot = st.get("tags", {}).get("rotate")
    for sd in st.get("side_data_list", []):
        rot = sd.get("rotation", rot)
    if rot is not None and abs(int(float(rot))) % 180 == 90:
        w, h = h, w
    return w, h, fps, dur


def frames(path: str, fps: float, max_frames: int):
    """(frames as a uint8 array T×H×W×3, source fps, source frame indices, duration).
    Indices spread evenly over the clip at `fps`, capped at `max_frames`; always an even
    count of at least 2 (the model packs frames in pairs)."""
    import numpy as np
    w, h, src_fps, dur = _probe(path)
    if not (w and h and src_fps > 0 and dur > 0):
        raise Unreadable(f"no usable video stream ({w}x{h}, {src_fps} fps, {dur} s)")
    total = max(1, int(round(dur * src_fps)))
    k = max(2, min(max_frames, int(dur * fps)))
    k -= k % 2
    idx = np.linspace(0, total - 1, k).round().astype(int)
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"select='{sel}'",
                        "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                       capture_output=True)
    n = len(r.stdout) // (w * h * 3)
    if r.returncode != 0 or n < 1 or len(r.stdout) % (w * h * 3):
        raise Unreadable(f"ffmpeg decoded no clean frames ({_tail(r.stderr.decode(errors='replace'), path)})")
    arr = np.frombuffer(r.stdout[: n * w * h * 3], np.uint8).reshape(n, h, w, 3)
    if n % 2:                                         # a frame lost at the very end: keep pairs
        arr = np.concatenate([arr, arr[-1:]])
        idx = np.append(idx[:n], idx[n - 1])
    return arr, src_fps, idx[: len(arr)], dur


class Embedder:
    """Loads and runs on ONE worker thread: MLX keeps its GPU stream per thread."""

    def __init__(self, s: dict):
        self.s = s
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="video-embed")
        self.loaded = threading.Event()
        self.error: str | None = None
        self.pool.submit(self._load)

    def _load(self) -> None:
        try:
            import mlx.core as mx
            from huggingface_hub import snapshot_download
            from mlx_embeddings.utils import load
            from transformers import Qwen3VLVideoProcessor
            mx.set_cache_limit(int(self.s["cache_limit_gb"] * 1024 ** 3))
            print(f"iris.video_embed: loading {self.s['weights']} ...", file=sys.stderr)
            self.model, proc = load(self.s["weights"])
            self.hf = proc.processor                  # transformers' Qwen3VLProcessor
            self.hf.video_processor = Qwen3VLVideoProcessor.from_pretrained(
                snapshot_download(self.s["model"]))
            self.loaded.set()
            print("iris.video_embed: ready", file=sys.stderr)
        except Exception as e:                        # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"iris.video_embed: FAILED to load: {self.error}", file=sys.stderr)

    def embed(self, path: str, text: str | None, fps: float, max_frames: int) -> dict:
        return self.pool.submit(self._embed, path, text, fps, max_frames).result()

    def _embed(self, path: str, text: str | None, fps: float, max_frames: int) -> dict:
        import mlx.core as mx
        import numpy as np
        from transformers.video_utils import VideoMetadata
        t0 = time.time()
        arr, src_fps, idx, dur = frames(path, fps, max_frames)
        content = [{"type": "video"}] + ([{"type": "text", "text": text}] if text else [])
        conv = [{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
                {"role": "user", "content": content}]
        prompt = self.hf.apply_chat_template([conv], tokenize=False, add_generation_prompt=True)
        meta = VideoMetadata(total_num_frames=int(round(dur * src_fps)), fps=src_fps, duration=dur,
                             frames_indices=idx.tolist(), width=arr.shape[2], height=arr.shape[1])
        batch = self.hf(text=prompt, videos=[arr], video_metadata=[meta], do_sample_frames=False,
                        size={"longest_edge": self.s["total_pixels"], "shortest_edge": MIN_PIXELS},
                        return_tensors="np", padding=True, truncation=True, max_length=MAX_LENGTH)
        # Qwen3-VL places a timestamp between frames, so each temporal pair is its own
        # block of vision tokens; mlx_vlm's position code expects one grid row per block.
        g = batch["video_grid_thw"]
        batch["video_grid_thw"] = np.repeat(
            np.concatenate([np.ones_like(g[:, :1]), g[:, 1:]], axis=1), g[:, 0], axis=0)
        ins = {k: mx.array(v) for k, v in batch.items() if hasattr(v, "shape")}
        vec = self.model(**ins).text_embeds
        mx.eval(vec)
        v = np.asarray(vec, dtype=np.float32).ravel()
        v /= np.linalg.norm(v)                        # the model normalizes in 16-bit; |v| came out 1.0004
        tokens = int(batch["input_ids"].shape[1])
        return {"vector": v.tolist(), "dim": int(v.shape[0]), "frames": int(len(arr)),
                "frame_times": [round(float(i) / src_fps, 3) for i in idx],
                "duration_seconds": round(dur, 3), "input_tokens": tokens,
                "truncated": tokens >= MAX_LENGTH, "elapsed_seconds": round(time.time() - t0, 3)}


def _app(s: dict):
    emb = Embedder(s)
    provenance = {"model": s["model"], "precision": s["precision"], "provider": "mac"}
    app = FastAPI(title="video-embed", description="one Qwen3-VL-Embedding vector per video")

    @app.get("/health")
    def health():
        return {"ok": emb.loaded.is_set(), "role": "video-embed", "model": s["model"],
                "loaded": emb.loaded.is_set(), "error": emb.error}

    @app.post("/embed")
    async def embed(video: UploadFile = File(...), text: str | None = Form(None),
                    fps: float | None = Form(None), max_frames: int | None = Form(None)):
        if not emb.loaded.is_set():
            raise HTTPException(503, f"video-embed: model {'failed: ' + emb.error if emb.error else 'loading'}")
        f = fps if fps and fps > 0 else s["fps"]
        m = max_frames if max_frames and max_frames >= 2 else s["max_frames"]
        suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
        with tempfile.NamedTemporaryFile(suffix=suffix, prefix="iris-video-") as tmp:
            while chunk := await video.read(8 << 20):
                tmp.write(chunk)
            tmp.flush()
            try:
                out = await run_in_threadpool(emb.embed, tmp.name, text or None, f, m)
            except Unreadable as e:
                print(f"iris.video_embed: unreadable {video.filename!r}: {e}", file=sys.stderr)
                raise HTTPException(422, f"video-embed: video could not be decoded ({e})")
            except Exception as e:                    # noqa: BLE001
                print(f"iris.video_embed: failed on {video.filename!r}: {type(e).__name__}: {e}",
                      file=sys.stderr)
                raise HTTPException(500, f"video-embed: model failed ({type(e).__name__})")
        print(f"iris.video_embed: {video.filename!r} {out['frames']} frames {out['input_tokens']} "
              f"tokens {out['elapsed_seconds']} s", file=sys.stderr)
        return out | provenance

    return app


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    import uvicorn
    print(f"iris.video_embed: POST /embed on http://{s['host']}:{s['port']} ({s['model']}, "
          f"{s['fps']} fps, max {s['max_frames']} frames)", file=sys.stderr)
    uvicorn.run(_app(s), host=s["host"], port=s["port"], log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
