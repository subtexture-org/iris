"""video_embed — one Qwen3-VL-Embedding vector for a whole video: the frames and the pass.

Not a server of its own. The 8B embedder (iris/embed8b.py) loads the model once and
serves pictures and text at POST /embed and videos at POST /embed-video, with this
module doing the video half. The door sends every video to this machine
(/percept/video-embed), so a large clip never crosses the network; picture and text
vectors may come from a remote 8B node instead. Video vectors get an index of their
own.

Frames follow Qwen3-VL-Embedding's own video defaults (QwenLM/Qwen3-VL-Embedding,
src/models/qwen3_vl_embedding.py): 1 frame per second, at most 64 frames spread evenly
over the clip, and about 7.9 megapixels across all frames together. A long clip
therefore gets more, smaller frames. Each frame carries its time in the prompt
("<3.5 seconds>"), as the model was trained. ffmpeg decodes, so a phone clip stored
sideways with a rotation tag is read upright.

mlx_embeddings 0.1.0 refuses video ("not supported by the custom MLX processor"), and
mlx_vlm's position code treats a video as ONE block of tokens where Qwen3-VL's own code
splits it per frame (the timestamps sit between frames). So the pass brings the
transformers video processor and passes the grid one frame pair per row, matching the
PyTorch model on the same frames.
"""
from __future__ import annotations

import json
import subprocess
import time

INSTRUCTION = "Represent the user's input."       # the model's default; same as /embed
MAX_LENGTH = 32768                                # the model's documented context
MIN_PIXELS = 128 * 32 * 32                        # across all frames, Qwen's video floor
FPS = 1.0
MAX_FRAMES = 64
TOTAL_PIXELS = 10 * 768 * 32 * 32                 # across all frames


def attach_video_processor(processor, repo: str):
    """The transformers processor inside an mlx_embeddings processor, given the video
    processor of `repo` (the MLX copy does not carry one). Returns the inner processor."""
    from huggingface_hub import snapshot_download
    from transformers import Qwen3VLVideoProcessor
    hf = processor.processor
    hf.video_processor = Qwen3VLVideoProcessor.from_pretrained(snapshot_download(repo))
    return hf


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


def embed(model, hf, path: str, text: str | None, fps: float = FPS, max_frames: int = MAX_FRAMES,
          total_pixels: int = TOTAL_PIXELS) -> dict:
    """One unit-length vector for the video at `path` (an MLX model and the processor
    from attach_video_processor). Raises Unreadable when ffmpeg gets no frames."""
    import mlx.core as mx
    import numpy as np
    from transformers.video_utils import VideoMetadata
    t0 = time.time()
    arr, src_fps, idx, dur = frames(path, fps, max_frames)
    content = [{"type": "video"}] + ([{"type": "text", "text": text}] if text else [])
    conv = [{"role": "system", "content": [{"type": "text", "text": INSTRUCTION}]},
            {"role": "user", "content": content}]
    prompt = hf.apply_chat_template([conv], tokenize=False, add_generation_prompt=True)
    meta = VideoMetadata(total_num_frames=int(round(dur * src_fps)), fps=src_fps, duration=dur,
                         frames_indices=idx.tolist(), width=arr.shape[2], height=arr.shape[1])
    batch = hf(text=prompt, videos=[arr], video_metadata=[meta], do_sample_frames=False,
               size={"longest_edge": total_pixels, "shortest_edge": MIN_PIXELS},
               return_tensors="np", padding=True, truncation=True, max_length=MAX_LENGTH)
    # Qwen3-VL places a timestamp between frames, so each temporal pair is its own
    # block of vision tokens; mlx_vlm's position code expects one grid row per block.
    g = batch["video_grid_thw"]
    batch["video_grid_thw"] = np.repeat(
        np.concatenate([np.ones_like(g[:, :1]), g[:, 1:]], axis=1), g[:, 0], axis=0)
    ins = {k: mx.array(v) for k, v in batch.items() if hasattr(v, "shape")}
    vec = model(**ins).text_embeds
    mx.eval(vec)
    v = np.asarray(vec, dtype=np.float32).ravel()
    v /= np.linalg.norm(v)                        # the model normalizes in 16-bit; |v| came out 1.0004
    tokens = int(batch["input_ids"].shape[1])
    return {"vector": v.tolist(), "dim": int(v.shape[0]), "frames": int(len(arr)),
            "frame_times": [round(float(i) / src_fps, 3) for i in idx],
            "duration_seconds": round(dur, 3), "input_tokens": tokens,
            "truncated": tokens >= MAX_LENGTH, "elapsed_seconds": round(time.time() - t0, 3)}
