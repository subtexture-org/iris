"""percept — Iris's non-LLM gazes on a CUDA card, behind the same contract irisd serves.

    POST /segment   prompts=<a,b,c> image=<file> [confidence] [polygon_verts] → {"regions":[…]}
    POST /embed     image=<file> [text=<str>] | text=<str>                  → {"vector":[…],"dim":2048}  (image+text → ONE joint vector)
    POST /embed-video  video=<file> [text] [fps] [max_frames]               → {"vector":[…],"dim","frames","frame_times",…}  (one vector per video)
    POST /pose      image=<file> [with_keypoints]                           → {"skeleton_png_b64","keypoints"}
    POST /depth     image=<file>                                            → {"depth_png_b64","min","max","width","height"}
    GET  /healthz                                                           → 200 once every model in PERCEPT_MODELS is hot, 503 before

Errors: 422 when the image cannot be decoded (the caller stops asking), 500 when a
model fails on a readable image (ask again later), 503 while the models load. A 200 is
always a real answer: never an empty body standing in for a failure.

Bodies are what iris/server.py returns for the same gazes, plus three provenance
fields on every answer — `model`, `precision`, `provider` — so a caller reading the
answer knows which network, at what precision, on whose hardware produced it, whether
the call came through the Iris door or straight to this node. The door forwards these
answers unchanged. Only `image` uploads — `image_path` is a Mac path and means nothing
on a Salad node.

Each model has its own lock, so embed, segment, pose and depth run side by side on the
card; /healthz reports the per-model queue so Iris can route around a busy node. Uploads land in a tempfile
because rtmlib wants a path and SAM3 wants a PIL image; both read it once.

The embed path is a transliteration of mlx_embeddings' qwen3_vl (the model the Mac
runs): same system instruction, same chat-template call with add_generation_prompt,
same last-non-padding-token pooling, same L2 normalization, so vectors from this node
and from the 8-bit MLX model share one embedding space (see deploy/salad-percept/RUNBOOK.md).
"""
from __future__ import annotations

import base64
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

app = FastAPI(title="percept", description="segment / embed / pose on CUDA")

# One lock PER MODEL (v1.2): embed, segment, pose and depth run side by side on the card
_locks = {"sam3": threading.Lock(), "embed": threading.Lock(), "pose": threading.Lock(), "depth": threading.Lock()}
_queue = {"sam3": 0, "embed": 0, "pose": 0, "depth": 0}       # gazes waiting or running, per model
_queue_lock = threading.Lock()
_models: dict = {}
# PERCEPT_MODELS picks which gazes this node loads (comma list); the same image then
# serves a full percept node or a single-model one such as the 8B embedder.
PERCEPT_MODELS = [m.strip() for m in os.environ.get("PERCEPT_MODELS", "pose,sam3,embed,depth").split(",") if m.strip()]
_ready = {name: False for name in PERCEPT_MODELS}
_boot_error: Optional[str] = None

EMBED_MODEL = os.environ.get("EMBED_MODEL", "Qwen/Qwen3-VL-Embedding-2B")
# EMBED_QUANT=int8 loads the language trunk in 8-bit (bitsandbytes) and keeps the vision
# tower in bf16: how an 8B embedder fits a 12 GB card.
EMBED_QUANT = os.environ.get("EMBED_QUANT", "").strip().lower()
ROLE = os.environ.get("PERCEPT_ROLE", "percept")
DEPTH_MODEL = os.environ.get("DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Base-hf")
PROVIDER = os.environ.get("PERCEPT_PROVIDER", "salad")
# Provenance stamped on every answer. A vector from this node is the same network as
# the Mac's 8-bit MLX copy at a different precision — same space, not the same bytes —
# so it must be labelled at the source, not by whoever relays it.
_PROVENANCE = {
    "sam3":  {"model": "facebook/sam3", "precision": "fp32+bf16-autocast", "provider": PROVIDER},
    "embed": {"model": EMBED_MODEL, "precision": "int8-bnb-cuda" if EMBED_QUANT == "int8" else "bf16-cuda",
              "provider": PROVIDER},
    "pose":  {"model": "rtmlib/RTMW-x-l", "precision": "onnx-cuda", "provider": PROVIDER},
    "depth": {"model": DEPTH_MODEL, "precision": "fp16-cuda", "provider": PROVIDER},
}
EMBED_INSTRUCTION = "Represent the user's input."
# The model's own documented limit (Qwen/Qwen3-VL-Embedding-2B: "Context Length: 32k").
# This was once 8192, a quarter of what the model takes, and it truncated silently so a long text came back
# as a vector for its first quarter with nothing said.
# Anything longer than this is still cut, so the server now says so in its answer.
EMBED_MAX_LENGTH = int(os.environ.get("EMBED_MAX_LENGTH", "32768"))
# mlx_embeddings.models.qwen3_vl.processor: IMAGE_FACTOR = 32; these ride the image
# content item exactly as the Mac sends them.
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR


def _log(msg: str) -> None:
    print(f"percept: {msg}", file=sys.stderr, flush=True)


def _vram(label: str) -> None:
    try:
        import torch
        a = torch.cuda.memory_allocated() / 2**20
        r = torch.cuda.memory_reserved() / 2**20
        _log(f"vram after {label}: allocated {a:.0f} MiB, reserved {r:.0f} MiB")
    except Exception:
        pass


# ── loaders ──────────────────────────────────────────────────────────────────
def _load_pose():
    from rtmlib import Wholebody
    device = os.environ.get("POSE_DEVICE", "cuda")
    _log(f"loading RTMW whole-body pose (rtmlib/onnxruntime, device={device})")
    _models["pose"] = Wholebody(mode="performance", to_openpose=False,
                                backend="onnxruntime", device=device)
    _ready["pose"] = True


def _load_sam3():
    import torch
    from sam3.model_builder import build_sam3_image_model
    ckpt = os.environ.get("SAM3_CHECKPOINT", "/app/models/sam3/sam3.pt")
    _log(f"loading SAM3 image model from {ckpt}")
    with torch.inference_mode():
        # fp32 weights as shipped, bf16 only via autocast at call time: casting the
        # whole model to bf16 causes SAM3 to return zero regions at every confidence.
        _models["sam3"] = build_sam3_image_model(checkpoint_path=ckpt, load_from_HF=False)
    _ready["sam3"] = True
    _vram("sam3")


class _Qwen3VLForEmbedding:
    """The embedding head is the bare Qwen3-VL trunk: last hidden state, no lm_head.
    Same weights layout as the checkpoint (model.language_model / model.visual)."""

    def __init__(self, repo: str):
        import torch
        from transformers import Qwen3VLProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLConfig, Qwen3VLModel, Qwen3VLPreTrainedModel)

        class _Trunk(Qwen3VLPreTrainedModel):
            # no `config: Qwen3VLConfig` annotation here: transformers resolves class
            # annotations at definition time and this class lives inside a function
            config_class = Qwen3VLConfig
            _checkpoint_conversion_mapping = {}

            def __init__(self, config):
                super().__init__(config)
                self.model = Qwen3VLModel(config)
                self.post_init()

            def forward(self, **kw):
                return self.model(**kw).last_hidden_state

        if EMBED_QUANT == "int8":
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual"])
            self.model = _Trunk.from_pretrained(repo, dtype=torch.bfloat16, quantization_config=q,
                                                device_map={"": 0}).eval()
        else:
            self.model = _Trunk.from_pretrained(repo, dtype=torch.bfloat16).to("cuda").eval()
        # padding_side right, like mlx_embeddings' prepare_embedding_inputs
        self.processor = Qwen3VLProcessor.from_pretrained(repo, padding_side="right")

    def embed_video(self, path: str, text: Optional[str], fps: float, max_frames: int) -> dict:
        """One vector for a whole video, in the same space as /embed: same instruction,
        same last-token pooling. Frames as iris/video_embed.py takes them (_video_frames)."""
        import torch
        from transformers.video_utils import VideoMetadata
        arr, src_fps, idx, dur = _video_frames(path, fps, max_frames)
        content = [{"type": "video"}] + ([{"type": "text", "text": text}] if text else [])
        conv = [{"role": "system", "content": [{"type": "text", "text": EMBED_INSTRUCTION}]},
                {"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template([conv], tokenize=False, add_generation_prompt=True)
        meta = VideoMetadata(total_num_frames=int(round(dur * src_fps)), fps=src_fps, duration=dur,
                             frames_indices=idx.tolist(), width=arr.shape[2], height=arr.shape[1])
        batch = self.processor(text=prompt, videos=[arr], video_metadata=[meta], do_sample_frames=False,
                               size={"longest_edge": VIDEO_TOTAL_PIXELS, "shortest_edge": VIDEO_MIN_PIXELS},
                               return_tensors="pt", padding=True, truncation=True,
                               max_length=EMBED_MAX_LENGTH)
        tokens = int(batch["input_ids"].shape[1])
        batch = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in batch.items()}
        with torch.inference_mode():
            hidden = self.model(**batch)
            mask = batch["attention_mask"]
            last = mask.shape[1] - mask.flip(dims=[1]).argmax(dim=1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
            vec = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)[0].cpu().numpy()
        return {"vector": vec.astype(np.float32).tolist(), "dim": int(vec.shape[0]),
                "frames": int(len(arr)), "frame_times": [round(float(i) / src_fps, 3) for i in idx],
                "duration_seconds": round(dur, 3), "input_tokens": tokens,
                "truncated": tokens >= EMBED_MAX_LENGTH}

    def embed(self, item: dict) -> np.ndarray:
        import torch
        content = []
        if item.get("image") is not None:
            content.append({"type": "image", "image": item["image"],
                            "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS})
        if item.get("text"):
            content.append({"type": "text", "text": item["text"]})
        if not content:
            content.append({"type": "text", "text": "NULL"})
        conv = [{"role": "system", "content": [{"type": "text", "text": EMBED_INSTRUCTION}]},
                {"role": "user", "content": content}]
        batch = self.processor.apply_chat_template(
            [conv], tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, padding=True, truncation=True,
            max_length=EMBED_MAX_LENGTH)
        # how many tokens the model actually saw, and whether anything was cut: a caller
        # embedding a long document has no other way to find out.
        self.last_tokens = int(batch["input_ids"].shape[1])
        self.last_truncated = self.last_tokens >= EMBED_MAX_LENGTH
        batch = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in batch.items()}
        with torch.inference_mode():
            hidden = self.model(**batch)                       # (1, T, D)
            mask = batch["attention_mask"]
            last = mask.shape[1] - mask.flip(dims=[1]).argmax(dim=1) - 1
            pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
            vec = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        return vec[0].cpu().numpy().astype(np.float32)


# Video frames, exactly as iris/video_embed.py takes them (Qwen3-VL-Embedding's own video
# defaults): 1 frame a second, at most 64, an even count of at least 2, about 7.9
# megapixels across all frames together. ffmpeg decodes, so a rotated phone clip comes
# out upright.
VIDEO_FPS = 1.0
VIDEO_MAX_FRAMES = 64
VIDEO_TOTAL_PIXELS = 10 * 768 * 32 * 32
VIDEO_MIN_PIXELS = 128 * 32 * 32


class _VideoUnreadable(Exception):
    pass


def _video_tail(err: str, path: str) -> str:
    return err.replace(path, "<upload>").strip().splitlines()[-1][:160] if err.strip() else ""


def _video_probe(path: str) -> tuple:
    import json
    import subprocess
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,avg_frame_rate:stream_side_data=rotation"
                        ":stream_tags=rotate:format=duration,format_name", "-of", "json", path],
                       capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        st, fmt = d["streams"][0], d["format"]
    except Exception as e:                                     # noqa: BLE001
        raise _VideoUnreadable(f"no video stream found ({_video_tail(r.stderr, path) or type(e).__name__})")
    if "image2" in fmt.get("format_name", "") or fmt.get("format_name", "").endswith("_pipe"):
        raise _VideoUnreadable(f"this is a still image ({fmt['format_name']}), not a video")
    try:
        num, den = st["avg_frame_rate"].split("/")
        w, h, fps, dur = int(st["width"]), int(st["height"]), float(num) / float(den), float(fmt["duration"])
    except Exception as e:                                     # noqa: BLE001
        raise _VideoUnreadable(f"no usable video stream ({type(e).__name__})")
    rot = st.get("tags", {}).get("rotate")
    for sd in st.get("side_data_list", []):
        rot = sd.get("rotation", rot)
    if rot is not None and abs(int(float(rot))) % 180 == 90:
        w, h = h, w
    return w, h, fps, dur


def _video_frames(path: str, fps: float, max_frames: int):
    import subprocess
    w, h, src_fps, dur = _video_probe(path)
    if not (w and h and src_fps > 0 and dur > 0):
        raise _VideoUnreadable(f"no usable video stream ({w}x{h}, {src_fps} fps, {dur} s)")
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
        raise _VideoUnreadable(f"ffmpeg decoded no clean frames "
                               f"({_video_tail(r.stderr.decode(errors='replace'), path)})")
    arr = np.frombuffer(r.stdout[: n * w * h * 3], np.uint8).reshape(n, h, w, 3)
    if n % 2:                                                  # keep frames in pairs
        arr = np.concatenate([arr, arr[-1:]])
        idx = np.append(idx[:n], idx[n - 1])
    return arr, src_fps, idx[: len(arr)], dur


def _load_embed():
    _log(f"loading embed model {EMBED_MODEL} ({EMBED_QUANT or 'bf16'})")
    _models["embed"] = _Qwen3VLForEmbedding(EMBED_MODEL)
    _ready["embed"] = True
    _vram("embed")


def _load_depth():
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    device = os.environ.get("DEPTH_DEVICE", "cuda")
    _log(f"loading Depth Anything V2 Base from {DEPTH_MODEL} (device={device})")
    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL, torch_dtype=torch.float16).to(device)
    model.eval()
    _models["depth"] = (processor, model)
    _ready["depth"] = True
    _vram("depth")


def _boot():
    """Each gaze loads on its own; one failing never hides the others. /healthz stays
    503 until every model it loads is hot, so a node missing a model is never handed work, but
    its log says exactly which one and why."""
    global _boot_error
    t0 = time.time()
    errors = []
    loaders = {"pose": _load_pose, "sam3": _load_sam3, "embed": _load_embed, "depth": _load_depth}
    for name in PERCEPT_MODELS:
        loader = loaders[name]
        try:
            loader()
        except Exception as e:                                 # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}")
            _log(f"LOAD FAILED {errors[-1]}")
    if errors:
        _boot_error = "; ".join(errors)
    else:
        _log(f"all gazes hot in {time.time() - t0:.0f}s")



@app.on_event("startup")
def _startup():
    threading.Thread(target=_boot, name="percept-boot", daemon=True).start()


# ── helpers ──────────────────────────────────────────────────────────────────
class _Upload:
    """The upload as a tempfile path; removed on exit. 400 when no image came."""

    def __init__(self, upload: Optional[UploadFile]):
        self.upload = upload
        self.path: Optional[Path] = None

    async def __aenter__(self) -> Path:
        if self.upload is None:
            raise HTTPException(400, "image upload required (image_path is not a thing here)")
        suffix = Path(self.upload.filename or "img.png").suffix or ".png"
        fd, name = tempfile.mkstemp(suffix=suffix, prefix="percept_")
        self.path = Path(name)
        with os.fdopen(fd, "wb") as f:
            f.write(await self.upload.read())
        return self.path

    async def __aexit__(self, *exc):
        if self.path is not None:
            try:
                self.path.unlink()
            except OSError:
                pass


class _gaze:
    """Hold the model's lock and count the wait so /healthz can report queue depth."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        with _queue_lock:
            _queue[self.name] += 1
        _locks[self.name].acquire()
        return self

    def __exit__(self, *exc):
        _locks[self.name].release()
        with _queue_lock:
            _queue[self.name] -= 1


def _locked(name: str, fn, *a):
    with _gaze(name):
        return fn(*a)


async def _work(name: str, fn, *a):
    """Wait for the model and run it on a worker thread, never on the web loop: running
    on the loop would block /healthz for the duration of a gaze and make a busy node
    appear dead."""
    return await run_in_threadpool(_locked, name, fn, *a)


def _unreadable(gaze: str, e: Exception):
    """The image itself cannot be decoded: 422, and the caller stops asking."""
    _log(f"{gaze}: image unreadable ({type(e).__name__}: {str(e)[:160]})")
    return HTTPException(422, f"{gaze}: image could not be decoded ({type(e).__name__})")


def _failed(gaze: str, e: Exception):
    """The model failed on a readable image: 500, and the caller asks again later. Never
    a 200 that looks like 'found nothing'."""
    _log(f"{gaze}: failed ({type(e).__name__}: {str(e)[:160]})")
    return HTTPException(500, f"{gaze}: model failed ({type(e).__name__})")


def _require(name: str):
    if name not in _ready:
        raise HTTPException(404, f"{name} is not served by this node")
    if not _ready[name]:
        detail = _boot_error or f"{name} still loading"
        raise HTTPException(503, detail, headers={"Retry-After": "10"})
    return _models[name]


def _mask_to_polygon(mask_bool: np.ndarray, target_verts: int = 16):
    """Verbatim from iris.eye.Eye._mask_to_polygon: largest external contour,
    Douglas-Peucker to ~target_verts. (poly_str, n) or (None, 0)."""
    import cv2
    m = np.asarray(mask_bool).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0
    c = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    lo, hi, best = 0.001, 0.08, c
    for _ in range(12):
        mid = (lo + hi) / 2
        approx = cv2.approxPolyDP(c, mid * peri, True)
        if len(approx) > target_verts:
            lo = mid
        else:
            hi = mid
            best = approx
    pts = best.reshape(-1, 2)
    return ";".join(f"{int(x)},{int(y)}" for x, y in pts), len(pts)


def _np(t) -> np.ndarray:
    """A tensor (bf16 under autocast, bool masks) → numpy; numpy has no bf16."""
    if not hasattr(t, "detach"):
        return np.asarray(t)
    t = t.detach()
    if t.is_floating_point():
        t = t.float()
    return t.cpu().numpy()


# ── routes ───────────────────────────────────────────────────────────────────
@app.get("/healthz")
async def healthz():
    # on the loop, not the threadpool: gazes waiting on a model lock hold pool threads,
    # and the health check must never queue behind them
    ok = all(_ready.values())
    with _queue_lock:
        q = dict(_queue)
    body = {"ok": ok, "ready": dict(_ready), "role": ROLE,
            "queue": q, "queue_total": sum(q.values())}
    if _boot_error:
        body["error"] = _boot_error
    return JSONResponse(body, status_code=200 if ok else 503)


@app.post("/segment")
async def segment(prompts: str = Form(...),
                  image: Optional[UploadFile] = File(None),
                  confidence: float = Form(0.4),
                  polygon_verts: int = Form(16)):
    model = _require("sam3")
    prompt_list = [s.strip() for s in prompts.split(",") if s.strip()]
    async with _Upload(image) as p:
        regions = await _work("sam3", _segment, model, p, prompt_list, confidence, polygon_verts)
        return {"regions": regions} | _PROVENANCE["sam3"]


def _segment(model, path: Path, prompts: list, confidence: float, polygon_verts: int) -> list:
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    regions: list = []
    # bf16 autocast, as in Meta's own example: the checkpoint's heads are bf16 and the
    # image tower's inputs arrive fp32 — without autocast set_image fails with
    # "mat1 and mat2 must have the same dtype".
    autocast = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    try:
        image = Image.open(str(path)).convert("RGB")
    except Exception as e:                                     # noqa: BLE001
        raise _unreadable("segment", e)
    try:
        proc = Sam3Processor(model, confidence_threshold=confidence)
        with torch.inference_mode(), autocast:
            state = proc.set_image(image)
    except Exception as e:                                     # noqa: BLE001
        raise _failed("segment", e)
    for prompt in prompts:
        try:
            with torch.inference_mode(), autocast:
                proc.reset_all_prompts(state)
                state = proc.set_text_prompt(state=state, prompt=prompt)
                masks = _np(state["masks"])
                boxes = _np(state["boxes"])
                scores = _np(state["scores"])
        except Exception as e:                                 # noqa: BLE001
            # one noun failing must not pass for "that noun found nothing"
            raise _failed(f"segment {prompt!r}", e)
        for i in range(len(masks)):
            m = masks[i]
            if m.ndim == 3:
                m = m[0]
            m = m.astype(bool)
            poly, nv = _mask_to_polygon(m, target_verts=polygon_verts)
            x0, y0, x1, y1 = (float(v) for v in boxes[i])
            regions.append({
                "prompt": prompt,
                "score": round(float(scores[i]), 4),
                "bbox": [round(x0), round(y0), round(x1), round(y1)],
                "area": int(m.sum()),
                "polygon": poly,
                "verts": nv,
            })
    return regions


@app.post("/embed-video")
async def embed_video(video: Optional[UploadFile] = File(None), text: Optional[str] = Form(None),
                      fps: Optional[float] = Form(None), max_frames: Optional[int] = Form(None)):
    """One vector for a whole video, in the same space as /embed. Same answer shape as
    iris/video_embed.py's POST /embed, so the door can send a video to either."""
    model = _require("embed")
    if video is None:
        raise HTTPException(400, "video required")
    f = fps if fps and fps > 0 else VIDEO_FPS
    m = max_frames if max_frames and max_frames >= 2 else VIDEO_MAX_FRAMES
    suffix = os.path.splitext(video.filename or "")[1] or ".mp4"
    t0 = time.time()
    with tempfile.NamedTemporaryFile(suffix=suffix, prefix="percept-video-") as tmp:
        while chunk := await video.read(8 << 20):
            tmp.write(chunk)
        tmp.flush()
        try:
            out = await _work("embed", model.embed_video, tmp.name, text or None, f, m)
        except _VideoUnreadable as e:
            raise HTTPException(422, f"embed-video: video could not be decoded ({e})")
        except HTTPException:
            raise
        except Exception as e:                                 # noqa: BLE001
            raise _failed("embed-video", e)
    _log(f"embed-video: {out['frames']} frames {out['input_tokens']} tokens {time.time() - t0:.1f} s")
    return out | {"elapsed_seconds": round(time.time() - t0, 3)} | _PROVENANCE["embed"]


@app.post("/embed")
async def embed(image: Optional[UploadFile] = File(None),
                text: Optional[str] = Form(None)):
    """One vector. image alone, text alone, or image AND text embedded jointly (the
    model takes both in one input) — never text silently winning over an image."""
    model = _require("embed")
    if image is None:
        if not text:
            raise HTTPException(400, "image or text required")
        vec = await _work("embed", model.embed, {"text": text})
        return ({"vector": vec.tolist(), "dim": int(vec.shape[0]),
                 "input_tokens": model.last_tokens, "truncated": model.last_truncated}
                | _PROVENANCE["embed"])
    async with _Upload(image) as p:
        try:
            from PIL import Image
            with Image.open(str(p)) as im:
                im.verify()
        except Exception as e:                                 # noqa: BLE001
            raise _unreadable("embed", e)
        try:
            vec = await _work("embed", model.embed, {"image": str(p), "text": text or None})
        except Exception as e:                                 # noqa: BLE001
            raise _failed("embed", e)
        return ({"vector": vec.tolist(), "dim": int(vec.shape[0]),
                 "input_tokens": model.last_tokens, "truncated": model.last_truncated}
                | _PROVENANCE["embed"])


@app.post("/pose")
async def pose(image: Optional[UploadFile] = File(None),
               with_keypoints: bool = Form(True)):
    model = _require("pose")
    async with _Upload(image) as p:
        return await _work("pose", _pose, model, p, with_keypoints) | _PROVENANCE["pose"]


def _pose(model, path: Path, with_keypoints: bool) -> dict:
    """Skeleton PNG on black + one [[x,y,c],…] list per person (133 COCO-WholeBody
    joints); `keypoints` is [] when nobody is in the image. 422 when the image cannot
    be decoded, 500 when the model fails."""
    import cv2
    from rtmlib import draw_skeleton
    img = cv2.imread(str(path))
    if img is None:
        raise _unreadable("pose", ValueError("cv2.imread returned nothing"))
    try:
        # The detector runs here, not inside the library's own call: with no person
        # found, that call estimates a pose over the whole frame and returns one
        # made-up skeleton. No box means nobody, and nobody is an empty result.
        boxes = model.det_model(img)
        if len(boxes):
            keypoints, scores = model.pose_model(img, bboxes=boxes)   # (N,133,2), (N,133)
        else:
            keypoints, scores = np.zeros((0, 133, 2)), np.zeros((0, 133))
    except Exception as e:                                     # noqa: BLE001
        raise _failed("pose", e)
    result: dict = {}
    try:
        canvas = np.zeros_like(img)
        canvas = draw_skeleton(canvas, keypoints, scores, kpt_thr=0.3)
        ok, buf = cv2.imencode(".png", canvas)
        if ok:
            result["skeleton_png_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
    except Exception as e:                                     # noqa: BLE001
        _log(f"pose: skeleton draw failed ({type(e).__name__})")
    if with_keypoints:
        poses = []
        for person_kpts, person_scores in zip(keypoints, scores):
            poses.append([[float(x), float(y), float(c)]
                          for (x, y), c in zip(person_kpts, person_scores)])
        result["keypoints"] = poses                            # [] = nobody, per the contract
    return result


@app.post("/depth")
async def depth(image: Optional[UploadFile] = File(None)):
    model = _require("depth")
    async with _Upload(image) as p:
        return await _work("depth", _depth, model, p) | _PROVENANCE["depth"]


def _depth(model_tuple, path: Path) -> dict:
    """Monocular depth estimation via Depth Anything V2 Base.
    Returns normalized 8-bit depth PNG (base64) plus min/max and dimensions."""
    import torch
    from PIL import Image
    import cv2
    processor, model = model_tuple
    try:
        raw_image = Image.open(str(path)).convert("RGB")
    except Exception as e:                                     # noqa: BLE001
        raise _unreadable("depth", e)
    try:
        inputs = processor(images=raw_image, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        if model.dtype == torch.float16:
            inputs = {k: v.half() if v.is_floating_point() else v for k, v in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
            post_processed = processor.post_process_depth_estimation(
                outputs,
                target_sizes=[(raw_image.height, raw_image.width)]
            )
            predicted_depth = post_processed[0]["predicted_depth"]
        depth_np = predicted_depth.detach().cpu().numpy()
        d_min, d_max = float(depth_np.min()), float(depth_np.max())
        norm = (depth_np - d_min) / (d_max - d_min + 1e-8)
        depth_u8 = (norm * 255.0).astype(np.uint8)
        ok, buf = cv2.imencode(".png", depth_u8)
        if not ok:
            raise RuntimeError("cv2.imencode could not write the depth PNG")
        depth_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return {
            "depth_png_b64": depth_b64,
            "min": round(d_min, 4),
            "max": round(d_max, 4),
            "width": raw_image.width,
            "height": raw_image.height,
        }
    except Exception as e:                                     # noqa: BLE001
        raise _failed("depth", e)

