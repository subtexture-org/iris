"""Iris — the DOOR. The one address every caller knows (:1215), and nothing here
can block.

WHY TWO PROCESSES (decided 2026-09-01, after the measurement below):

    MLX binds its Metal command stream to the thread that created it. A model call
    on any other thread aborts in C++ — uncatchable, kills the process (the 9694
    crash). So every gaze is `async def` and runs ON the event loop, main thread,
    one at a time. That was the design, and it is still the design for the gazes.

    The 2026-08-26 fix moved /render and /upscale to worker threads (they are pure
    HTTP to Arke, zero MLX). It was necessary and it was not enough: the event loop
    is still the DOORWAY. It accepts every request, dispatches it to the pool, and
    sends the response back when the thread finishes. While a 20-second caption
    holds the loop, a finished render cannot leave and a new one cannot enter.
    Measured 2026-09-01: /health — a threadpool route that does nothing — stalled
    11-20s, every ~20s, for four straight minutes under the production load.

    A THREAD cannot escape the main thread's loop. A PROCESS can, because it has a
    main thread of its own. So the models moved out:

        Horae ─┐
               ├─→ iris  :1215  (THIS — router, no MLX imported into memory, never blocks)
        Pool ──┘        ├─→ arke  :1216  →  forge boxes     (render lane, network)
                        └─→ irisd :1218  →  MLX models      (local-GPU lane, main thread)

    Same shape as Arke — one door in front of a backend that owns its own
    constraints. Renders never wait on Qwen. Perception blocks only itself.

WHAT LIVES HERE (network lane): /render, /upscale, /neoforge/*, /health. The route
BODIES are server.py's own functions, re-registered on this app — one body per route,
no copy to drift. Importing server.py loads NO model: eye.py imports MLX lazily inside
methods, Eye() is a bag of names until a gaze fires, and server.app's startup hooks
belong to server.app, which never starts in this process.

EVERYTHING ELSE is forwarded to irisd verbatim — method, path, query, headers, body in;
status, body, content-type, Retry-After out. The proxy is `async def` on purpose: it is
awaiting sockets, never computing, so the loop stays free at all times. irisd down →
503 {"unavailable": "model_server", "reason": "backend_down"}, the bounce contract
every caller already honours.

LIFECYCLE: `iris start|stop|restart|status` is the whole rig — this door, irisd, and
Arke — so the operator's verbs mean what they meant yesterday (stop stops the pair;
now the trio). `irisd start|stop|restart|status` cycles the models
alone, for a tier change that should not cost a second of render time. The door starts
serving renders the instant it binds; perception 503s until irisd's models are hot.
"""
from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from . import __version__, config
from . import server as _mlx
from . import telemetry
from .eye import RenderUnavailableError, SeePassError

app = FastAPI(
    title="Iris",
    version=__version__,
    description="The door. Render lane served here; every gaze forwarded to irisd.",
)

# ── the network lane, re-registered from server.py (one body per route) ─────────
app.middleware("http")(_mlx._assert_caller_timeout)


@app.middleware("http")
async def _count(request: Request, call_next):
    """One count per finished request in telemetry.last2h (GETs are polls, not work)."""
    if request.method == "GET":
        return await call_next(request)
    t0 = time.monotonic()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        telemetry.last2h.record(telemetry.kind_of(request.url.path), status < 500,
                                (time.monotonic() - t0) * 1000)
app.exception_handler(RenderUnavailableError)(_mlx._render_unavailable_handler)
app.exception_handler(SeePassError)(_mlx._see_pass_handler)
app.on_event("startup")(_mlx._assert_timeout_ordering)

app.post("/render")(_mlx.render)
app.post("/upscale")(_mlx.upscale)
app.get("/neoforge/internal/ping")(_mlx.neoforge_ping)
app.get("/neoforge/sdapi/v1/sd-models")(_mlx.neoforge_sd_models)
app.get("/neoforge/sdapi/v1/loras")(_mlx.neoforge_loras)


# ── where irisd lives ───────────────────────────────────────────────────────────
def _door_port() -> int:
    return int(config.get("server", "port", default=1215) or 1215)


def _mlx_port() -> int:
    return int(config.get("mlx", "port", default=1218) or 1218)


def _mlx_base() -> str:
    host = config.get("mlx", "host") or "127.0.0.1"
    return f"http://{host}:{_mlx_port()}"


# ── /health: the door's own, with irisd as a FIELD, never a dependency ──────────
# §5.2 item 4 of the 08-25 doc: the 2026-08-23 six-hour stall was invisible partly
# because health blocked too. This one answers in milliseconds whatever irisd is doing.
# The irisd probe distinguishes three states by HOW it fails: connect refused → down;
# connected but no answer inside 0.5s → up and BUSY (its loop is inside a gaze — that is
# the exact condition this split exists for, and it is normal, not an alarm); answered
# → up, and its readiness is cached so a busy tick still reports the last true roster.
_last_mlx: dict = {}
_last_mlx_at: float | None = None


@app.get("/health")
def health():
    global _last_mlx, _last_mlx_at
    base = _mlx_base()
    mlx: dict = {"url": base, "up": False, "busy": False}
    try:
        # read=0.5: an idle irisd answers /health in 10-170ms (measured 2026-09-01), so
        # half a second is generous — and it is the CEILING on this route's latency
        # whenever irisd is in a gaze. At 2.0 the door's health sat at 2.06s median
        # under load, all of it this wait. Cut it and the door answers in ~0.5s worst case.
        r = httpx.get(base + "/health",
                      timeout=httpx.Timeout(connect=1.0, read=0.5, write=1.0, pool=1.0))
        if r.status_code == 200:
            _last_mlx, _last_mlx_at = r.json(), time.time()
            mlx["up"] = True
        else:
            mlx["up"] = True
            mlx["error"] = f"HTTP {r.status_code}"
    except httpx.ReadTimeout:
        mlx["up"], mlx["busy"] = True, True     # listener accepted; the loop is in a gaze
    except (httpx.ConnectError, httpx.ConnectTimeout):
        mlx["up"] = False
    except Exception as e:                       # never let the probe take health down
        mlx["error"] = f"{type(e).__name__}: {e}"[:160]
    if _last_mlx_at is not None:
        mlx["age_s"] = round(time.time() - _last_mlx_at, 1)
    ready = dict(_last_mlx.get("ready") or
                 {"sam3": False, "vl": False, "embed": False, "text": False})
    if not mlx["up"]:
        ready = {k: False for k in ready}         # a dead irisd is not ready, whatever it said last
    from . import percept
    if percept.spec() is not None:            # keep the roster warm; never block on it
        threading.Thread(target=percept.refresh, name="percept-refresh", daemon=True).start()
    # Models switched off in config (models.load_at_boot: false) are not a fault: they will
    # never become ready and nothing is broken. Say so in `models_off`, raise no alarm.
    models_off = config.get("models", "load_at_boot", default=True) is False
    down = list(_alarm.down_now())
    if not mlx["up"]:
        down.append("irisd")                      # the moment it is gone, not two ticks later
    elif not all(ready.values()) and not models_off:
        down.append("models")                     # listening but not serving is not ok
    body = {
        "ok": not down,
        "role": "door",
    }
    if down:
        body["alarm"] = _alarm.text() or "; ".join(sorted(set(down)))
        body["down"] = sorted(set(down))
    return body | {
        "config_source": config.source(),
        "tier": _last_mlx.get("tier") or config.get("tier") or "max",
        "models": _last_mlx.get("models") or {},
        "ready": ready,
        "models_off": models_off,
        "mlx": mlx,
        "percept": percept.snapshot(),
        "last2h": telemetry.last2h.snapshot(),
        "sidecars": telemetry.sidecars(),
    } | ({"gen": g} if (g := _gen_summary()) is not None else {})


@app.get("/iris/health", tags=["health"],
         summary="The door's health from memory only: alarms, sidecars, two-hour counts")
def iris_health():
    """Reads memory and nothing else, so it answers in milliseconds whatever irisd or a
    sidecar is doing. Sidecar states are at most telemetry.POLL_S old (see age_s);
    /health still probes irisd live and reports its model roster."""
    from . import percept
    side = telemetry.sidecars()
    down = set(_alarm.down_now())
    down |= {n for n, s in side.items() if s.get("enabled") and s.get("up") is False}
    body = {"ok": not down, "service": "iris", "role": "door", "port": _door_port()}
    if down:
        body["down"] = sorted(down)
    return body | {
        "config_source": config.source(),
        "sidecars": side,
        "percept": percept.snapshot(),
        "last2h": telemetry.last2h.snapshot(),
    }


# ── the alarm: a sibling that dies is SHOUTED about, never quietly restarted ────────
# 2026-09-05: irisd died overnight with a clean log and the door kept answering
# ok:true for eight hours. Failures must be loud, not healed in the dark. No launchd, no
# keeper, no automatic respawn — the door's job is to make the failure impossible to
# miss: /health goes ok:false with `alarm` and `down`, a banner lands in the door's
# log every minute for as long as it lasts, and macOS gets a notification on the way
# down and on the way back. Putting it back is a human's decision (`irisd start`).
_ALARM_TICK_S = 15.0
_ALARM_STRIKES = 2          # two consecutive misses (30 s) before it is a failure, not a blip
_ALARM_REPEAT_S = 60.0


class _Alarm:
    """State for one door: which managed siblings are down and since when. The
    decision half is pure (observe/text) so it can be tested with a fake clock."""

    def __init__(self, *, strikes: int = _ALARM_STRIKES, repeat_s: float = _ALARM_REPEAT_S):
        self.strikes, self.repeat_s = strikes, repeat_s
        self.misses: dict[str, int] = {}
        self.since: dict[str, float] = {}
        self.last_shout: dict[str, float] = {}
        self._lock = threading.Lock()

    def observe(self, name: str, up: bool, now: float) -> str | None:
        """One reading. Returns 'down' the moment a sibling crosses the strike line,
        'repeat' when a standing alarm is due another shout, 'back' when it
        recovers, else None."""
        with self._lock:
            if up:
                self.misses[name] = 0
                if name in self.since:
                    del self.since[name]
                    self.last_shout.pop(name, None)
                    return "back"
                return None
            self.misses[name] = self.misses.get(name, 0) + 1
            if self.misses[name] < self.strikes:
                return None
            if name not in self.since:
                self.since[name] = now
                self.last_shout[name] = now
                return "down"
            if now - self.last_shout.get(name, 0) >= self.repeat_s:
                self.last_shout[name] = now
                return "repeat"
            return None

    def down_now(self) -> list[str]:
        with self._lock:
            return list(self.since)

    def text(self) -> str:
        with self._lock:
            parts = [f"{n} DOWN since {time.strftime('%H:%M:%SZ', time.gmtime(t))} "
                     f"({time.time() - t:.0f}s)" for n, t in self.since.items()]
        return "; ".join(parts) or ""


_alarm = _Alarm()


def _shout(kind: str, name: str, port: int) -> None:
    stamp = time.strftime("%H:%M:%SZ", time.gmtime())
    if kind == "back":
        msg = f"{name} is back on :{port}"
        print(f"  iris.alarm: {stamp} {msg}", file=sys.stderr)
    else:
        msg = f"{name} is NOT listening on :{port} — {_alarm.text()}. Nothing restarts it: `{name} start`"
        print("\n" + "!" * 78 + f"\n  iris.alarm: {stamp} {msg}\n" + "!" * 78 + "\n", file=sys.stderr)
    if kind in ("down", "back"):
        try:
            import subprocess
            subprocess.Popen(["osascript", "-e",
                              f'display notification "{msg}" with title "Iris" sound name "Basso"'],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:                                # noqa: BLE001 — a notification is a courtesy
            pass


def _alarm_loop() -> None:
    while True:
        time.sleep(_ALARM_TICK_S)
        now = time.time()
        try:
            port = _mlx_port()                    # watched whether or not this door manages it
            kind = _alarm.observe("irisd", _mlx._listener_pid(port) is not None, now)
            if kind:
                _shout(kind, "irisd", port)
            managed = _mlx._managed_arke()
            if managed:
                kind = _alarm.observe("arke", _mlx._listener_pid(managed[1]) is not None, now)
                if kind:
                    _shout(kind, "arke", managed[1])
        except Exception as ex:                          # noqa: BLE001 — the alarm never dies
            print(f"  iris.alarm: check failed ({type(ex).__name__}: {str(ex)[:120]})",
                  file=sys.stderr)


# ── the forward: everything not claimed above goes to irisd verbatim ────────────
_HOP_BY_HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}
_RELAY_HEADERS = {"content-type", "retry-after"}
_aclient: httpx.AsyncClient | None = None


def _client() -> httpx.AsyncClient:
    """One pooled client per process. Read timeout is LONG by design: a gaze is
    55s under load today, and /run can legitimately run minutes — a short timeout
    here would 504 healthy work. Connect is short: irisd's blocked loop does not
    stop the kernel accepting, so connect failing means it is genuinely gone."""
    global _aclient
    if _aclient is None:
        read = float(config.get("mlx", "proxy_read_timeout_secs", default=900) or 900)
        _aclient = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=2.0, read=read, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=16),
        )
    return _aclient


def _unavailable(status: int, detail: str, reason: str = "backend_down") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"unavailable": "model_server", "reason": reason, "scope": "fleet", "detail": detail},
        headers={"Retry-After": "10"},
    )


def _node_form(props: dict, required: list[str]) -> dict:
    """OpenAPI for a route that relays a multipart body verbatim.

    The route takes the raw request, so FastAPI can infer nothing: these schemas are
    written by hand to match the perception node's own signature
    (deploy/salad-percept/app.py). Defaults shown are the NODE's — this door sends
    only what the caller sent, and a field left out is defaulted there, not here."""
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {
        "schema": {"type": "object", "properties": props, "required": required}}}}}


_IMAGE_FIELD = {"type": "string", "format": "binary", "description": "the image, as an upload"}


# ── /percept/*: one backend, chosen by percept.mode ─────────────────────────────
# /percept/segment, /percept/embed, /percept/pose and /percept/depth go to exactly one
# place, set in config and never switched at runtime:
#   nodes → a tailnet percept node (no node ready → 503 backend_down);
#   local → irisd's own models on this machine (no local depth model → 503).
# Never a quiet fallback from one to the other: the two are different builds of each
# model (precision, runtime, embed instruction), so their vectors are not
# interchangeable. Every answer is stamped with model/precision/provider so a caller
# can keep them apart.
#
# One route per model, and each is a pure relay of that model's own API (per goodlux):
# the caller's bytes go to the backend as they arrived, the backend's bytes come back as
# they were sent, status and content-type included. This door declares no fields, fills
# in no defaults and reads no files. The node's API is the contract; see
# deploy/salad-percept/app.py for it. irisd's routes take the same fields.
_LOCAL_PERCEPT = {"segment": "segment", "embed": "embed", "pose": "see_pose"}


async def _percept_gaze(gaze: str, request: Request) -> Response:
    from . import percept
    m = percept.mode()
    if m == "off":
        return _unavailable(503, "percept is disabled in iris.yml (percept.enabled)")
    if m == "local":
        if gaze not in _LOCAL_PERCEPT:
            return _unavailable(503, f"no local {gaze} model; percept.mode is local "
                                     f"(set it to nodes to use remote percept nodes)")
        return await _forward(_LOCAL_PERCEPT[gaze], request)
    body = await request.body()
    ctype = request.headers.get("content-type", "application/octet-stream")
    out = await asyncio.to_thread(percept.forward, gaze, body, ctype)
    if out is None:
        snap = percept.snapshot()
        # Never `busy` (per goodlux): a busy node queues the gaze, so the only 503 here
        # is no node ready, or every ready node failing the call.
        return _unavailable(503, f"no percept node could take {gaze} "
                                 f"(ready: {snap.get('ready') or []})", reason="backend_down")
    status, content, out_ctype = out
    return Response(content=content, status_code=status, media_type=out_ctype)


@app.post("/percept/segment", tags=["percept"], summary="Grounded regions from the percept backend (percept.mode: local or nodes)",
          openapi_extra=_node_form({
              "prompts": {"type": "string", "description": "comma-separated nouns to ground, e.g. woman,dog"},
              "image": _IMAGE_FIELD,
              "confidence": {"type": "number", "description": "node default 0.4"},
              "polygon_verts": {"type": "integer", "description": "node default 16"}},
              ["prompts"]))
async def percept_segment(request: Request):
    """Relayed verbatim to the perception node's own POST /segment (mode nodes), or
    to irisd's POST /segment (mode local) (multipart: image,
    prompts, and whatever else that route takes). Its answer is returned unchanged."""
    return await _percept_gaze("segment", request)


@app.post("/percept/embed", tags=["percept"], summary="Recall vector from the percept backend (percept.mode: local or nodes)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "text": {"type": "string", "description": "embedded jointly with the image, or alone"}},
              []))
async def percept_embed(request: Request):
    """Relayed verbatim to the perception node's own POST /embed (mode nodes), or
    to irisd's POST /embed (mode local). Its answer is
    returned unchanged."""
    return await _percept_gaze("embed", request)


@app.post("/percept/pose", tags=["percept"], summary="Whole-body pose from the percept backend (percept.mode: local or nodes)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "with_keypoints": {"type": "boolean", "description": "node default true"}},
              []))
async def percept_pose(request: Request):
    """Relayed verbatim to the perception node's own POST /pose (mode nodes), or
    to irisd's POST /see_pose (mode local). Its answer is
    returned unchanged."""
    return await _percept_gaze("pose", request)


@app.post("/percept/depth", tags=["percept"], summary="Monocular depth from a remote percept node (percept.mode nodes only)",
          openapi_extra=_node_form({"image": _IMAGE_FIELD}, []))
async def percept_depth(request: Request):
    """Relayed verbatim to the perception node's own POST /depth (mode nodes only). Its answer is
    returned unchanged."""
    return await _percept_gaze("depth", request)


_JEV_IMG = {"image": "data:image/png;base64,iVBORw0KGgo..."}
_VLM_JEV_DOC = {
    "requestBody": {"required": True, "content": {"application/json": {
        "schema": {"type": "object", "required": ["kind", "state", "question"], "properties": {
            "kind": {"type": "string", "enum": ["noul", "score", "choice"],
                     "description": "noul = yes/no (options false, true); score = 0-5; "
                                    "choice = one of the 2-16 `options` you pass"},
            "state": {"description": "What the question is about: a string, or a list of strings "
                                     "and {\"image\": \"data:image/...;base64,...\"} objects. Images "
                                     "only as data: URLs; file paths and web addresses get a 400.",
                      "oneOf": [{"type": "string"}, {"type": "array", "items": {"oneOf": [
                          {"type": "string"},
                          {"type": "object", "required": ["image"],
                           "properties": {"image": {"type": "string"}}}]}}]},
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 16,
                        "description": "choice only"},
            "debug": {"type": "boolean", "default": False,
                      "description": "adds raw logprobs, bias, temperature and timings"}}},
        "examples": {
            "yes/no": {"value": {"kind": "noul", "state": [_JEV_IMG],
                                 "question": "Is there a person in this image?"}},
            "score 0-5": {"value": {"kind": "score", "state": [_JEV_IMG],
                                    "question": "How well lit is this scene?"}},
            "choice": {"value": {"kind": "choice", "state": [_JEV_IMG],
                                 "question": "What is the main colour of the walls?",
                                 "options": ["white", "green", "blue", "red"]}}}}}},
    "responses": {"200": {"description": "Probabilities over the options, from one forward pass",
                          "content": {"application/json": {"example": {
                              "kind": "noul", "options": ["false", "true"],
                              "probabilities": [0.037, 0.963], "choice_index": 1, "choice": "true",
                              "elapsed_seconds": 11.2, "n_prompt_tokens": 1068, "n_cached": 0,
                              "model": "dakebakery/Bonsai-JEV", "protocol": "jev27-bare-v1"}}}},
                  "400": {"description": "bad kind, wrong number of options, or an image that is not a data: URL"},
                  "500": {"description": "llama-server failed on a valid request"},
                  "503": {"description": "vlm-jev disabled in iris.yml or its servers unreachable"}}}


@app.post("/percept/vlm-jev", tags=["percept"], summary="Calibrated yes/no, 0-5 or choice answers about images (Bonsai-JEV on the Mac)",
          openapi_extra=_VLM_JEV_DOC)
async def percept_vlm_jev(request: Request):
    """Relayed verbatim to Bonsai-JEV's POST /v1/decide (iris/vlm_jev.py) at vlm.jev.url.
    JSON body {kind, state, question, options?}; images only as data: URLs. Its answer
    is forwarded unchanged; disabled or unreachable → 503 backend_down."""
    from . import vlm_jev
    s = vlm_jev.settings()
    if not s["enabled"]:
        return _unavailable(503, "vlm-jev is disabled in iris.yml (vlm.jev.enabled)")
    url = f"http://{s['host']}:{s['port']}/v1/decide"
    try:
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(url, content=await request.body(),
                             headers={"content-type": request.headers.get("content-type",
                                                                          "application/json")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"vlm-jev {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


_VIDEO_EMBED_DOC = {
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["video"], "properties": {
            "video": {"type": "string", "format": "binary",
                      "description": "the video, as an upload (anything ffmpeg reads: mp4, mov, webm ...)"},
            "text": {"type": "string", "description": "optional text embedded jointly with the video"},
            "fps": {"type": "number", "description": "frames per second of video to look at; server default 1"},
            "max_frames": {"type": "integer",
                           "description": "most frames, spread evenly over the clip; server default 64"}}}}}},
    "responses": {"200": {"description": "One vector for the whole video, in the same space as /percept/embed",
                          "content": {"application/json": {"example": {
                              "vector": [0.0123, -0.0456, "... 2048 numbers"], "dim": 2048, "frames": 12,
                              "frame_times": [0.0, 1.0, 2.0, "..."], "duration_seconds": 12.042,
                              "input_tokens": 3725, "truncated": False, "elapsed_seconds": 6.1,
                              "model": "mlx-community/Qwen3-VL-Embedding-2B-8bit",
                              "precision": "8bit-mlx", "provider": "mac"}}}},
                  "422": {"description": "the upload is not a video ffmpeg can decode; do not retry"},
                  "500": {"description": "the model failed on a readable video; retry later"},
                  "503": {"description": "video-embed disabled in iris.yml, still loading, or unreachable"}}}


@app.post("/percept/video-embed", tags=["percept"],
          summary="Recall vector for a whole video (Qwen3-VL-Embedding-2B on the Mac) — video only",
          openapi_extra=_VIDEO_EMBED_DOC)
async def percept_video_embed(request: Request):
    """Relayed verbatim to iris/video_embed.py's POST /embed at video_embed.url: multipart
    `video` (+ optional `text`, `fps`, `max_frames`). For VIDEOS only; images and text go
    to /percept/embed. The vector shares /percept/embed's index (same model, cosine
    0.999 to the bf16 model). Its answer is forwarded unchanged; disabled or unreachable
    → 503 backend_down."""
    from . import video_embed
    s = video_embed.settings()
    if not s["enabled"]:
        return _unavailable(503, "video-embed is disabled in iris.yml (video_embed.enabled)")
    url = f"http://{s['host']}:{s['port']}/embed"
    try:
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(url, content=request.stream(),
                             headers={"content-type": request.headers.get("content-type", "")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"video-embed {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


async def _apple_vision(route: str, request: Request):
    """Relay a multipart body verbatim to iris/apple_vision.py at apple_vision.url and
    return its answer unchanged; disabled or unreachable → 503 backend_down. Every
    answer carries `model`, `revision` (Apple's request revision), `os_version`,
    `provider`, `image_width`, `image_height` and `elapsed_seconds`."""
    from . import apple_vision
    s = apple_vision.settings()
    if not s["enabled"]:
        return _unavailable(503, "apple-vision is disabled in iris.yml (apple_vision.enabled)")
    url = f"http://{s['host']}:{s['port']}/{route}"
    try:
        async with httpx.AsyncClient(timeout=120) as c:
            r = await c.post(url, content=request.stream(),
                             headers={"content-type": request.headers.get("content-type", "")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"apple-vision {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


@app.post("/percept/aesthetics", tags=["percept"],
          summary="Aesthetics score and utility flag (Apple Vision, on the Mac)",
          openapi_extra=_node_form({"image": _IMAGE_FIELD}, ["image"]))
async def percept_aesthetics(request: Request):
    """Apple's CalculateImageAestheticsScoresRequest. `overall_score` runs from -1 to 1.
    `is_utility` is true for screenshots, documents, receipts and diagrams; on many of
    those the score is exactly 0, so read the flag, not the score. Relayed verbatim to
    iris/apple_vision.py; 422 = not an image, do not retry."""
    return await _apple_vision("aesthetics", request)


@app.post("/percept/ocr", tags=["percept"],
          summary="Text in the image, line by line with confidence (Apple Vision, on the Mac)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "languages": {"type": "string", "description": "comma-separated, e.g. en-US,zh-Hans; absent = Apple's default"},
              "detect_language": {"type": "boolean", "description": "absent = Apple's default"},
              "language_correction": {"type": "boolean", "description": "absent = Apple's default"},
              "level": {"type": "string", "description": "accurate or fast; server default accurate"}},
              ["image"]))
async def percept_ocr(request: Request):
    """Apple's RecognizeTextRequest. `lines` holds one entry per line found: `text`,
    `confidence` (0 to 1) and `box` (x, y, width, height as fractions of the image,
    measured from the top-left corner). Keep the confidence: text that a render only
    imitates comes back as nonsense lines, and confidence is the only filter. Relayed
    verbatim to iris/apple_vision.py; 422 = not an image, do not retry."""
    return await _apple_vision("ocr", request)


@app.post("/percept/labels", tags=["percept"],
          summary="Labels from Apple's fixed list of 1,303 (Apple Vision, on the Mac)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "confidence": {"type": "number", "description": "lowest confidence returned; server default 0.3"}},
              ["image"]))
async def percept_labels(request: Request):
    """Apple's ClassifyImageRequest. `labels` holds every label at or above `confidence`,
    highest first, each with its own confidence; the answer echoes the threshold used.
    Relayed verbatim to iris/apple_vision.py; 422 = not an image, do not retry."""
    return await _apple_vision("labels", request)


@app.post("/percept/featureprint", tags=["percept"],
          summary="Image similarity vector, 768 numbers (Apple Vision, on the Mac)",
          openapi_extra=_node_form({"image": _IMAGE_FIELD}, ["image"]))
async def percept_featureprint(request: Request):
    """Apple's GenerateImageFeaturePrintRequest. `vector` is 768 floats exactly as Apple
    returns them, with `dim`. It compares images with images only, and it is NOT in
    /percept/embed's space: keep it in an index of its own, keyed on `model`, `revision`
    and `os_version`. Relayed verbatim to iris/apple_vision.py; 422 = not an image."""
    return await _apple_vision("featureprint", request)


_GLINER_DOC = {
    "requestBody": {"required": True, "content": {"application/json": {"schema": {
        "type": "object", "required": ["texts", "tasks"], "properties": {
            "texts": {"type": "array", "items": {"type": "string"}},
            "tasks": {"type": "object", "description": "exactly what gliner2's classify_text takes: "
                      "{head: [labels]} or {head: {labels: {label: description}, multi_label, cls_threshold}}"},
            "threshold": {"type": "number"}, "include_confidence": {"type": "boolean"},
            "include_spans": {"type": "boolean"}, "batch_size": {"type": "integer"},
            "max_len": {"type": "integer"}}},
        "example": {"texts": ["no, that's wrong, switch back"],
                    "tasks": {"tone": ["correcting", "celebrating", "frustrated", "neutral"]},
                    "include_confidence": True}}}},
    "responses": {"200": {"description": "one result per text, in order, as batch_classify_text returns it",
                          "content": {"application/json": {"example": {
                              "results": [{"tone": {"label": "correcting", "confidence": 0.64}}],
                              "model": "fastino/GLiNER2.5-Decide", "queued_seconds": 0.0,
                              "elapsed_seconds": 0.08}}}},
                  "400": {"description": "the body or tasks are invalid; do not retry"},
                  "500": {"description": "the model failed on a valid body; retry later"},
                  "503": {"description": "gliner disabled in iris.yml, still loading, or unreachable"}}}


@app.post("/gliner2-decide", tags=["text"],
          summary="Classify texts with labels given at call time (GLiNER2.5-Decide, on the Mac's processor)",
          openapi_extra=_GLINER_DOC)
async def gliner2_decide(request: Request):
    """Relayed verbatim to iris/gliner.py's POST /classify at gliner.url. The body is
    gliner2's own batch_classify_text arguments (`texts`, `tasks`, optional `threshold`,
    `include_confidence`, `include_spans`, `batch_size`, `max_len`); its answer is
    forwarded unchanged. Disabled or unreachable → 503 backend_down."""
    from . import gliner
    s = gliner.settings()
    if not s["enabled"]:
        return _unavailable(503, "gliner is disabled in iris.yml (gliner.enabled)")
    url = f"http://{s['host']}:{s['port']}/classify"
    try:
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(url, content=await request.body(),
                             headers={"content-type": request.headers.get("content-type", "application/json")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"gliner {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


_GLINER_EXTRACT_DOC = {
    "requestBody": {"required": True, "content": {"application/json": {"schema": {
        "type": "object", "required": ["texts", "schemas"], "properties": {
            "texts": {"type": "array", "items": {"type": "string"}},
            "schemas": {"description": "exactly what gliner2's batch_extract_long takes, in the "
                        "plain form create_schema().build() returns: one object for every text, or "
                        "a list with one per text. Keys: entities (list of labels, or {label: "
                        "description}), relations (list of {name: {\"head\": \"\", \"tail\": \"\"}}), "
                        "entity_descriptions, relation_descriptions",
                        "oneOf": [{"type": "object"}, {"type": "array", "items": {"type": "object"}}]},
            "threshold": {"type": "number"}, "include_confidence": {"type": "boolean"},
            "include_spans": {"type": "boolean"}, "batch_size": {"type": "integer"},
            "chunk_size": {"type": "integer", "description": "words per chunk (library default 384)"},
            "chunk_overlap": {"type": "integer", "description": "words shared by neighbouring chunks "
                              "(library default 64)"}}},
        "example": {"texts": ["Ada moved the server to the attic in Portland."],
                    "schemas": {"entities": ["person", "city"],
                                "relations": [{"moved_to": {"head": "", "tail": ""}}]},
                    "include_spans": True, "include_confidence": True}}}},
    "responses": {"200": {"description": "one result per text, in order, as batch_extract_long returns it; "
                          "spans are character offsets into the whole text",
                          "content": {"application/json": {"example": {
                              "results": [{"entities": {"person": [{"text": "Ada", "confidence": 0.99,
                                                                    "start": 0, "end": 3}],
                                                         "city": [{"text": "Portland", "confidence": 0.99,
                                                                   "start": 37, "end": 45}]},
                                           "relation_extraction": {"moved_to": [{
                                               "head": {"text": "Ada", "confidence": 0.99, "start": 0, "end": 3},
                                               "tail": {"text": "Portland", "confidence": 0.99,
                                                        "start": 37, "end": 45},
                                               "confidence": 0.97}]}}],
                              "model": "fastino/gliner2.5-base-v1", "queued_seconds": 0.0,
                              "elapsed_seconds": 0.2}}}},
                  "400": {"description": "the body or schemas are invalid; do not retry"},
                  "500": {"description": "the model failed on a valid body; retry later"},
                  "503": {"description": "gliner disabled, extraction off, still loading, or unreachable"}}}


@app.post("/gliner2-extract", tags=["text"],
          summary="Extract entity spans and relations from texts, labels given at call time "
                  "(GLiNER2.5 base, on the Mac's processor)",
          openapi_extra=_GLINER_EXTRACT_DOC)
async def gliner2_extract(request: Request):
    """Relayed verbatim to iris/gliner.py's POST /extract at gliner.url, which runs
    batch_extract_long on gliner.extract_model. Long texts are read in overlapping chunks,
    so nothing past the first chunk is dropped. Disabled or unreachable → 503 backend_down."""
    from . import gliner
    s = gliner.settings()
    if not s["enabled"]:
        return _unavailable(503, "gliner is disabled in iris.yml (gliner.enabled)")
    url = f"http://{s['host']}:{s['port']}/extract"
    try:
        async with httpx.AsyncClient(timeout=600) as c:
            r = await c.post(url, content=await request.body(),
                             headers={"content-type": request.headers.get("content-type", "application/json")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"gliner {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


@app.post("/percept/face", tags=["percept"], summary="Faces and their fingerprints from the face server (face.url); affect=true adds facial expression",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "affect": {"type": "boolean", "description": "also read each face's expression "
                         "(HSEmotion enet_b0_8_va_mtl): valence, arousal, 8 expression "
                         "probabilities, 1280 raw features; default false"}}, ["image"]))
async def percept_face(request: Request):
    """Relayed verbatim to the face server's own POST /face (deploy/face/app.py), at the
    one address in iris.yml `face.url` — no tailnet discovery, a single fixed machine.
    Its answer is forwarded unchanged; unreachable → 503 backend_down."""
    s = config.get("face", default=None)
    if not isinstance(s, dict) or not s.get("enabled") or not s.get("url"):
        return _unavailable(503, "face is disabled in iris.yml (face.enabled, face.url)")
    url = str(s["url"]).rstrip("/") + "/face"
    try:
        async with httpx.AsyncClient(timeout=float(s.get("timeout_s", 60))) as c:
            r = await c.post(url, content=await request.body(),
                             headers={"content-type": request.headers.get("content-type",
                                                                          "application/octet-stream")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"face server {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


@app.post("/percept/dino", tags=["percept"],
          summary="DINOv3 ViT-H+/16 image vector, 2560 floats, standard dinov3-vith16plus-s512-clsmean (the dino server at dino.url)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "patches": {"type": "boolean", "description": "also return one raw 1280-float vector "
                          "per 16x16 patch, row by row, with `grid` = [rows, cols]; default false"}}, ["image"]))
async def percept_dino(request: Request):
    """Relayed verbatim to the dino server's own POST /embed (deploy/dino/app.py), at the
    one address in iris.yml `dino.url`. The standard (goodlux, 2026-11-25): short side 512,
    aspect kept, long side at most 1024, sides rounded to multiples of 16, never cropped;
    vector = concat(L2(CLS), L2(mean of patch tokens)) / sqrt(2). NOT in /percept/embed's
    space, so keep it in an index of its own, keyed on `model`. Its answer is forwarded
    unchanged; unreachable → 503 backend_down."""
    s = config.get("dino", default=None)
    if not isinstance(s, dict) or not s.get("enabled") or not s.get("url"):
        return _unavailable(503, "dino is disabled in iris.yml (dino.enabled, dino.url)")
    url = str(s["url"]).rstrip("/") + "/embed"
    try:
        async with httpx.AsyncClient(timeout=float(s.get("timeout_s", 60))) as c:
            r = await c.post(url, content=await request.body(),
                             headers={"content-type": request.headers.get("content-type",
                                                                          "application/octet-stream")})
    except httpx.HTTPError as e:
        return _unavailable(503, f"dino server {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


@app.get("/percept/health", tags=["percept"], summary="Perception backends: Salad percept nodes (segment/embed/pose/depth) and the vlm backends (Salad tag:vlm nodes or Phala)")
def percept_health():
    """What the door knows about the perception nodes: roster, who is ready, queue
    depth per model on each ready node (one 2 s probe each)."""
    from . import percept, phala, vlm
    if vlm.spec():
        vlm.refresh()                 # the roster must reflect the tailnet without waiting for traffic
        vlm_info = vlm.snapshot()
    else:
        vlm_info = phala.health()
    m = percept.mode()
    if m != "nodes":
        return {"enabled": m != "off", "mode": m, "vlm": vlm_info}
    percept.refresh()
    snap = percept.snapshot()
    queues = {}
    for name, node in (snap.get("nodes") or {}).items():
        if node.get("ready"):
            try:
                r = httpx.get(node["url"] + "/healthz", timeout=2.0)
                queues[name] = (r.json().get("queue") if r.status_code == 200 else None)
            except Exception:                            # noqa: BLE001
                queues[name] = None
    return snap | {"queues": queues, "vlm": vlm_info}


# ── /percept/vlm: chat completions for Bonsai 2 27B (the Mac's own server, then Salad) ──
# The caller writes the exact request the model sees; Iris sends it to the Mac's own
# llama-server while it has a free slot, else to a ready Salad node (tag:vlm). The
# caller's body and the response body are byte-for-byte passthroughs; nothing is added.
_VLM_EXAMPLE = {
    "model": "prism-ml/ternary-bonsai-2-27b",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<base64 of the image bytes>"}},
        {"type": "text", "text": "Describe this image in two sentences."}]}],
    "provider": {"aci_verified": True},
    "chat_template_kwargs": {"enable_thinking": False},
    "max_tokens": 400,
}


@app.post("/percept/vlm", tags=["percept"],
          summary="Forward a chat-completions request to Bonsai 2 27B (Mac first, then Salad) unchanged",
          openapi_extra={"requestBody": {"required": True, "content": {"application/json": {
              "schema": {"type": "object"}, "example": _VLM_EXAMPLE}}}})
async def percept_vlm(request: Request):
    """POST the OpenAI-style chat-completions body the provider should receive (see the example).
    Tries the Mac's own Bonsai server, then ready Salad Bonsai nodes (tag:vlm). Request and
    response are standard OpenAI chat-completions, byte for byte, with NOTHING added in
    either direction: a caller cannot tell a relay was in the path, because Pan has to work
    the same with or without one (goodlux, 2026-09-18). Which backend answered is on
    /percept/health, not on the answer. 503 backend_down only when no backend can be
    reached."""
    from . import phala, vlm
    body = await request.body()
    try:
        status, content, ctype, hdrs = await asyncio.to_thread(vlm.forward, body)
    except (vlm.VLMUnavailableError, phala.PhalaError) as e:
        unavail = "phala" if isinstance(e, phala.PhalaError) else "vlm"
        reason = getattr(e, "reason", "backend_down")
        return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                            content={"unavailable": unavail, "reason": reason, "scope": "fleet",
                                     "detail": str(e)[:300]})
    resp = Response(content=content, status_code=status, media_type=ctype)
    for k, v in hdrs.items():
        resp.headers[k] = v
    return resp


# ── /gen: generation servers that queue their own work (video), through Arke ────
# goodlux, 2026-11-20: one address on Iris for clip rendering, shaped like the image
# route. Arke keeps the table of servers and picks one (arke/gen.py holds the whole
# contract); this is a relay and nothing else. The request reaches Arke as it
# arrived and the answer comes back as Arke gave it, including X-Arke-Server, which
# names the server a `pick` request landed on.
_GEN_RELAY_HEADERS = _RELAY_HEADERS | {"content-disposition", "cache-control", "last-modified",
                                       "etag", "x-arke-server"}


def _gen_base() -> str | None:
    url = str(config.get("gen", "url", default="") or "").strip().rstrip("/")
    return url or None


def _gen_summary() -> dict | None:
    """For /health: which kinds have a server answering. None when gen.url is unset.
    Arke answers this from memory, so half a second is a generous ceiling."""
    base = _gen_base()
    if base is None:
        return None
    try:
        r = httpx.get(base, timeout=httpx.Timeout(connect=0.5, read=0.5, write=0.5, pool=0.5))
        kinds = r.json()["kinds"]
    except Exception as e:                            # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"[:160]}
    return {k: {"available": v["available"],
                "servers_up": sorted(n for n, s in v["servers"].items() if s["up"])}
            for k, v in kinds.items()}


async def _gen(request: Request, path: str = ""):
    base = _gen_base()
    if base is None:
        return JSONResponse(status_code=404, content={
            "error": "generation routes are off: gen.url is not set in iris.yml", "origin": "iris"})
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}
    url = f"{base}/{path}" if path else base
    if request.url.query:
        url = f"{url}?{request.url.query}"
    try:
        r = await _client().request(request.method, url, content=body, headers=headers)
    except httpx.HTTPError as e:
        return JSONResponse(status_code=503, headers={"Retry-After": "10"}, content={
            "error": f"arke did not answer at {base}: {type(e).__name__}: {e}",
            "origin": "iris", "reason": "backend_down", "scope": "fleet"})
    out = {k: v for k, v in r.headers.items() if k.lower() in _GEN_RELAY_HEADERS}
    return Response(content=r.content, status_code=r.status_code, headers=out)


app.add_api_route("/gen", _gen, methods=["GET"], tags=["gen"],
                  summary="Every generation kind and which of its servers answer")
for _m in ("GET", "POST", "PUT", "DELETE"):
    app.add_api_route("/gen/{path:path}", _gen, methods=[_m], tags=["gen"],
                      operation_id=f"gen_{_m.lower()}",
                      summary="Relay to Arke's /gen: /gen/{kind}, /gen/{kind}/pick/{upstream path}, "
                              "/gen/{kind}/on/{server}/{upstream path}")


async def _forward(path: str, request: Request):
    """Verbatim relay to irisd. Registered LAST so every explicit route above wins;
    /docs and /openapi.json are registered by FastAPI at construction and win too.
    The multipart boundary rides in content-type, so headers pass through untouched
    save the hop-by-hop set httpx must own."""
    body = await request.body()
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP}
    url = f"{_mlx_base()}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"
    try:
        r = await _client().request(request.method, url, content=body, headers=headers)
    except (httpx.ConnectError, httpx.ConnectTimeout) as e:
        return _unavailable(503, f"irisd not answering at {_mlx_base()}: {e}")
    except httpx.ReadTimeout as e:
        return _unavailable(504, f"irisd did not finish {request.method} /{path}: {e}",
                            reason="busy")
    except httpx.HTTPError as e:
        return _unavailable(503, f"irisd relay failed: {type(e).__name__}: {e}")
    out = {k: v for k, v in r.headers.items() if k.lower() in _RELAY_HEADERS}
    return Response(content=r.content, status_code=r.status_code, headers=out)


# ── boot: the door raises what it depends on ────────────────────────────────────
def _irisd_cmd() -> list[str] | None:
    """How to start irisd, or None when it is somebody else's lifecycle
    (mlx.managed: false). Default is the `irisd` console script beside our own
    interpreter — same venv, no path to hand-maintain in a config file."""
    if not config.get("mlx", "managed", default=True):
        return None
    explicit = str(config.get("mlx", "ensure_cmd", default="") or "").strip()
    if explicit:
        return explicit.split()
    sibling = Path(sys.executable).parent / "irisd"
    if sibling.exists():
        return [str(sibling), "start"]
    return [sys.executable, "-m", "iris.server", "start"]


def _ensure_irisd() -> None:
    """Spawn irisd detached if nothing listens on its port. Degraded-not-broken: the
    door serves renders regardless; gazes 503 into the bounce-no-burn requeue until
    the models are hot (~a minute). irisd tees its own log (mlx.log_file), so the
    spawn's stdio goes nowhere — a failure BEFORE its tee installs is therefore
    silent here; `iris status` shows irisd DOWN and `irisd start` by hand says why."""
    import subprocess
    cmd = _irisd_cmd()
    if cmd is None:
        print("  iris.boot: mlx.managed is false — irisd left to its own lifecycle",
              file=sys.stderr)
        return
    port = _mlx_port()
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: irisd already listening on :{port} (pid {pid})", file=sys.stderr)
        return
    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  iris.boot: irisd not listening on :{port} — spawned `{' '.join(cmd)}` "
          f"(log: {_mlx._log_path()})", file=sys.stderr)


def _vlm_local_port() -> int | None:
    """The port of the Mac's own caption server, or None when vlm.local is disabled."""
    from . import vlm, vlm_local
    if vlm.local_spec() is None:
        return None
    return vlm_local.settings()["port"]


def _ensure_vlm_local() -> None:
    """Spawn the local llama-server (iris.vlm_local) detached if vlm.local is enabled
    and nothing listens on its port. Since 2026-09-22 it is part of the rig: `iris
    start` raises it and `iris stop` takes it down, so a restart does not leave
    captions dead. Its output is appended to ~/.local/state/iris/vlm_local.log."""
    import os
    import subprocess
    port = _vlm_local_port()
    if port is None:
        print("  iris.boot: vlm.local disabled — no llama-server to raise", file=sys.stderr)
        return
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: llama-server already listening on :{port} (pid {pid})",
              file=sys.stderr)
        return
    from . import vlm_local
    err = vlm_local.config_error()
    if err:
        print(f"  iris.boot: llama-server NOT started: {err}", file=sys.stderr)
        return
    log = os.path.expanduser("~/.local/state/iris/vlm_local.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", "iris.vlm_local"]
    with open(log, "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"  iris.boot: llama-server not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def _vlm_jev_ports() -> tuple[int, int] | None:
    """(wrapper port, llama-server port) of Bonsai-JEV (iris.vlm_jev), or None when
    vlm.jev is disabled."""
    from . import vlm_jev
    s = vlm_jev.settings()
    return (s["port"], s["llama_port"]) if s["enabled"] else None


def _ensure_vlm_jev() -> None:
    """Spawn Bonsai-JEV's llama-server and its /v1/decide wrapper detached if vlm.jev is
    enabled and nothing listens on their ports (since 2026-11-07). Both append to
    ~/.local/state/iris/vlm_jev.log."""
    import os
    import subprocess
    ports = _vlm_jev_ports()
    if ports is None:
        print("  iris.boot: vlm.jev disabled — no Bonsai-JEV to raise", file=sys.stderr)
        return
    from . import vlm_jev
    err = vlm_jev.config_error()
    if err:
        print(f"  iris.boot: Bonsai-JEV NOT started: {err}", file=sys.stderr)
        return
    log = os.path.expanduser("~/.local/state/iris/vlm_jev.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    for port, args, label in ((ports[1], ["llama"], "Bonsai-JEV llama-server"),
                              (ports[0], [], "Bonsai-JEV wrapper")):
        pid = _mlx._listener_pid(port)
        if pid is not None:
            print(f"  iris.boot: {label} already listening on :{port} (pid {pid})", file=sys.stderr)
            continue
        cmd = [sys.executable, "-m", "iris.vlm_jev"] + args
        with open(log, "ab") as lf:
            subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                             start_new_session=True)
        print(f"  iris.boot: {label} not listening on :{port} — spawned "
              f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def _video_embed_port() -> int | None:
    """Port of the video embed server (iris.video_embed), or None when disabled."""
    from . import video_embed
    s = video_embed.settings()
    return s["port"] if s["enabled"] else None


def _ensure_video_embed() -> None:
    """Spawn the video embed server detached if video_embed is enabled and nothing
    listens on its port (since 2026-11-13). Appends to ~/.local/state/iris/video_embed.log."""
    import os
    import subprocess
    port = _video_embed_port()
    if port is None:
        print("  iris.boot: video_embed disabled — no video embed server to raise", file=sys.stderr)
        return
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: video embed server already listening on :{port} (pid {pid})",
              file=sys.stderr)
        return
    log = os.path.expanduser("~/.local/state/iris/video_embed.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", "iris.video_embed"]
    with open(log, "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"  iris.boot: video embed server not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def _apple_vision_port() -> int | None:
    """Port of the Apple Vision server (iris.apple_vision), or None when disabled."""
    from . import apple_vision
    s = apple_vision.settings()
    return s["port"] if s["enabled"] else None


def _ensure_apple_vision() -> None:
    """Spawn the Apple Vision server detached if apple_vision is enabled and nothing
    listens on its port (since 2026-11-17). Appends to ~/.local/state/iris/apple_vision.log."""
    import os
    import subprocess
    port = _apple_vision_port()
    if port is None:
        print("  iris.boot: apple_vision disabled — no Apple Vision server to raise", file=sys.stderr)
        return
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: Apple Vision server already listening on :{port} (pid {pid})",
              file=sys.stderr)
        return
    log = os.path.expanduser("~/.local/state/iris/apple_vision.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", "iris.apple_vision"]
    with open(log, "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"  iris.boot: Apple Vision server not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def _gliner_port() -> int | None:
    """Port of the GLiNER server (iris.gliner), or None when disabled."""
    from . import gliner
    s = gliner.settings()
    return s["port"] if s["enabled"] else None


def _ensure_gliner() -> None:
    """Spawn the GLiNER server detached if gliner is enabled and nothing listens on its
    port (since 2026-11-24). Appends to ~/.local/state/iris/gliner.log."""
    import os
    import subprocess
    port = _gliner_port()
    if port is None:
        print("  iris.boot: gliner disabled — no GLiNER server to raise", file=sys.stderr)
        return
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: GLiNER server already listening on :{port} (pid {pid})", file=sys.stderr)
        return
    log = os.path.expanduser("~/.local/state/iris/gliner.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    cmd = [sys.executable, "-m", "iris.gliner"]
    with open(log, "ab") as lf:
        subprocess.Popen(cmd, stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                         start_new_session=True)
    print(f"  iris.boot: GLiNER server not listening on :{port} — spawned "
          f"`{' '.join(cmd)}` (log: {log})", file=sys.stderr)


def _warm_rosters() -> None:
    from . import percept, vlm
    for name, mod in (("vlm", vlm), ("percept", percept)):
        try:
            if mod.spec() is not None:
                mod.refresh(force=True)
        except Exception as ex:                       # noqa: BLE001
            print(f"  iris.boot: {name} roster warm skipped ({type(ex).__name__}: {str(ex)[:120]})",
                  file=sys.stderr)


@app.on_event("startup")
def _boot():
    """Arke first (renders need it now), irisd second (gazes can wait for it), then
    the recipe warm so a bare {prompt} render fills from the forge's own defaults.
    Every step best-effort — the door serves the moment it binds. Then the alarm
    thread watches both siblings for the life of the door — and only shouts."""
    threading.Thread(target=_alarm_loop, name="iris-alarm", daemon=True).start()
    telemetry.start()                         # sidecar states for /iris/health, every 10 s
    # Learn the Salad rosters now, not on the first request: a burst arriving right after
    # a restart otherwise finds them empty and all of it lands on the Mac (seen 2026-10-08).
    threading.Thread(target=_warm_rosters, name="iris-rosters", daemon=True).start()
    try:
        _mlx._ensure_arke()
    except Exception as ex:
        print(f"  iris.boot: arke ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_irisd()
    except Exception as ex:
        print(f"  iris.boot: irisd ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_vlm_local()
    except Exception as ex:
        print(f"  iris.boot: llama-server ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_vlm_jev()
    except Exception as ex:
        print(f"  iris.boot: Bonsai-JEV ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_video_embed()
    except Exception as ex:
        print(f"  iris.boot: video embed ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_apple_vision()
    except Exception as ex:
        print(f"  iris.boot: Apple Vision ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        _ensure_gliner()
    except Exception as ex:
        print(f"  iris.boot: GLiNER ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        from . import neoforge_proxy
        neoforge_proxy.refresh_recipes(force=True)
    except Exception as ex:
        print(f"  iris.boot: recipe warm skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)


# ── lifecycle: iris start | stop | restart | status — the whole rig ─────────────
def _door_log_path() -> str:
    import os
    return os.path.expanduser(str(config.get("server", "log_file") or "~/.local/state/iris/iris.log"))


def _stop_port(port: int, label: str, drain_s: int) -> bool:
    """SIGTERM whoever listens on `port`, then WAIT for the OS to free it (uvicorn's
    graceful shutdown lets an in-flight request finish first — for irisd that can be
    a whole gaze, hence the longer drain). Same gate as server._stop and for the
    same reason: starting into a port that is still draining fails to bind."""
    import os
    import signal
    pid = _mlx._listener_pid(port)
    if pid is None:
        print(f"iris: {label} — nothing listening on :{port}")
        return True
    print(f"iris: stopping {label} pid {pid} on :{port}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return True

    # WAIT FOR THE PROCESS, NOT THE PORT. uvicorn drops its listener the instant
    # SIGTERM lands and keeps the process alive until every in-flight request
    # finishes; a port check says "free" while a zombie keeps draining and the door's
    # admission slots stay pinned to it. Give it `drain_s` to finish real work, then
    # SIGKILL — a request that cannot finish inside the drain is a hung one, and the
    # caller's bounce contract already covers a lost render.
    def _alive() -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    for waited in range(drain_s):
        if not _alive():
            print(f"iris: {label} pid {pid} exited after {waited}s")
            break
        time.sleep(1)
    else:
        print(f"iris: {label} pid {pid} still draining after {drain_s}s — SIGKILL "
              f"(whatever it was waiting on was not going to finish)", file=sys.stderr)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for _ in range(10):
            if not _alive():
                break
            time.sleep(0.5)
    for waited in range(10):
        if _mlx._listener_pid(port) is None:
            return True
        time.sleep(1)
    print(f"iris: ERROR — {label} still holds :{port} after SIGKILL", file=sys.stderr)
    return False


def _stop(*, door_only: bool = False) -> bool:
    """Door, then irisd, then Arke — the reverse of how they come up. The door goes
    first so no new render is accepted while the perimeter drains behind it.
    `door_only` (the --door-only flag, 2026-09-03): bounce the router and leave
    the loaded models and the live perimeter standing — a door-code change should
    not cost a minute of MLX reload or a drain of in-flight renders."""
    # The door holds nothing: its in-flight requests are relays, and a relay to a
    # dying node can sit on a long read timeout. 5 s, then SIGKILL; the caller retries
    # the one request that died.
    ok = _stop_port(_door_port(), "iris", 5)
    if door_only:
        print("iris: --door-only — llama-server, irisd and arke left running")
        return ok
    # The Mac's own caption server (llama-server on vlm.local.url, port 1219). It
    # holds the Q6_K weights — about 34 GB — and until 2026-09-22 nothing stopped it:
    # `iris stop` took the door, irisd and Arke down and left it resident. A caption
    # in flight takes 10–15 s; 30 s to drain, then SIGKILL.
    lp = _vlm_local_port()
    if lp is not None:
        ok = _stop_port(lp, "llama-server (vlm.local)", 30) and ok
    else:
        print("iris: vlm.local disabled — no llama-server to stop")
    jp = _vlm_jev_ports()
    if jp is not None:
        ok = _stop_port(jp[0], "Bonsai-JEV wrapper (vlm.jev)", 15) and ok
        ok = _stop_port(jp[1], "Bonsai-JEV llama-server (vlm.jev)", 30) and ok
    vp = _video_embed_port()
    if vp is not None:
        # one embed is ~6 s; a long clip's decode adds a few more
        ok = _stop_port(vp, "video embed server (video_embed)", 30) and ok
    ap = _apple_vision_port()
    if ap is not None:
        ok = _stop_port(ap, "Apple Vision server (apple_vision)", 15) and ok
    gp = _gliner_port()
    if gp is not None:
        # a batch of 32 short texts is ~2 s
        ok = _stop_port(gp, "GLiNER server (gliner)", 15) and ok
    if _irisd_cmd() is not None:
        ok = _stop_port(_mlx_port(), "irisd", 150) and ok
    else:
        print("iris: mlx.managed is false — irisd left running")
    managed = _mlx._managed_arke()
    if managed:
        # A SIGTERM'd Arke keeps answering /health while it drains, so the boot after
        # a `restart` would see "already up" and skip the spawn. Wait for the process.
        ok = _stop_port(managed[1], "arke", 150) and ok
    return ok


def _serve() -> None:
    import os
    import uvicorn
    host = config.get("server", "host") or "127.0.0.1"
    port = _door_port()
    from . import percept
    try:
        percept.mode()                        # a bad percept.mode stops the start, not a request
    except ValueError as e:
        print(f"iris: {e}", file=sys.stderr)
        raise SystemExit(2)
    pid = _mlx._listener_pid(port)
    if pid is not None:
        print(f"iris: already running on :{port} (pid {pid}) — use `iris restart`",
              file=sys.stderr)
        raise SystemExit(1)
    # Tee BEFORE uvicorn configures logging — see server._serve for the 2026-08-14 lesson.
    log_path = _door_log_path()
    max_mb = float(config.get("server", "log_max_mb") or 25)
    keep = int(config.get("server", "log_keep") or 2)
    try:
        lf = _mlx._LogFile(log_path, int(max_mb * 1024 * 1024), keep)
        sys.stdout = _mlx._Tee(sys.stdout, lf)
        sys.stderr = _mlx._Tee(sys.stderr, lf)
        import datetime as _dt
        print(f"=== iris (door) start {_dt.datetime.now(_dt.timezone.utc).isoformat()} "
              f"pid {os.getpid()} → {log_path}")
    except OSError as e:
        print(f"iris: WARNING — cannot open log {log_path} ({e}); console only",
              file=sys.stderr)
    print(f"Iris door serving on http://{host}:{port} → irisd {_mlx_base()}  "
          f"(config: {config.source()})")
    uvicorn.run(app, host=host, port=port, timeout_graceful_shutdown=5)


def _status() -> None:
    import json
    import urllib.request
    port = _door_port()
    pid = _mlx._listener_pid(port)
    if pid is None:
        print(f"iris: DOWN — nothing listening on :{port}")
        raise SystemExit(1)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            h = json.load(r)
    except Exception as exc:
        print(f"iris: UP on :{port} (pid {pid}) but /health failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
    mlx = h.get("mlx") or {}
    ready = h.get("ready") or {}
    if not mlx.get("up"):
        tag = "irisd DOWN"
    elif mlx.get("busy"):
        tag = "irisd BUSY (in a gaze)"
    elif ready and all(ready.values()):
        tag = "irisd READY"
    else:
        tag = "irisd LOADING"
    models = ", ".join(f"{k}={'up' if v else '...'}" for k, v in ready.items())
    managed = _mlx._managed_arke()
    arke = ("arke " + ("up" if _mlx._arke_healthy(managed[0]) else "DOWN")) if managed \
        else "arke unmanaged"
    print(f"iris: door UP on :{port} (pid {pid}) — {tag} at {mlx.get('url')} "
          f"[{models}] — {arke}")


# One handler, seven methods. A multi-method api_route gives every method the SAME
# operation id, and OpenAPI wants them unique — the document failed a strict validator
# on `_forward__path__` seven times over (found 2026-09-18). Registering per method is
# the only way FastAPI lets each one carry its own id. Still registered LAST, so every
# explicit route above wins.
for _m in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"):
    app.add_api_route("/{path:path}", _forward, methods=[_m],
                      operation_id=f"forward_{_m.lower()}", include_in_schema=False)


def main() -> None:
    """THE Iris CLI (`iris`). start | stop | restart | status — the whole rig.
    For the models alone: `irisd start | stop | restart | status`."""
    args = sys.argv[1:]
    door_only = "--door-only" in args
    args = [a for a in args if a != "--door-only"]
    if args == ["start"]:
        _serve()
    elif args == ["stop"]:
        raise SystemExit(0 if _stop(door_only=door_only) else 1)
    elif args == ["restart"]:
        if not _stop(door_only=door_only):
            raise SystemExit(1)
        _serve()
    elif args == ["status"]:
        _status()
    else:
        print("usage: iris start | stop [--door-only] | restart [--door-only] | status"
              "   (models alone: irisd ...)", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
