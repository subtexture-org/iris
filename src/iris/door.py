"""Iris — the DOOR. The one address every caller knows (:1215), and nothing here
can block.

WHY TWO PROCESSES (Rob's call, 2026-09-01, after the measurement below):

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
Arke — so the operator's verbs mean what they meant yesterday (Rob, 2026-08-27: "stop
stops the pair"; now the trio). `irisd start|stop|restart|status` cycles the models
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
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from . import config
from . import server as _mlx
from .eye import RenderUnavailableError, SeePassError

app = FastAPI(
    title="Iris",
    version="0.2.0",
    description="The door. Render lane served here; every gaze forwarded to irisd.",
)

# ── the network lane, re-registered from server.py (one body per route) ─────────
app.middleware("http")(_mlx._assert_caller_timeout)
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
    down = _alarm.down_now()
    body = {
        "ok": not down,
        "role": "door",
    }
    if down:
        body["alarm"] = _alarm.text()
        body["down"] = sorted(down)
    return body | {
        "config_source": config.source(),
        "tier": _last_mlx.get("tier") or config.get("tier") or "max",
        "models": _last_mlx.get("models") or {},
        "ready": ready,
        "mlx": mlx,
        "percept": percept.snapshot(),
    }


# ── the alarm: a sibling that dies is SHOUTED about, never quietly restarted ────────
# Rob, 2026-09-05, after irisd died overnight with a clean log and the door kept
# answering ok:true for eight hours: "I want them to fail loudly." No launchd, no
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
            if _irisd_cmd() is not None:
                port = _mlx_port()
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


# ── /percept/*: the Salad perception nodes, and ONLY them ───────────────────────
# Rob, 2026-09-05: "a completely separate set of endpoints … I don't want to
# interfere with Pool's workload on the local percept." (And: "just pose", not
# see_pose.) So /segment, /embed and /see_pose stay exactly what they were — irisd, on the Mac — and these three go
# to a tailnet percept node or fail: no node ready → 503 backend_down, never a
# quiet fallback to the Mac. Same request and response shapes as the local routes,
# so a caller (Pan, first) switches a URL prefix and nothing else. `image_path`
# is read here on the Mac and shipped as bytes.
async def _percept_gaze(gaze: str, *, image: UploadFile | None, image_path: str | None,
                        data: dict) -> JSONResponse:
    from . import percept
    if percept.spec() is None:
        return _unavailable(503, "percept is disabled in iris.yml (percept.enabled)")
    png: bytes | None = None
    filename = "image.png"
    if image is not None:
        png = await image.read()
        filename = image.filename or filename
    elif image_path:
        p = Path(image_path).expanduser()
        if not p.is_file():
            return JSONResponse(status_code=404, content={"detail": f"image_path not found: {p}"})
        png, filename = p.read_bytes(), p.name
    elif not (gaze == "embed" and data.get("text")):
        return JSONResponse(status_code=400, content={"detail": "image (upload), image_path, or text required"})
    data = {k: str(v) for k, v in data.items() if v is not None}
    out = await asyncio.to_thread(percept.call, gaze, image=png, filename=filename, data=data)
    if out is None:
        snap = percept.snapshot()
        # 503 contract (nomia, 2026-08-29): `busy` = nodes are up but every queue for this
        # model is at percept.max_queue — retry in seconds; `backend_down` = no node is
        # ready at all. Pan holds an image 10 min on backend_down, so the two must differ.
        reason = "busy" if snap.get("ready") else "backend_down"
        return _unavailable(503, f"no percept node could take {gaze} "
                                 f"(ready: {snap.get('ready') or []})", reason=reason)
    # PROVENANCE (w4r3z-pan, 2026-09-05): Pan records `model` from the response, and a
    # remote embedding is the same network at a different precision (bf16 CUDA vs the
    # Mac's 8-bit MLX, cosine 0.998) — same space, not the same bytes — so it must be
    # labelled, not mixed in silently. The node itself returns the bare local body.
    if isinstance(out, dict):
        out = out | _PERCEPT_PROVENANCE.get(gaze, {}) | {"provider": "salad"}
    return JSONResponse(out)


_PERCEPT_PROVENANCE = {
    "embed":    {"model": "Qwen/Qwen3-VL-Embedding-2B", "precision": "bf16-cuda"},
    "segment":  {"model": "facebook/sam3", "precision": "fp32+bf16-autocast"},
    "see_pose": {"model": "rtmlib/RTMW-x-l", "precision": "onnx-cuda"},
}


@app.post("/percept/segment", tags=["percept"], summary="Grounded regions from a Salad perception node")
async def percept_segment(prompts: str = Form(..., description="comma-separated nouns to ground, e.g. woman,dog"),
                          image: UploadFile | None = File(None),
                          image_path: str | None = Form(None, description="a path on this Mac; read here, shipped as bytes"),
                          confidence: float = Form(0.4),
                          polygon_verts: int = Form(16)):
    """Same body as the local /segment: {"regions": [{prompt, score, bbox, area, polygon, verts}, …]}.
    Runs on a Salad node, never on the Mac; 503 backend_down when no node is ready."""
    return await _percept_gaze("segment", image=image, image_path=image_path,
                               data={"prompts": prompts, "confidence": confidence, "polygon_verts": polygon_verts})


@app.post("/percept/embed", tags=["percept"], summary="Recall vector from a Salad perception node")
async def percept_embed(image: UploadFile | None = File(None),
                        image_path: str | None = Form(None, description="a path on this Mac; read here, shipped as bytes"),
                        text: str | None = Form(None, description="embed this text instead of an image")):
    """Same body as the local /embed: {"vector": [2048 floats, unit-norm], "dim": 2048}.
    Same model and vector space as the Mac (Qwen3-VL-Embedding-2B)."""
    return await _percept_gaze("embed", image=image, image_path=image_path, data={"text": text})


@app.post("/percept/pose", tags=["percept"], summary="Whole-body pose from a Salad perception node")
async def percept_pose(image: UploadFile | None = File(None),
                       image_path: str | None = Form(None, description="a path on this Mac; read here, shipped as bytes"),
                       with_keypoints: bool = Form(True)):
    """Same body as the local /see_pose: {"skeleton_png_b64": …, "keypoints": [[[x,y,c]×133] per person]}."""
    return await _percept_gaze("see_pose", image=image, image_path=image_path,
                               data={"with_keypoints": "true" if with_keypoints else "false"})


@app.get("/percept/health", tags=["percept"], summary="Perception backends: Salad nodes (segment/embed/pose) and Phala (ask)")
def percept_health():
    """What the door knows about the perception nodes: roster, who is ready, queue
    depth per model on each ready node (one 2 s probe each)."""
    from . import percept
    if percept.spec() is None:
        return {"enabled": False}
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
    from . import phala
    return snap | {"queues": queues, "vlm": phala.health()}


# ── /percept/vlm: image + the caller's prompt, answered by Phala's attested Qwen ─
# Rob, 2026-09-05: "make a passthrough … for the captioning on Pan, same router
# setup." Pan brings its own prompt, so there is one route and no fixed prompt of
# ours. Same law as the rest of /percept/*: never irisd, the local routes never use
# Phala. Phala is stateless — every request is a fresh completion with the image
# resent — so several questions in ONE prompt is the cheap way; `prompts` (a JSON
# list) is the convenient way and costs one completion per entry.
async def _read_image(image: UploadFile | None, image_path: str | None):
    if image is not None:
        return await image.read(), (image.filename or "image.png"), None
    if image_path:
        p = Path(image_path).expanduser()
        if not p.is_file():
            return None, None, JSONResponse(status_code=404, content={"detail": f"image_path not found: {p}"})
        return p.read_bytes(), p.name, None
    return None, None, JSONResponse(status_code=400, content={"detail": "image (upload) or image_path required"})


@app.post("/percept/vlm", tags=["percept"], summary="Vision-language model on Phala (Qwen 3.8 27B, attested): image + your prompt → text")
async def percept_vlm(image: UploadFile | None = File(None),
                      image_path: str | None = Form(None, description="a path on this Mac; read here, shipped as bytes"),
                      prompt: str | None = Form(None, description="one question or instruction"),
                      prompts: str | None = Form(None, description='JSON list of prompts — one completion each, image resent each time'),
                      max_tokens: int | None = Form(None, description="sent only if given"),
                      temperature: float | None = Form(None, description="sent only if given")):
    """{"text": …, "model": …, "provider": "phala"} for `prompt`; {"answers": [{"prompt", "text"}…], …}
    for `prompts`. Plain text out — the caller owns the prompt and the parse. Passthrough:
    the image bytes go to Phala untouched. Phala keeps nothing between requests: the
    image is resent for every prompt in `prompts`."""
    import json as _json
    from . import phala
    png, name, err = await _read_image(image, image_path)
    if err is not None:
        return err
    asks: list[str]
    if prompts:
        try:
            asks = [str(x) for x in _json.loads(prompts)]
            if not asks or not isinstance(_json.loads(prompts), list):
                raise ValueError
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "prompts must be a non-empty JSON list of strings"})
    elif prompt:
        asks = [prompt]
    else:
        return JSONResponse(status_code=400, content={"detail": "prompt or prompts required"})
    try:
        outs = [await asyncio.to_thread(phala.vl, png, q, name, max_tokens=max_tokens,
                                        temperature=temperature)
                for q in asks]
    except phala.PhalaError as e:
        return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                            content={"unavailable": "phala", "reason": "backend_down", "scope": "fleet",
                                     "detail": str(e)[:300]})
    if prompts:
        return JSONResponse({"answers": [{"prompt": q, "text": o["text"]} for q, o in zip(asks, outs)],
                             "model": outs[0]["model"], "provider": "phala"})
    return JSONResponse(outs[0])


@app.api_route("/{path:path}",
               methods=["GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"])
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


@app.on_event("startup")
def _boot():
    """Arke first (renders need it now), irisd second (gazes can wait for it), then
    the recipe warm so a bare {prompt} render fills from the forge's own defaults.
    Every step best-effort — the door serves the moment it binds. Then the alarm
    thread watches both siblings for the life of the door — and only shouts."""
    threading.Thread(target=_alarm_loop, name="iris-alarm", daemon=True).start()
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
        from . import neoforge_proxy
        neoforge_proxy.refresh_recipes(force=True)
    except Exception as ex:
        print(f"  iris.boot: recipe warm skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)


# ── lifecycle: iris start | stop | restart | status — the whole rig ─────────────
def _door_log_path() -> str:
    import os
    return os.path.expanduser(str(config.get("server", "log_file") or "~/.iris/iris.log"))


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

    # WAIT FOR THE PROCESS, NOT THE PORT (2026-09-04). uvicorn drops its listener the
    # instant SIGTERM lands and then keeps the process alive until every in-flight
    # request finishes. Watching the port therefore said "free after 0s" while the
    # old Arke lived on for an hour draining renders to nodes that no longer existed —
    # and the door's six admission slots stayed pinned to that zombie, so every
    # /render was refused for 47 minutes. Now: give it `drain_s` to finish real work,
    # then SIGKILL — an in-flight request that cannot finish inside the drain is a
    # hung one, and the caller's bounce contract already covers a lost render.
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
    `door_only` (the --door-only flag, Rob 2026-09-03): bounce the router and leave
    the loaded models and the live perimeter standing — a door-code change should
    not cost a minute of MLX reload or a drain of in-flight renders."""
    # THE DOOR HOLDS NOTHING (2026-09-05): its in-flight requests are relays; a relay
    # to a dying node can sit on a 120 s read timeout, and the old door did — 57 s of
    # "connection refused" for Pan while we waited on it. 5 s, then SIGKILL; the caller
    # retries the one request that died.
    ok = _stop_port(_door_port(), "iris", 5)
    if door_only:
        print("iris: --door-only — irisd and arke left running")
        return ok
    if _irisd_cmd() is not None:
        ok = _stop_port(_mlx_port(), "irisd", 150) and ok
    else:
        print("iris: mlx.managed is false — irisd left running")
    managed = _mlx._managed_arke()
    if managed:
        # WAIT for the port, not just signal it (2026-09-03): a SIGTERM'd Arke keeps
        # answering /health while uvicorn drains its in-flight renders, so the boot
        # that follows a `restart` saw "arke already up", skipped the spawn, and the
        # perimeter died 2s later. 14 minutes of renders bounced before anyone
        # noticed. Renders can take ~80s, so give it a real drain.
        ok = _stop_port(managed[1], "arke", 150) and ok
    return ok


def _serve() -> None:
    import os
    import uvicorn
    host = config.get("server", "host") or "127.0.0.1"
    port = _door_port()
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
