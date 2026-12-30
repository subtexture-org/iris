"""Iris — the DOOR. The one address callers use (:7406), and nothing here blocks on a model.

WHY TWO PROCESSES:

    MLX binds its Metal command stream to the thread that created it. A model call
    on any other thread aborts in C++, so every gaze in irisd runs on its main-thread
    event loop, one at a time.

    Offloading network routes (/render, /upscale) to worker threads inside the same
    process is not enough: the event loop still accepts every request, dispatches it
    to the thread pool, and writes the response back when the thread finishes. While
    a multi-second gaze holds the main thread's event loop, no other request can
    enter or leave.

    Giving the models their own process (irisd) gives them a main thread of their
    own, leaving the door's event loop free at all times:

        callers ──→ iris  :7406  (THIS — router, no MLX loaded, never blocks)
                      ├─→ arke  :7407       → render & clip servers (/render, /upscale, /gen)
                      ├─→ irisd :7500       → on-device MLX models (gazes, local /percept/*)
                      └─→ sidecars & nodes  → local sidecars (:7501-:7508) and remote percept/vlm

WHAT LIVES HERE:
  * Render lane (/render, /upscale, /neoforge/*): server.py's route functions
    re-registered on this app so there is one body per route. Importing server.py
    loads no model: eye.py imports MLX lazily inside methods.
  * Health and auth (/iris/health, /health, /iris/whoami): Subtexture token gate,
    unified readiness check, sidecar telemetry and two-hour request counts.
  * Perception and extraction relays (/percept/*, /gliner2-*): forwards to irisd or
    remote perception nodes, caption servers (vlm.local, tag:vlm
    nodes, Phala), Bonsai-JEV, video-embed, Apple Vision, face, dino and GLiNER.
  * Queued generation relay (/gen, /gen/*): verbatim passthrough to Arke.
  * Catch-all forward (/{path}): forwards every other route verbatim to irisd
    (503 backend_down when irisd is unreachable).

LIFECYCLE: `iris daemon run|start|stop|restart|status` manages the whole rig: this
door, irisd, enabled sidecars (vlm.local, vlm.jev, video_embed, apple_vision,
gliner) and a managed Arke. `run` stays in the terminal; `start` detaches and
returns once GET /iris/health answers. `iris start|stop|restart|status` are aliases.
`irisd start|stop|restart|status` cycles the model process alone without
interrupting renders.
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

from . import __version__, config, controls, proc, service_token, sidecars
from . import subtexture_auth as auth
from . import server as _mlx
from . import telemetry
from .eye import RenderUnavailableError, SeePassError

app = FastAPI(
    title="Iris",
    version=__version__,
    description="The door. Render lane served here; every gaze forwarded to irisd.",
)

# ── the network lane, re-registered from server.py (one body per route) ─────────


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


# ── who may call what ────────────────────────────────────────────────────────────
# The rules are Subtexture's and live in subtexture_auth; this block only sorts the
# door's routes into classes and applies the gate to every request.
#   open  GET /iris/health, /health, /iris/whoami, /openapi.json: never checked.
#   use   everything else. Permissive (the default): no Authorization header is fine;
#         a header that is sent and is not a valid token is 401. Enforced: a valid
#         token is required; an identity's own token passes (the machine owner's
#         included), a service's token needs the scope iris:use in its grant.
# The mode is read again at most every two seconds, so it changes without a restart.
#
# Onward hops. irisd and the sidecars listen on loopback only and check nothing; the
# caller's Authorization header is dropped before a request goes to them. Remote
# percept and vlm nodes and the caption API get their own credentials and never the
# caller's token. Arke runs the same check as this door: /gen passes the caller's
# header through, and calls with no caller's header to pass (the render lane, the
# door's own reads) present Iris's service token in enforced mode (service_token.py).
#
# The controls list has two classes of its own:
#   read   GET /iris/controls: as any other route, but a service's grant may hold
#          iris:read, iris:use or iris:admin. A page that only shows state needs no more.
#   change POST /iris/controls/{id}: the machine owner (owner.json), or a service the
#          machine owner granted the scope iris:admin. That scope is never in the
#          default grants; the owner adds it on purpose. On a permissive machine no
#          token is needed, but a token that is sent must qualify.
SCOPE = "iris:use"
ADMIN_SCOPE = "iris:admin"
READ_SCOPES = ("iris:read", SCOPE, ADMIN_SCOPE)
_OPEN = {"/iris/health", "/health", "/iris/whoami", "/openapi.json"}
gate = auth.Gate()


def route_class(method: str, path: str) -> str:
    if method == "GET" and path in _OPEN:
        return "open"
    if method == "POST" and path.startswith("/iris/controls/"):
        return "change"
    if method == "GET" and path == "/iris/controls":
        return "read"
    return "use"


def _check_read(authorization: str | None) -> None:
    """Allow a read of the controls list or raise Denial: the use rule, except that
    a service's grant needs only one of READ_SCOPES."""
    caller = gate.check("use", authorization)
    if caller is not None and not any(caller.allows_scope(s) for s in READ_SCOPES):
        auth.require_scope(caller, READ_SCOPES[0])


def _check_change(authorization: str | None) -> None:
    """Allow a change to a control or raise Denial. A service may when the machine
    owner granted it iris:admin; a grant from anyone else does not count. Anyone
    else is held to the admin rule: the machine owner's own token, or no token at
    all on a permissive machine."""
    caller = gate.identify(authorization)
    if caller is None or caller.actor is None:
        gate.check("admin", authorization)
        return
    auth.require_scope(caller, ADMIN_SCOPE)
    try:
        owner = gate.keys().owner()
    except auth.AuthError as e:
        raise auth.Denial.forbidden(f"the machine owner cannot be read: {e}") from e
    if owner is None or not owner.matches(caller):
        raise auth.Denial.forbidden(
            f"{ADMIN_SCOPE} counts only in a grant from the machine owner; this grant "
            f"is from {caller.subject}")


def _denied(denial: auth.Denial) -> JSONResponse:
    body = {"error": denial.reason, "origin": "iris",
            "reason": "unauthorized" if denial.status == 401 else "forbidden"}
    if denial.required_scope:
        body["scope_required"] = denial.required_scope
    headers = {"WWW-Authenticate": denial.www_authenticate} if denial.www_authenticate else {}
    return JSONResponse(status_code=denial.status, content=body, headers=headers)


@app.middleware("http")
async def _authorize(request: Request, call_next):
    """The gate, outermost: a refused request reaches no handler and is not counted
    as work in last2h."""
    kind = route_class(request.method, request.url.path)
    authorization = request.headers.get("authorization")
    try:
        if kind == "change":
            _check_change(authorization)
        elif kind == "read":
            _check_read(authorization)
        elif kind != "open":
            gate.check(kind, authorization, SCOPE)
    except auth.Denial as denial:
        return _denied(denial)
    path = request.url.path
    if (path in _RENDER_PATHS or path.startswith("/neoforge/")) and not _render_configured():
        return _unconfigured("render", "render.url",
                             "render.url is empty, so this install has no render server to send to")
    return await call_next(request)


_RENDER_PATHS = {"/render", "/upscale"}


def _render_configured() -> bool:
    return bool(str(config.get("render", "url", default="") or "").strip())


async def _refuse_local_path(request: Request) -> JSONResponse | None:
    """In enforced mode a caller may not name a file on this machine. irisd's routes
    (/see, /aes, /vl, /see_embed, /embed, /segment, /see_pose, reached through the
    relay below and through /percept/segment|embed|pose in local mode) accept an
    `image_path` form field and open that path themselves; with it, anyone holding a
    token could have the server read any image file the service user can. Enforced,
    such a request is refused here and the caller uploads the bytes as `image`.
    Permissive, nothing changes. Returns the refusal, or None to go on."""
    if gate.mode() != auth.ENFORCED:
        return None
    ctype = request.headers.get("content-type", "").lower()
    if not ctype.startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        return None
    await request.body()                              # cached: the handler reads it again
    try:
        form = await request.form()
    except Exception:                                 # noqa: BLE001 — not a form irisd will accept either
        return None
    if not str(form.get("image_path") or "").strip():
        return None
    return JSONResponse(status_code=403, content={
        "error": "image_path is refused in enforced mode: upload the image bytes in the "
                 "`image` field instead of naming a file on this machine",
        "origin": "iris", "reason": "forbidden", "field": "image_path"})


# Arke requests made by the shared render code go through one function. In the door
# process it is wrapped so that, in enforced mode, a request with no Authorization
# header carries Iris's service token.
from . import neoforge_proxy as _np                   # noqa: E402

_arke_request = _np._request


def _arke_request_with_token(upstream_path: str, *, headers: dict | None = None, **kw):
    return _arke_request(upstream_path, headers=service_token.headers(gate.mode(), headers), **kw)


_np._request = _arke_request_with_token

app.exception_handler(RenderUnavailableError)(_mlx._render_unavailable_handler)
app.exception_handler(SeePassError)(_mlx._see_pass_handler)

app.post("/render")(_mlx.render)
app.post("/upscale")(_mlx.upscale)
app.get("/neoforge/internal/ping")(_mlx.neoforge_ping)
app.get("/neoforge/sdapi/v1/sd-models")(_mlx.neoforge_sd_models)
app.get("/neoforge/sdapi/v1/loras")(_mlx.neoforge_loras)


# ── where irisd lives ───────────────────────────────────────────────────────────
def _door_port() -> int:
    return int(config.get("server", "port", default=7406) or 7406)


def _mlx_port() -> int:
    return int(config.get("mlx", "port", default=7500) or 7500)


def _mlx_base() -> str:
    host = config.get("mlx", "host") or "127.0.0.1"
    return f"http://{host}:{_mlx_port()}"


# ── health: one definition of ok, used by /health, /iris/health and `iris status` ──
# The door is ok when all of these hold:
#   * irisd answers (busy inside a gaze counts as answering);
#   * every model irisd should hold is loaded, unless local_models_load_at_boot is false:
#     then "models off" is the intended state, not a fault;
#   * every ENABLED sidecar is up, which means it answers and its model reports loaded;
#   * the alarm holds nothing (irisd or a managed Arke missing for two checks running).
# Whatever fails is named in `down`. GET /iris/health reads only memory (the telemetry
# poller's last reading, at most telemetry.POLL_S old). GET /health applies the same
# rule to a live probe of irisd, so the two can differ only by the age of the reading.
_last_mlx: dict = {}
_last_mlx_at: float | None = None
_STARTED_AT = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
_NOT_READY = {"sam3": False, "vl": False, "embed": False, "text": False}


def _irisd_load_at_boot() -> bool | None:
    """local_models_load_at_boot as the running irisd reports it: the value it started
    with. None when it has not answered yet."""
    running = (telemetry.sidecars().get("irisd") or {}).get("local_models_load_at_boot")
    if running is None:
        running = _last_mlx.get("local_models_load_at_boot")
    return None if running is None else running is not False


def _load_at_boot() -> bool:
    """local_models_load_at_boot as irisd runs with it, or the config value before
    irisd has answered. False: irisd holds nothing on purpose. A control may have set
    a different value for irisd's next start; GET /iris/controls shows that."""
    running = _irisd_load_at_boot()
    if running is not None:
        return running
    return config.get("local_models_load_at_boot", default=True) is not False


def _boot_skipped() -> set[str]:
    """Models irisd leaves out of its boot load (local_models_skip): not loaded on
    purpose, so not a reason for the door to be down."""
    return {str(n) for n in (config.get("local_models_skip", default=None) or [])}


def _down(irisd_up: bool, ready: dict, side: dict) -> list[str]:
    """The one rule. Everything that makes the door not ok, by name."""
    down = set(_alarm.down_now())
    if not irisd_up:
        down.add("irisd")
    elif _load_at_boot() and not (ready and all(
            v for k, v in ready.items() if k not in _boot_skipped())):
        down.add("models")
    down |= {n for n, s in side.items()
             if n != "irisd" and s.get("enabled") and s.get("up") is not True}
    return sorted(down)


def _irisd_cached(side: dict) -> tuple[bool, dict]:
    """(answering, model readiness) from the poller's last reading of irisd."""
    s = side.get("irisd") or {}
    up = s.get("up") is True
    ready = dict(s.get("ready") or _last_mlx.get("ready") or _NOT_READY)
    return up, (ready if up else {k: False for k in ready})


@app.get("/health")
def health():
    """The door's health with a live reading of irisd. irisd is a field here, never a
    dependency: the probe distinguishes refused (down), accepted but silent for 0.5 s
    (up and busy inside a gaze, which is normal) and answered (up; its model roster is
    cached so a busy tick still reports the last true one)."""
    global _last_mlx, _last_mlx_at
    base = _mlx_base()
    mlx: dict = {"url": base, "up": False, "busy": False}
    try:
        # read=0.5 is the ceiling on this route's latency while irisd is in a gaze; an
        # idle irisd answers in well under that.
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
    ready = dict(_last_mlx.get("ready") or _NOT_READY)
    if not mlx["up"]:
        ready = {k: False for k in ready}         # a dead irisd is not ready, whatever it said last
    from . import percept
    if percept.spec() is not None:            # keep the roster warm; never block on it
        threading.Thread(target=percept.refresh, name="percept-refresh", daemon=True).start()
    side = telemetry.sidecars()
    down = _down(mlx["up"], ready, side)
    body = {
        "ok": not down,
        "role": "door",
    }
    if down:
        body["alarm"] = _alarm.text() or "; ".join(down)
        body["down"] = down
    return body | {
        "config_source": config.source(),
        "tier": _last_mlx.get("tier") or config.get("tier") or "max",
        "models": _last_mlx.get("models") or {},
        "ready": ready,
        "local_models_load_at_boot": _load_at_boot(),
        "mlx": mlx,
        "percept": percept.snapshot(),
        "last2h": telemetry.last2h.snapshot(),
        "sidecars": side,
    } | ({"gen": g} if (g := _gen_summary()) is not None else {})


# The routes behind each sidecar, as last2h names them (telemetry.kind_of).
_SIDECAR_KINDS = {
    "vlm.jev": ["percept/vlm-jev"],
    "apple_vision": ["percept/aesthetics", "percept/ocr", "percept/labels", "percept/featureprint"],
    "gliner": ["gliner2-decide", "gliner2-extract"],
    "embed8b": ["percept/embed-8b"],
    "siglip2": ["percept/siglip2"],
    "iqa": ["percept/iqa"],
    "rerank": ["percept/rerank"],
    "text_steer": ["percept/text-encode", "percept/text-generate-steered"],
}
# irisd's own routes that need a model it loads when it starts.
_IRISD_KINDS = ["see", "see_embed", "vl", "embed", "segment", "generate_text", "compose"]


def _configured_capabilities() -> list[str]:
    """What this door is set up to serve: the kinds of work a caller can expect to
    succeed once the processes behind them are up. Each name is a key `last2h.byKind`
    uses for that work, so the two lists can be read against each other; `gen` stands
    for every `gen/<kind>`, since the kinds are Arke's to name. From config, and for
    the percept routes also from the node roster, since percept nodes are found and
    not configured: depth is listed while a node is known, and the other three while
    a node or a local model is."""
    from . import percept, phala, vlm
    caps = list(_IRISD_KINDS) if _load_at_boot() else []
    if percept.spec() is not None:
        nodes = bool(percept.snapshot()["nodes"])
        if nodes or _load_at_boot():
            caps += ["percept/segment", "percept/embed", "percept/pose"]
        if nodes:
            caps.append("percept/depth")
        if percept.snapshot().get("embed8bReady"):
            caps.append("percept/video-embed")
    if vlm.spec() is not None or vlm.local_spec() is not None or phala.spec() is not None:
        caps.append("percept/vlm")
    for name in ("face", "dino"):
        sec = config.section(name)
        if sec.get("enabled") and sec.get("url"):
            caps.append(f"percept/{name}")
    for sc in sidecars.SIDECARS:
        if sc.probed and sc.enabled():
            caps += _SIDECAR_KINDS.get(sc.name, [])
    if _render_configured():
        caps += ["render", "upscale"]
    if _gen_base() is not None:
        caps.append("gen")
    return caps


def _upstream_last_answer(side: dict) -> dict:
    """By name, for each enabled process behind the door: how its last health probe
    went and when. Built from the poller's cache; nothing is asked here."""
    out = {}
    for name, s in side.items():
        if not s.get("enabled") or "at" not in s:
            continue
        status = ("busy" if s.get("busy") else "up" if s.get("up") is True
                  else "loading" if s.get("loading") else "down")
        at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(s["at"]))
        out[name] = {"ok": s.get("up") is True, "status": status,
                     "detail": s.get("error"), "asOf": at, "at": at}
    return out


@app.get("/iris/whoami", tags=["health"], summary="Who the door takes the caller to be")
def iris_whoami(request: Request) -> dict:
    """No Authorization header: `caller` and `actor` are null. A valid token: the
    caller's address, and the service acting for it when it is a service token. A
    token that is not accepted: 401, in either mode. Never needs a token itself."""
    try:
        caller = gate.identify(request.headers.get("authorization"))
    except auth.Denial as denial:
        return _denied(denial)
    return auth.whoami_body(caller, service="iris", authMode=gate.mode())


@app.get("/iris/health", tags=["health"],
         summary="The door's health from memory only: alarms, sidecars, two-hour counts")
def iris_health():
    """Reads memory and nothing else, so it answers in milliseconds whatever irisd or a
    sidecar is doing. Sidecar states are at most telemetry.POLL_S old (see age_s). `ok`
    follows the same rule as /health; /health additionally probes irisd live."""
    from . import paths, percept
    side = telemetry.sidecars()
    irisd_up, ready = _irisd_cached(side)
    down = _down(irisd_up, ready, side)
    body = {"ok": not down, "service": "iris", "role": "door", "version": __version__,
            "port": _door_port(), "startedAt": _STARTED_AT, "authMode": gate.mode()}
    if gate.mode_error:
        body["authModeError"] = gate.mode_error       # the setting is malformed: enforced
    if down:
        body["down"] = down
    return body | {
        "config_source": config.source(),
        "configuredCapabilities": _configured_capabilities(),
        "ready": ready,
        "local_models_load_at_boot": _load_at_boot(),
        "sidecars": side,
        "upstreamLastAnswer": _upstream_last_answer(side),
        "percept": percept.snapshot(),
        "last2h": telemetry.last2h.snapshot(),
    }


# ── the alarm: a sibling that dies is SHOUTED about, never quietly restarted ────────
# Failures must be loud, not healed in the dark. No launchd, no keeper, no automatic
# respawn — the door's job is to make the failure impossible to miss: /health goes
# ok:false with `alarm` and `down`, a banner lands in the door's log every minute for
# as long as it lasts, and macOS gets a notification on the way down and on the way
# back. Putting it back is an operator's decision (`irisd start`).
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
    if kind in ("down", "back") and config.get("server", "notify", default=True) and sys.platform == "darwin":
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
            kind = _alarm.observe("irisd", proc.listener_pid(port) is not None, now)
            if kind:
                _shout(kind, "irisd", port)
            managed = _mlx._managed_arke()
            if managed:
                kind = _alarm.observe("arke", proc.listener_pid(managed[1]) is not None, now)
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
    """One pooled client per process. Read timeout is LONG by design: gazes such as
    /see or /move can run for minutes under load, and a short timeout here would 504
    healthy work. Connect is short: irisd's blocked loop does not stop the kernel
    accepting, so connect failing means it is genuinely gone."""
    global _aclient
    if _aclient is None:
        read = float(config.get("mlx", "proxy_read_timeout_secs", default=900) or 900)
        _aclient = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=2.0, read=read, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=32),
        )
    return _aclient


async def _relay(url: str, request: Request, *, label: str, timeout: float,
                 default_ctype: str, stream: bool = False) -> Response:
    """POST the caller's body to `url` and return the answer unchanged: status, body
    and content-type. The body is read whole, or passed through as it arrives when
    `stream` is set (large uploads). A transport failure is 503 backend_down. Every
    relay shares the one pooled client; `timeout` applies to this request only."""
    content = request.stream() if stream else await request.body()
    try:
        r = await _client().post(url, content=content, timeout=httpx.Timeout(timeout),
                                 headers={"content-type": request.headers.get("content-type",
                                                                              default_ctype)})
    except httpx.HTTPError as e:
        return _unavailable(503, f"{label} {url} unreachable ({type(e).__name__})")
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


def _unavailable(status: int, detail: str, reason: str = "backend_down") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"unavailable": "model_server", "reason": reason, "scope": "fleet", "detail": detail},
        headers={"Retry-After": "10"},
    )


def _unconfigured(capability: str, key: str, detail: str) -> JSONResponse:
    """503 for a capability this install has not turned on. The body says so in a form
    a program can act on: `error` is "capability_unconfigured", `capability` names it
    and `hint` names the config key to set. The older fields (`unavailable`, `reason`,
    `scope`, `detail`) and Retry-After are still there for callers that read them."""
    from . import paths
    where = str(paths.config_dir() / "iris" / "config.toml").replace(str(Path.home()), "~", 1)
    r = _unavailable(503, detail)
    body = {"error": "capability_unconfigured", "capability": capability,
            "hint": f"set {key} in {where}"}
    import json
    return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                        content=body | json.loads(r.body))


def _node_form(props: dict, required: list[str]) -> dict:
    """OpenAPI for a route that relays a multipart body verbatim.

    The route takes the raw request, so FastAPI can infer nothing: these schemas are
    written by hand to match the perception node's own signature
    (deploy/salad-percept/app.py). Defaults shown are the NODE's — this door sends
    only what the caller sent, and a field left out is defaulted there, not here."""
    return {"requestBody": {"required": True, "content": {"multipart/form-data": {
        "schema": {"type": "object", "properties": props, "required": required}}}}}


_IMAGE_FIELD = {"type": "string", "format": "binary", "description": "the image, as an upload"}


# ── /percept/*: a percept node when one can take it, this machine's model if not ──
# /percept/segment, /percept/embed, /percept/pose and /percept/depth go to a tailnet
# percept node whenever one can take the gaze. The nodes are looked for the whole time
# percept is enabled, so one that comes up is used without anything being set. With no
# node to take it, segment, embed and pose run on irisd's own models on this machine;
# there is no local depth model, so depth answers 503 backend_down until a node is up.
# A node named for one gaze (depth-..., see percept.GAZE_KINDS) is tried before the
# shared nodes, after this machine's own model when that is preferred.
# `percept.prefer.<name>: local` turns the order round for one of those three: this
# machine first, a node when it cannot. It is an order, never a way to stop looking.
# The two are different builds of each model (precision, runtime, embed instruction),
# so their vectors are close but not the same. Every answer is stamped with
# model/precision/provider so a caller can keep them apart.
#
# One route per model, and each is a pure relay of that model's own API:
# the caller's bytes go to the backend as they arrived, the backend's bytes come back as
# they were sent, status and content-type included. This door declares no fields, fills
# in no defaults and reads no files. The node's API is the contract; see
# deploy/salad-percept/app.py for it. irisd's routes take the same fields.
_LOCAL_PERCEPT = {"segment": "segment", "embed": "embed", "pose": "see_pose"}


async def _percept_gaze(gaze: str, request: Request) -> Response:
    from . import percept
    if percept.spec() is None:
        return _unconfigured(gaze, "percept.enabled = true",
                             "percept is disabled in iris.yml (percept.enabled)")
    body = await request.body()
    ctype = request.headers.get("content-type", "application/octet-stream")
    local = gaze in _LOCAL_PERCEPT and _load_at_boot()
    tried_local = None
    if local and percept.prefer(gaze)[0] == "local":
        # This machine first. A 503 from it (the model process down or busy) is not an
        # answer about the image, so a node gets the call; anything else is returned.
        tried_local = await _forward(_LOCAL_PERCEPT[gaze], request)
        if tried_local.status_code != 503:
            return tried_local
    out = None
    if gaze in percept.GAZE_KINDS:                 # a node that runs only this model first
        out = await asyncio.to_thread(percept.forward, gaze, body, ctype, gaze)
    if out is None:
        out = await asyncio.to_thread(percept.forward, gaze, body, ctype)
    if out is not None:
        status, content, out_ctype = out
        return Response(content=content, status_code=status, media_type=out_ctype)
    if tried_local is not None:
        return tried_local
    if local:
        return await _forward(_LOCAL_PERCEPT[gaze], request)
    # Never `busy`: a busy node queues the gaze, so the only 503 here is no node ready,
    # or every ready node failing the call, with no model for it on this machine.
    snap = percept.snapshot()
    return _unavailable(503, f"no percept node could take {gaze} "
                             f"(ready: {snap.get('ready') or []}), and this machine "
                             f"has no {gaze} model loaded", reason="backend_down")


@app.post("/percept/segment", tags=["percept"], summary="Grounded regions from a percept node, or this machine's model when none is up",
          openapi_extra=_node_form({
              "prompts": {"type": "string", "description": "comma-separated nouns to ground, e.g. woman,dog"},
              "image": _IMAGE_FIELD,
              "confidence": {"type": "number", "description": "node default 0.4"},
              "polygon_verts": {"type": "integer", "description": "node default 16"}},
              ["prompts"]))
async def percept_segment(request: Request):
    """Relayed verbatim to the perception node's own POST /segment, or with no node
    up to irisd's POST /segment (multipart: image,
    prompts, and whatever else that route takes). Its answer is returned unchanged."""
    return await _percept_gaze("segment", request)


@app.post("/percept/embed", tags=["percept"], summary="Recall vector from a percept node, or this machine's model when none is up",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "text": {"type": "string", "description": "embedded jointly with the image, or alone"}},
              []))
async def percept_embed(request: Request):
    """Relayed verbatim to the perception node's own POST /embed, or with no node
    up to irisd's POST /embed. Its answer is
    returned unchanged."""
    return await _percept_gaze("embed", request)


@app.post("/percept/pose", tags=["percept"], summary="Whole-body pose from a percept node, or this machine's model when none is up",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "with_keypoints": {"type": "boolean", "description": "node default true"}},
              []))
async def percept_pose(request: Request):
    """Relayed verbatim to the perception node's own POST /pose, or with no node
    up to irisd's POST /see_pose. Its answer is
    returned unchanged."""
    return await _percept_gaze("pose", request)


@app.post("/percept/depth", tags=["percept"], summary="Monocular depth from a remote percept node",
          openapi_extra=_node_form({"image": _IMAGE_FIELD}, []))
async def percept_depth(request: Request):
    """Relayed verbatim to the perception node's own POST /depth. Its answer is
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
        return _unconfigured("vlm.jev", "vlm.jev.enabled = true (and vlm.jev.dir)",
                             "vlm-jev is disabled in iris.yml (vlm.jev.enabled)")
    url = f"http://{s['host']}:{s['port']}/v1/decide"
    return await _relay(url, request, label="vlm-jev", timeout=600, default_ctype="application/json")


_VIDEO_EMBED_DOC = {
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["video"], "properties": {
            "video": {"type": "string", "format": "binary",
                      "description": "the video, as an upload (anything ffmpeg reads: mp4, mov, webm ...)"},
            "text": {"type": "string", "description": "optional text embedded jointly with the video"},
            "fps": {"type": "number", "description": "frames per second of video to look at; server default 1"},
            "max_frames": {"type": "integer",
                           "description": "most frames, spread evenly over the clip; server default 64"}}}}}},
    "responses": {"200": {"description": "One vector for the whole video, in the same space as /percept/embed-8b",
                          "content": {"application/json": {"example": {
                              "vector": [0.0123, -0.0456, "... 4096 numbers"], "dim": 4096, "frames": 12,
                              "frame_times": [0.0, 1.0, 2.0, "..."], "duration_seconds": 12.042,
                              "input_tokens": 3725, "truncated": False, "elapsed_seconds": 6.1,
                              "model": "Qwen/Qwen3-VL-Embedding-8B",
                              "precision": "int8-bnb-cuda", "provider": "clxbox"}}}},
                  "422": {"description": "the upload is not a video ffmpeg can decode; do not retry"},
                  "500": {"description": "the model failed on a readable video; retry later"},
                  "503": {"description": "percept disabled in iris.yml, or no 8B embedder node up"}}}


@app.post("/percept/video-embed", tags=["percept"],
          summary="Recall vector for a whole video (Qwen3-VL-Embedding-8B on an 8B node) — video only",
          openapi_extra=_VIDEO_EMBED_DOC)
async def percept_video_embed(request: Request):
    """Relayed verbatim to an 8B embedder node's POST /embed-video (hostname or static
    node name embed8b-…, deploy/salad-percept/app.py): multipart `video` (+ optional
    `text`, `fps`, `max_frames`). For VIDEOS only; images and text go to
    /percept/embed-8b, whose index the vector shares (same model, instruction and
    pooling). Its answer is forwarded unchanged. No 8B node up → 503 backend_down:
    there is no fallback, since any other model's vector would land in the wrong index."""
    from . import percept
    if percept.spec() is None:
        return _unconfigured("percept", "percept.enabled = true",
                             "video embedding runs on an 8B embedder node and percept is "
                             "disabled in iris.yml (percept.enabled)")
    body = await request.body()
    ctype = request.headers.get("content-type", "application/octet-stream")
    out = await asyncio.to_thread(percept.forward, "embed-video", body, ctype, "embed8b")
    if out is not None:
        status, content, out_ctype = out
        return Response(content=content, status_code=status, media_type=out_ctype)
    return _unavailable(503, "no 8B embedder node could take the video (ready: "
                             f"{percept.snapshot().get('embed8bReady') or []})")


async def _vector_sidecar(name: str, request: Request) -> Response:
    """Relay a multipart body verbatim to one of the image sidecars (embed8b, siglip2,
    iqa, rerank) at its own url and return its answer unchanged; disabled or
    unreachable → 503 backend_down."""
    import importlib
    mod = importlib.import_module(f"iris.{name}")
    s = mod.settings()
    if not s["enabled"]:
        return _unconfigured(name, f"{name}.enabled = true",
                             f"{name} is disabled in iris.yml ({name}.enabled)")
    url = f"http://{s['host']}:{s['port']}{mod.ROUTE}"
    return await _relay(url, request, label=name, timeout=600, default_ctype="", stream=True)


_VECTOR_ERRORS = {"422": {"description": "the upload is not a readable image; do not retry"},
                  "500": {"description": "the model failed on a readable input; retry later"},
                  "503": {"description": "disabled in iris.yml, still loading, or unreachable"}}


@app.post("/percept/embed-8b", tags=["percept"],
          summary="Recall vector from Qwen3-VL-Embedding-8B, on an 8B node or this machine: 4096 floats, image and/or text",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "text": {"type": "string", "description": "embedded jointly with the image, or alone"}},
              []) | {"responses": _VECTOR_ERRORS})
async def percept_embed_8b(request: Request):
    """Qwen3-VL-Embedding-8B. Takes what /percept/embed takes (image, text, or both as
    one joint vector) and answers `vector` (4096 floats, L2-normalised), `dim`, `model`,
    `precision` and `provider`. NOT in /percept/embed's space: keep it in an index of its
    own, keyed on `model`. An 8B embedder node on the tailnet (hostname embed8b-…) takes
    it first, its answer relayed as sent; this machine's model (iris/embed8b.py at
    embed8b.url, which adds `normalized`, `queued_seconds` and `elapsed_seconds`) takes
    it when no node can."""
    from . import percept
    if percept.spec() is not None:
        body = await request.body()
        ctype = request.headers.get("content-type", "application/octet-stream")
        out = await asyncio.to_thread(percept.forward, "embed", body, ctype, "embed8b")
        if out is not None:
            status, content, out_ctype = out
            return Response(content=content, status_code=status, media_type=out_ctype)
    return await _vector_sidecar("embed8b", request)


@app.post("/percept/siglip2", tags=["percept"],
          summary="SigLIP 2 so400m vector on this machine: 1152 floats for an image, or for a text",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "text": {"type": "string", "description": "a search text, instead of an image"}},
              []) | {"responses": _VECTOR_ERRORS})
async def percept_siglip2(request: Request):
    """Relayed verbatim to iris/siglip2.py's POST /embed at siglip2.url. Send an image OR
    a text, never both (400): the image tower and the text tower give separate vectors
    in one shared space, so a text vector searches image vectors. Answers `vector` (1152
    floats, L2-normalised), `dim`, `normalized`, `input` ("image" or "text"), `model`,
    `precision`, `provider`, `queued_seconds`, `elapsed_seconds`. The image is resized to
    the model's fixed square by the model's own processor, without cropping. Its own
    space: an index of its own, keyed on `model`."""
    return await _vector_sidecar("siglip2", request)


@app.post("/percept/iqa", tags=["percept"],
          summary="TOPIQ-NR technical quality on this machine: one score and its 256 features",
          openapi_extra=_node_form({"image": _IMAGE_FIELD}, ["image"]) | {"responses": _VECTOR_ERRORS})
async def percept_iqa(request: Request):
    """Relayed verbatim to iris/iqa.py's POST /iqa at iqa.url. Image only (text → 400).
    Answers `score` (about 0 to 1, higher is better; `higher_is_better` says so),
    `vector` (the 256 features the score is read from, not normalised), `dim`,
    `normalized`, and how the image was sized before scoring: `image_width`,
    `image_height`, `scored_width`, `scored_height`, `long_side_max`, `resample`; then
    `model`, `precision`, `provider`, `queued_seconds`, `elapsed_seconds`. It measures
    technical quality (sharpness, noise, compression, exposure), not taste."""
    return await _vector_sidecar("iqa", request)


@app.post("/percept/rerank", tags=["percept"],
          summary="Qwen3-VL-Reranker-2B on this machine: how well each candidate image answers one query",
          openapi_extra=_node_form({
              "query": {"type": "string", "description": "what is being searched for"},
              "query_image": _IMAGE_FIELD,
              "instruction": {"type": "string", "description": "the task, in one sentence; a default when absent"},
              "max_image_tokens": {"type": "integer", "description": "64 to 1280; default from rerank.image_tokens"},
              "document": {"type": "string", "format": "binary",
                           "description": "one candidate image; repeat the part for each candidate"}},
              ["document"]) | {"responses": _VECTOR_ERRORS})
async def percept_rerank(request: Request):
    """Relayed verbatim to iris/rerank.py's POST /rerank at rerank.url. Send a `query`
    (text), a `query_image`, or both, and one `document` part per candidate image (1 to
    rerank.max_documents, default 100). Answers `scores` (one per document, in the order
    sent, 0 to 1, higher is more relevant), `logits` (the raw values the scores are the
    sigmoid of), `n`, `image_tokens` (the size each image was scaled down to),
    `instruction`, `model`, `precision`, `provider`, `queued_seconds`,
    `elapsed_seconds`. A cross-encoder: each candidate costs a pass through the model,
    so send a short list. 422 names the document that could not be decoded."""
    return await _vector_sidecar("rerank", request)


async def _text_steer(route: str, request: Request) -> Response:
    """Relay a JSON body verbatim to iris/text_steer.py at text_steer.url; disabled or
    unreachable → 503 backend_down."""
    from . import text_steer
    s = text_steer.settings()
    if not s["enabled"]:
        return _unconfigured("text_steer", "text_steer.enabled = true",
                             "text_steer is disabled in iris.yml (text_steer.enabled)")
    url = f"http://{s['host']}:{s['port']}{route}"
    return await _relay(url, request, label="text-steer", timeout=900,
                        default_ctype="application/json")


@app.post("/percept/text-encode", tags=["percept"],
          summary="Hidden states of the study text model at chosen layers, mean-pooled per prompt")
async def percept_text_encode(request: Request):
    """Relayed verbatim to iris/text_steer.py's POST /text-encode. JSON body
    {"prompts": [...], "taps": [layer, ...], "pool": "mean"}. Answers `tapLayers`,
    `vectorsByTap` (per tap, one L2-normalised vector per prompt as little-endian
    float16 base64), `dim`, `n`, `model`, `queued_seconds`, `elapsed_seconds`."""
    return await _text_steer("/text-encode", request)


@app.post("/percept/text-generate-steered", tags=["percept"],
          summary="Greedy text from the study text model, optionally steered at chosen layers")
async def percept_text_generate_steered(request: Request):
    """Relayed verbatim to iris/text_steer.py's POST /text-generate-steered. JSON body
    {"prompt", "system", "maxTokens", "eta", "vectorMapJson"}. eta 0 or no vectors
    gives the plain text. Answers `text`, `model`, `eta`, `taps`, `tokens`,
    `queued_seconds`, `elapsed_seconds`."""
    return await _text_steer("/text-generate-steered", request)


async def _apple_vision(route: str, request: Request):
    """Relay a multipart body verbatim to iris/apple_vision.py at apple_vision.url and
    return its answer unchanged; disabled or unreachable → 503 backend_down. Every
    answer carries `model`, `revision` (Apple's request revision), `os_version`,
    `provider`, `image_width`, `image_height` and `elapsed_seconds`."""
    from . import apple_vision
    s = apple_vision.settings()
    if not s["enabled"]:
        return _unconfigured("apple_vision", "apple_vision.enabled = true",
                             "apple-vision is disabled in iris.yml (apple_vision.enabled)")
    url = f"http://{s['host']}:{s['port']}/{route}"
    return await _relay(url, request, label="apple-vision", timeout=120, default_ctype="", stream=True)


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
        return _unconfigured("gliner", "gliner.enabled = true",
                             "gliner is disabled in iris.yml (gliner.enabled)")
    url = f"http://{s['host']}:{s['port']}/classify"
    return await _relay(url, request, label="gliner", timeout=600, default_ctype="application/json")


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
        return _unconfigured("gliner", "gliner.enabled = true",
                             "gliner is disabled in iris.yml (gliner.enabled)")
    url = f"http://{s['host']}:{s['port']}/extract"
    return await _relay(url, request, label="gliner", timeout=600, default_ctype="application/json")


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
        return _unconfigured("face", "face.enabled = true and face.url",
                             "face is disabled in iris.yml (face.enabled, face.url)")
    url = str(s["url"]).rstrip("/") + "/face"
    return await _relay(url, request, label="face server", timeout=float(s.get("timeout_s", 60)),
                        default_ctype="application/octet-stream")


@app.post("/percept/dino", tags=["percept"],
          summary="DINOv3 ViT-H+/16 image vector, 2560 floats, standard dinov3-vith16plus-s512-clsmean (the dino server at dino.url)",
          openapi_extra=_node_form({
              "image": _IMAGE_FIELD,
              "patches": {"type": "boolean", "description": "also return one raw 1280-float vector "
                          "per 16x16 patch, row by row, with `grid` = [rows, cols]; default false"}}, ["image"]))
async def percept_dino(request: Request):
    """Relayed verbatim to the dino server's own POST /embed (deploy/dino/app.py), at the
    one address in iris.yml `dino.url`. Vector recipe: short side 512,
    aspect kept, long side at most 1024, sides rounded to multiples of 16, never cropped;
    vector = concat(L2(CLS), L2(mean of patch tokens)) / sqrt(2). NOT in /percept/embed's
    space, so keep it in an index of its own, keyed on `model`. Its answer is forwarded
    unchanged; unreachable → 503 backend_down."""
    s = config.get("dino", default=None)
    if not isinstance(s, dict) or not s.get("enabled") or not s.get("url"):
        return _unconfigured("dino", "dino.enabled = true and dino.url",
                             "dino is disabled in iris.yml (dino.enabled, dino.url)")
    url = str(s["url"]).rstrip("/") + "/embed"
    return await _relay(url, request, label="dino server", timeout=float(s.get("timeout_s", 60)),
                        default_ctype="application/octet-stream")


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
    if percept.spec() is None:
        return {"enabled": False, "vlm": vlm_info}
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


_vlm_pool = None


def _vlm_executor():
    """Threads for /percept/vlm only. A caption can wait a long time on the local
    server's queue, and each waiting caption holds a thread. On the loop's shared
    default pool those threads were the same ones the nodes-mode /percept/* routes
    use, so a slow caption server could stall segment, embed, pose and depth. Sized
    by vlm.relay_threads; captions beyond that wait here for a thread, in order."""
    global _vlm_pool
    if _vlm_pool is None:
        from concurrent.futures import ThreadPoolExecutor
        n = int(config.get("vlm", "relay_threads", default=64) or 64)
        _vlm_pool = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="iris-vlm")
    return _vlm_pool


@app.post("/percept/vlm", tags=["percept"],
          summary="Forward a chat-completions request to Bonsai 2 27B (Mac first, then Salad) unchanged",
          openapi_extra={"requestBody": {"required": True, "content": {"application/json": {
              "schema": {"type": "object"}, "example": _VLM_EXAMPLE}}}})
async def percept_vlm(request: Request):
    """POST the OpenAI-style chat-completions body the provider should receive (see the example).
    Tries the Mac's own Bonsai server, then ready Salad Bonsai nodes (tag:vlm). Request and
    response are standard OpenAI chat-completions, byte for byte, with NOTHING added in
    either direction: a caller cannot tell a relay was in the path, so clients work
    the same with or without one. Which backend answered is on
    /percept/health, not on the answer. 503 backend_down only when no backend can be
    reached."""
    from . import phala, vlm
    body = await request.body()
    try:
        status, content, ctype, hdrs = await asyncio.get_running_loop().run_in_executor(
            _vlm_executor(), vlm.forward, body)
    except (vlm.VLMUnavailableError, phala.PhalaError) as e:
        unavail = "phala" if isinstance(e, phala.PhalaError) else "vlm"
        reason = getattr(e, "reason", "backend_down")
        if vlm.spec() is None and vlm.local_spec() is None and phala.spec() is None:
            import json
            r = _unconfigured("vlm", "vlm.local.enabled, vlm.enabled or phala.enabled",
                              "no caption backend is configured (vlm.local, vlm, phala)")
            return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                                content=json.loads(r.body) | {"unavailable": "vlm"})
        return JSONResponse(status_code=503, headers={"Retry-After": "10"},
                            content={"unavailable": unavail, "reason": reason, "scope": "fleet",
                                     "detail": str(e)[:300]})
    resp = Response(content=content, status_code=status, media_type=ctype)
    for k, v in hdrs.items():
        resp.headers[k] = v
    return resp


# ── /gen: generation servers that queue their own work (video), through Arke ────
# One address on Iris for clip rendering, shaped like the image route. Arke keeps the
# table of servers and picks one (arke/gen.py holds the whole contract); this is a
# relay and nothing else. The request reaches Arke as it arrived and the answer comes
# back as Arke gave it, including X-Arke-Server, which names the server a `pick`
# request landed on.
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
        r = httpx.get(base, headers=service_token.headers(gate.mode()),
                      timeout=httpx.Timeout(connect=0.5, read=0.5, write=0.5, pool=0.5))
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
    # The caller's Authorization header goes on to Arke, which checks it again.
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
    refusal = await _refuse_local_path(request)
    if refusal is not None:
        return refusal
    body = await request.body()
    headers = {k: v for k, v in request.headers.items()
               if k.lower() not in _HOP_BY_HOP and k.lower() != "authorization"}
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
    pid = proc.listener_pid(port)
    if pid is not None:
        print(f"  iris.boot: irisd already listening on :{port} (pid {pid})", file=sys.stderr)
        return
    child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    proc.write_pid("irisd", child.pid)
    print(f"  iris.boot: irisd not listening on :{port} — spawned `{' '.join(cmd)}` "
          f"(log: {_mlx._log_path()})", file=sys.stderr)


def _warm_rosters() -> None:
    from . import percept, vlm
    for name, mod in (("vlm", vlm), ("percept", percept)):
        try:
            if mod.spec() is not None:
                mod.refresh(force=True)
        except Exception as ex:                       # noqa: BLE001
            print(f"  iris.boot: {name} roster warm skipped ({type(ex).__name__}: {str(ex)[:120]})",
                  file=sys.stderr)


def _housekeeping_loop() -> None:
    """Once a minute: keep every sidecar's log under the size cap."""
    while True:
        time.sleep(60)
        try:
            sidecars.cap_logs()
        except Exception as ex:                          # noqa: BLE001 — never dies
            print(f"  iris.housekeeping: log cap failed ({type(ex).__name__}: {str(ex)[:120]})",
                  file=sys.stderr)


@app.on_event("startup")
def _boot():
    """Arke first (renders need it now), irisd second (gazes can wait for it), then
    the recipe warm so a bare {prompt} render fills from the forge's own defaults.
    Every step best-effort — the door serves the moment it binds. Then the alarm
    thread watches both siblings for the life of the door — and only shouts."""
    threading.Thread(target=_alarm_loop, name="iris-alarm", daemon=True).start()
    telemetry.start()                         # sidecar states for /iris/health, every 10 s
    threading.Thread(target=_housekeeping_loop, name="iris-housekeeping", daemon=True).start()
    # Learn the Salad rosters now, not on the first request: a burst arriving right after
    # a restart otherwise finds them empty and all of it lands on the local server.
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
    for sc in sidecars.SIDECARS:
        try:
            sidecars.ensure(sc)
        except Exception as ex:
            print(f"  iris.boot: {sc.label} ensure skipped ({type(ex).__name__}: {str(ex)[:120]})",
                  file=sys.stderr)
    try:
        telemetry.poll_now()                  # /iris/health has a reading from the first request on
    except Exception as ex:
        print(f"  iris.boot: first sidecar poll skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)
    try:
        from . import neoforge_proxy
        neoforge_proxy.refresh_recipes(force=True)
    except Exception as ex:
        print(f"  iris.boot: recipe warm skipped ({type(ex).__name__}: {str(ex)[:120]})",
              file=sys.stderr)


# ── lifecycle: iris start | stop | restart | status — the whole rig ─────────────
_DOOR_MARKERS = ("iris.door", "bin/iris")     # what the door's command line contains


def _door_log_path() -> str:
    """server.log_file; config fills in <state>/logs/iris.log when it is empty."""
    import os
    from . import paths
    return os.path.expanduser(str(config.get("server", "log_file") or paths.log_file("iris")))


def _stop_port(port: int, label: str, drain_s: int, *, daemon: str | None = None,
               markers: tuple[str, ...] = ()) -> bool:
    """One stop rule for the whole rig; see proc.stop_port. `daemon` names the pid
    file to use; the pid in it is confirmed before it is signalled."""
    return proc.stop_port(port, label, drain_s, daemon=daemon, markers=markers)


def _stop(*, door_only: bool = False) -> bool:
    """Door, then irisd, then Arke — the reverse of how they come up. The door goes
    first so no new render is accepted while the perimeter drains behind it.
    `door_only` (--door-only): bounce the router and leave the loaded models and
    the live perimeter standing — a door-code change should not cost a minute of
    MLX reload or a drain of in-flight renders."""
    # The door holds nothing: its in-flight requests are relays, and a relay to a
    # dying node can sit on a long read timeout. 5 s, then SIGKILL; the caller retries
    # the one request that died.
    ok = _stop_port(_door_port(), "iris", 5, daemon="iris", markers=_DOOR_MARKERS)
    if door_only:
        print("iris: --door-only — the sidecars, irisd and arke left running")
        return ok
    for sc in reversed(sidecars.SIDECARS):
        port = sc.port()
        if port is not None and not sc.remote():          # another machine's, not ours
            ok = _stop_port(port, sc.stop_label(), sc.drain_s, daemon=sc.daemon,
                            markers=sc.markers()) and ok
    if _irisd_cmd() is not None:
        ok = _stop_port(_mlx_port(), "irisd", 150, daemon="irisd",
                        markers=("irisd", "iris.server")) and ok
    else:
        print("iris: mlx.managed is false — irisd left running")
    managed = _mlx._managed_arke()
    if managed:
        # A SIGTERM'd Arke keeps answering /health while it drains, so the boot after
        # a `restart` would see "already up" and skip the spawn. Wait for the process.
        ok = _stop_port(managed[1], "arke", 150, daemon="arke", markers=("arke",)) and ok
    return ok


class _LogOnly:
    """stdout/stderr for a detached door: everything goes to the log file and nowhere
    else. (A foreground door uses a tee, so the terminal still shows it.)"""

    def __init__(self, stream, logfile):
        self._stream, self._log = stream, logfile

    def write(self, data):
        self._log.write(data)
        return len(data)

    def flush(self):
        self._log.flush()

    def isatty(self):
        return False

    def fileno(self):
        return self._stream.fileno()


def _old_state_notes() -> None:
    """Say once, at start, which files from the older layout are no longer written."""
    import os
    old_logs = os.path.expanduser("~/.local/state/iris")
    old_mem = os.path.expanduser("~/.config/iris/memlog.csv")
    new_mem = str(config.get("memlog", "path") or "")
    if os.path.isdir(old_logs) and os.path.dirname(_door_log_path()) != old_logs:
        print(f"  iris.boot: logs are now in {os.path.dirname(_door_log_path())}; the files in "
              f"{old_logs} are no longer written and can be deleted", file=sys.stderr)
    if os.path.isfile(old_mem) and os.path.expanduser(new_mem) != old_mem:
        print(f"  iris.boot: the memory CSV is now {new_mem}; {old_mem} is no longer written "
              f"(move it there to keep one file)", file=sys.stderr)


def _serve() -> None:
    """Run the door in this process until it is stopped (`iris daemon run`). With
    IRIS_DETACHED set (by `iris daemon start`) output goes to the log file only."""
    import atexit
    import os
    import uvicorn
    host = config.get("server", "host") or "127.0.0.1"
    port = _door_port()
    pid = proc.listener_pid(port)
    if pid is not None:
        print(f"iris: already running on :{port} (pid {pid}) — use `iris daemon restart`",
              file=sys.stderr)
        raise SystemExit(1)
    # Install the log BEFORE uvicorn configures logging: its handler binds whatever
    # sys.stderr is when it is built, so this is what captures the access log too.
    log_path = _door_log_path()
    max_mb = float(config.get("server", "log_max_mb") or 50)
    keep = int(config.get("server", "log_keep") if config.get("server", "log_keep") is not None else 1)
    detached = bool(os.environ.get("IRIS_DETACHED"))
    try:
        lf = _mlx._LogFile(log_path, int(max_mb * 1024 * 1024), keep)
        wrap = _LogOnly if detached else _mlx._Tee
        sys.stdout = wrap(sys.stdout, lf)
        sys.stderr = wrap(sys.stderr, lf)
        import datetime as _dt
        print(f"=== iris (door) start {_dt.datetime.now(_dt.timezone.utc).isoformat()} "
              f"pid {os.getpid()} → {log_path}")
    except OSError as e:
        print(f"iris: WARNING — cannot open log {log_path} ({e}); console only",
              file=sys.stderr)
    me = os.getpid()
    proc.write_pid("iris", me)
    atexit.register(proc.remove_pid, "iris", me)
    _old_state_notes()
    print(f"Iris door serving on http://{host}:{port} → irisd {_mlx_base()}  "
          f"(config: {config.source()})")
    uvicorn.run(app, host=host, port=port, timeout_graceful_shutdown=5)


def _health_url() -> str:
    host = str(config.get("server", "host") or "127.0.0.1")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{_door_port()}/iris/health"


def _iris_health(timeout: float = 2.0) -> dict | None:
    """GET /iris/health on the running door: the body when it answers 200, else None."""
    import json
    import urllib.request
    try:
        with urllib.request.urlopen(_health_url(), timeout=timeout) as r:
            return json.load(r) if r.status == 200 else None
    except Exception:                                    # noqa: BLE001 — down is an answer
        return None


def _door_cmd() -> list[str]:
    """How to run this door in the foreground from another process: the `iris` script
    beside our own interpreter (same venv), else the module."""
    sibling = Path(sys.executable).parent / "iris"
    if sibling.exists():
        return [str(sibling), "daemon", "run"]
    return [sys.executable, "-m", "iris.door", "daemon", "run"]


def _start() -> int:
    """`iris daemon start`: run the door detached, wait until GET /iris/health answers
    200, return 0. Returns 1 with the end of the log when the door exits first or does
    not answer within server.start_timeout_s. Already running and answering is 0."""
    import os
    import subprocess
    port = _door_port()
    pid = proc.listener_pid(port)
    if pid is not None:
        if _iris_health() is not None:
            print(f"iris: already running on :{port} (pid {pid})")
            return 0
        print(f"iris: :{port} is held by pid {pid}, which does not answer /iris/health — "
              f"use `iris daemon restart`", file=sys.stderr)
        return 1
    log_path = _door_log_path()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    # The child's raw stdout and stderr are the log file itself, so anything it prints
    # before its own log is open (an import error) is still recorded.
    with open(log_path, "ab") as lf:
        child = subprocess.Popen(_door_cmd(), stdout=lf, stderr=lf, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=os.environ | {"IRIS_DETACHED": "1"})
    timeout = float(config.get("server", "start_timeout_s", default=90) or 90)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        code = child.poll()
        if code is not None:
            print(f"iris: the door exited with code {code} before it answered. "
                  f"Last lines of {log_path}:\n{proc.tail(log_path)}", file=sys.stderr)
            return 1
        if _iris_health(timeout=1.0) is not None:
            print(f"iris: door up on :{port} (pid {child.pid}), log {log_path}")
            return 0
        time.sleep(0.25)
    print(f"iris: the door (pid {child.pid}) did not answer {_health_url()} within "
          f"{timeout:g}s; it is still running. Last lines of {log_path}:\n{proc.tail(log_path)}",
          file=sys.stderr)
    return 1


def _status(as_json: bool = False) -> None:
    """`iris daemon status`: the door, irisd, Arke and each enabled sidecar, one line
    each with its log. Everything comes from GET /iris/health, so it says what that
    route says. Exit 0 when the door is ok, 1 otherwise. --json prints the body."""
    import json
    from . import paths
    port = _door_port()
    h = _iris_health(timeout=5.0)
    if as_json:
        if h is None:
            print(json.dumps({"ok": False, "service": "iris", "port": port, "down": ["iris"]}))
            raise SystemExit(1)
        print(json.dumps(h, indent=2))
        raise SystemExit(0 if h.get("ok") else 1)
    pid = proc.find_daemon("iris", port, _DOOR_MARKERS)
    if h is None:
        if pid is None:
            print(f"iris: DOWN — nothing listening on :{port}   log {_door_log_path()}")
        else:
            print(f"iris: door pid {pid} on :{port} does not answer /iris/health   "
                  f"log {_door_log_path()}", file=sys.stderr)
        raise SystemExit(1)
    for line in _status_lines(h, pid):
        print(line)
    raise SystemExit(0 if h.get("ok") else 1)


def _status_lines(h: dict, pid: int | None) -> list[str]:
    """The text of `iris status`, from one /iris/health body."""
    from . import paths
    side = h.get("sidecars") or {}
    verdict = "ok" if h.get("ok") else "NOT OK — down: " + ", ".join(h.get("down") or ["?"])
    lines = [f"iris: door UP on :{h.get('port')} (pid {pid or '?'}) — {verdict}   "
             f"auth {h.get('authMode')}   log {_door_log_path()}"]

    def row(name: str, state: str, where: str, log: str) -> str:
        return f"  {name:<13} {state:<34} {where:<24} log {log}"

    irisd = side.get("irisd") or {}
    ready = h.get("ready") or {}
    models = ", ".join(f"{k}={'up' if v else '...'}" for k, v in ready.items())
    if irisd.get("up") is not True:
        state = "DOWN"
    elif irisd.get("busy"):
        state = "up, busy (in a gaze)"
    elif h.get("local_models_load_at_boot") is False:
        state = "up, models off (local_models_load_at_boot false)"
    elif ready and all(ready.values()):
        state = "up, models ready"
    else:
        state = f"up, models loading [{models}]"
    lines.append(row("irisd", state, str(irisd.get("url") or ""), _mlx._log_path()))

    managed = _mlx._managed_arke()
    if managed:
        state = "DOWN" if "arke" in (h.get("down") or []) else (
            "up" if _mlx._arke_healthy(managed[0]) else "DOWN")
        lines.append(row("arke", state, managed[0], str(paths.log_file("arke"))))
    else:
        lines.append(row("arke", "not managed by iris",
                         str(config.get("render", "url", default="") or ""), "(its own)"))

    logs = {sc.name: sidecars.log_path(sc) for sc in sidecars.SIDECARS if sc.probed}
    for name, s in side.items():
        if name == "irisd" or not s.get("enabled"):
            continue
        if s.get("up") is True:
            state = "up, busy" if s.get("busy") else "up"
        elif s.get("loading"):
            state = "loading"
        else:
            state = "DOWN" + (f" ({s['error']})" if s.get("error") else "")
        lines.append(row(name, state, str(s.get("url") or ""), logs.get(name, "(remote)")))
    return lines


# ── controls: what a person can switch (see controls.py for an entry) ────────────
# A restart that a control asked for: when, and the pid that was listening then. It
# is over once another pid listens and reports the models it should hold.
_restart: dict | None = None
_RESTART_GIVE_UP_S = 600.0


def _begin_irisd_restart() -> None:
    """Run `irisd restart` detached: it stops the listener once its call in hand is
    done, then serves again. The door does not wait for it."""
    global _restart
    import subprocess
    cmd = _irisd_cmd()
    if cmd is None or cmd[-1] != "start":
        raise controls.Refused(409, "unavailable",
                               "the model process's start command does not end in `start`, "
                               "so Iris cannot derive its restart command")
    child = subprocess.Popen([*cmd[:-1], "restart"], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             start_new_session=True)
    proc.write_pid("irisd", child.pid)
    _restart = {"at": time.time(), "old": proc.listener_pid(_mlx_port())}
    print(f"  iris.controls: model process restart asked (was pid {_restart['old']}, "
          f"restarter pid {child.pid})", file=sys.stderr)


def _restart_progress(up: bool, ready: dict) -> dict | None:
    """How a restart that was asked stands, or None when none is under way."""
    global _restart
    if _restart is None:
        return None
    now = proc.listener_pid(_mlx_port())
    waited = time.time() - _restart["at"]
    loaded = _irisd_load_at_boot() is False or (ready and all(ready.values()))
    if now is not None and now != _restart["old"] and up and loaded:
        _restart = None
        return None
    if waited > _RESTART_GIVE_UP_S:
        return {"state": "failed",
                "detail": f"asked {waited:.0f} s ago and the model process is not back with "
                          f"its models; see {_mlx._log_path()}"}
    if now is not None and now == _restart["old"]:
        step = "waiting for the call in hand to finish"
    elif now is None:
        step = "stopped; starting again"
    else:
        step = "started; loading models [" + ", ".join(
            f"{k}={'up' if v else '...'}" for k, v in ready.items()) + "]"
    return {"state": "changing", "detail": f"{step} ({waited:.0f} s)"}


def _irisd_view() -> dict:
    """The model process as the controls see it."""
    up, ready = _irisd_cached(telemetry.sidecars())
    return {"managed": _irisd_cmd() is not None, "up": up, "ready": ready,
            "load_at_boot": _irisd_load_at_boot(),
            "restart": _restart_progress(up, ready), "begin_restart": _begin_irisd_restart}


@app.get("/iris/controls", tags=["controls"],
         summary="Everything a person can switch in Iris, and how each stands")
def list_controls(request: Request) -> dict:
    """Each entry says whether this caller may change it."""
    try:
        _check_change(request.headers.get("authorization"))
        can, reason = True, None
    except auth.Denial as denial:
        can, reason = False, denial.reason
    return {"service": "iris", "controls": controls.entries(can, reason, _irisd_view())}


@app.post("/iris/controls/{control_id}", tags=["controls"],
          summary="Change one control, or put it back to what the config files say")
async def change_control(control_id: str, request: Request) -> JSONResponse:
    """Body {"value": ..., "version": "..."} or {"reset": true}. Answers the updated
    entry: 200, or 202 while the change is not in effect yet. A refusal is
    {"error", "detail"}; a version that is no longer current is 409."""
    import json
    try:
        body = json.loads(await request.body() or b"{}")
    except ValueError:
        body = None
    try:
        entry = controls.change(control_id, body, _irisd_view)
    except controls.Refused as refused:
        return JSONResponse(status_code=refused.status, content=refused.body())
    return JSONResponse(status_code=202 if entry["state"] == "changing" else 200, content=entry)


# One handler, seven methods. A multi-method api_route gives every method the same
# operation id, and OpenAPI requires them to be unique. Registering per method is
# the only way FastAPI lets each one carry its own id. Still registered LAST, so every
# explicit route above wins.
for _m in ("GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"):
    app.add_api_route("/{path:path}", _forward, methods=[_m],
                      operation_id=f"forward_{_m.lower()}", include_in_schema=False)


_USAGE = """usage: iris daemon run                         run the door in this terminal
       iris daemon start                       run it detached; returns when /iris/health answers
       iris daemon stop [--door-only]          stop the door, the sidecars, irisd and a managed Arke
       iris daemon restart [--door-only]       stop, then start detached
       iris daemon status [--json]             what is up; --json prints GET /iris/health
       iris controls [--json]                  what can be switched, and how each stands
       iris set <id> <value>                   change one control (on/off for a toggle)
       iris set <id> --default                 put it back to what the config files say
       iris config show [--json]               the config in effect and which file set what
       iris config check [--json]              problems in the config (exit 1 on an error)

`iris start|stop|restart|status` are the same as `iris daemon ...`.
--door-only stops or restarts the door alone and leaves the models and Arke running.
The models alone: irisd start | stop | restart | status.
`controls` and `set` talk to the running door. They send the token in --token or
$SUBTEXTURE_TOKEN; with neither, they ask `git lex identity token --owner` for the
machine owner's, which git-lex gives to a person at a terminal and refuses inside an
agent's session. `set` needs the machine owner's token on an enforced machine."""


def _own_token(change: bool) -> str | None:
    """A token for a command that was given none: the machine owner's from git-lex,
    and for a read, this session's own when that is refused. None when git-lex is
    not installed or gives neither; the request then goes without a token."""
    import subprocess
    for extra in (["--owner"],) if change else (["--owner"], []):
        try:
            r = subprocess.run(["git", "lex", "identity", "token", *extra], capture_output=True,
                               text=True, timeout=15, stdin=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            return None
        token = r.stdout.strip()
        if r.returncode == 0 and token and len(token.split()) == 1:
            return token
    return None


def _call(method: str, route: str, body: dict | None, token: str | None) -> tuple[int, object]:
    """One request to the running door: (status, decoded JSON body). Status 0 when
    nothing answers."""
    import json
    import os
    token = token or os.environ.get("SUBTEXTURE_TOKEN") or _own_token(method != "GET")
    headers = {"Authorization": "Bearer " + token} if token else {}
    try:
        r = httpx.request(method, f"http://127.0.0.1:{_door_port()}{route}", json=body,
                          headers=headers, timeout=30)
    except httpx.HTTPError:
        return 0, None
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, None


def _control_line(e: dict) -> str:
    def shown(v) -> str:
        return "on" if v is True else "off" if v is False else str(v or "none")
    value = shown(e["value"]) + (f" -> {shown(e['target'])}" if e["state"] == "changing" else "")
    line = f"{e['id']:<28} {value:<16} {e['state']:<12} {e['detail']}"
    if e.get("options"):
        names = [str(o["value"]) + (" (unavailable)" if o.get("disabled") else "")
                 for o in e["options"]]
        line += f"\n{'':<28} choices: {', '.join(names)}"
    if not e["canChange"]:
        line += f"\n{'':<28} you cannot change this: {e['cannotChangeReason']}"
    return line


def _controls(as_json: bool, token: str | None) -> int:
    """`iris controls`: print the running door's controls. Exit 0, 3 when the door
    is not running, 1 when the list was refused."""
    import json
    status, doc = _call("GET", "/iris/controls", None, token)
    if status != 200 or not isinstance(doc, dict):
        print("iris: not running" if status == 0
              else f"iris: the controls list was refused ({status}): {doc}", file=sys.stderr)
        return 3 if status == 0 else 1
    if as_json:
        print(json.dumps(doc))
    else:
        print(f"{'control':<28} {'value':<16} {'state':<12} detail")
        for e in doc["controls"]:
            print(_control_line(e))
    return 0


def _set_control(control_id: str, value: str | None, reset: bool, token: str | None) -> int:
    """`iris set`: change one control on the running door and print how it stands."""
    typed = {"on": True, "true": True, "off": False, "false": False}.get((value or "").lower(), value)
    status, doc = _call("POST", "/iris/controls/" + control_id,
                        {"reset": True} if reset else {"value": typed}, token)
    if status == 0:
        print("iris: not running", file=sys.stderr)
        return 3
    if status not in (200, 202) or not isinstance(doc, dict):
        why = (doc.get("detail") or doc.get("error")) if isinstance(doc, dict) else doc
        print(f"iris: not changed ({status}): {why}", file=sys.stderr)
        return 1
    print(_control_line(doc))
    return 0


def main() -> None:
    """The `iris` command: the lifecycle of the whole rig (see _USAGE)."""
    args = sys.argv[1:]
    if args[:1] == ["config"]:
        from . import configcheck
        flags = set(args[2:])
        if args[1:2] in (["show"], ["check"]) and flags <= {"--json"}:
            fn = configcheck.show_command if args[1] == "show" else configcheck.check_command
            raise SystemExit(fn("--json" in flags))
        print(_USAGE, file=sys.stderr)
        raise SystemExit(2)
    if args[:1] in (["controls"], ["set"]):
        token = None
        if "--token" in args[:-1]:
            i = args.index("--token")
            token, args = args[i + 1], args[:i] + args[i + 2:]
        flags = {a for a in args[1:] if a.startswith("--")}
        rest = [a for a in args[1:] if not a.startswith("--")]
        if args[0] == "controls" and not rest and flags <= {"--json"}:
            raise SystemExit(_controls("--json" in flags, token))
        if args[0] == "set" and flags <= {"--default"} and len(rest) == (1 if flags else 2):
            raise SystemExit(_set_control(rest[0], None if flags else rest[1], bool(flags), token))
        print(_USAGE, file=sys.stderr)
        raise SystemExit(2)
    door_only = "--door-only" in args
    as_json = "--json" in args
    args = [a for a in args if a not in ("--door-only", "--json")]
    if args[:1] == ["daemon"]:
        args = args[1:]
    verb = args[0] if len(args) == 1 else None
    if verb == "run" and not (door_only or as_json):
        _serve()
    elif verb == "start" and not (door_only or as_json):
        raise SystemExit(_start())
    elif verb == "stop" and not as_json:
        raise SystemExit(0 if _stop(door_only=door_only) else 1)
    elif verb == "restart" and not as_json:
        if not _stop(door_only=door_only):
            raise SystemExit(1)
        raise SystemExit(_start())
    elif verb == "status" and not door_only:
        _status(as_json=as_json)
    else:
        print(_USAGE, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
