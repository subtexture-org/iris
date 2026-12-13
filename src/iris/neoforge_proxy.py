"""neoforge_proxy: the one interface Iris uses to talk to the render server (sdapi).

EVERY call from Iris to the render server goes through this module: render, img2img,
upscale, and every read (options, sd-models, loras). Nothing else in the codebase may
open a socket to it.

WHY ONE DOOR
    The admission guard, the URL resolution and the request log all live here. A call
    that reached the render server some other way would skip all three, and a guard
    that can be bypassed hides the breach: a second GPU job landing beside a render
    can run the render server out of memory while everyone believes the guard covers
    it. With one module there is no way to write that call. If you need to reach the
    render server and nothing here fits, extend this module.

    GPU work goes through submit_gpu_job() (render, img2img, upscale), which holds the
    admission guard. Reads go through forward(). Both sit on the one urllib call,
    _request().

WHICH SERVER
    Callers do not know which render server Iris points at; that is `render.url` in
    Iris's config, resolved in exactly one place (active_url). The /neoforge/* routes
    mirror the upstream paths so a caller can ask the active server what checkpoints
    and loras it has without knowing where it is.

TRUE PROXY
    Whenever the render server answers, forward() relays its status and body verbatim
    (200, 4xx and 5xx alike). Iris originates a status only when there is no upstream
    response at all (unreachable, refused, timed out): RenderUnavailableError, which
    the app answers as its standard 503.

VISIBILITY
    Each proxied path declares a scope in SCOPES. A path is reachable by a caller on
    another host only if marked "external"; everything else, and anything unlisted, is
    for Iris's own use. This is Iris's access policy and has nothing to do with the
    render server's own `/internal/` path naming.

RENDER = POST AND WAIT
    sdapi txt2img/img2img is synchronous: the POST returns when the image is done, and
    the render server does the queueing among all its callers. Iris POSTs and waits,
    with no progress poll. The wait is bounded by render.read_timeout_secs (default
    900): long enough for a render waiting its turn, short enough that a server which
    accepts the connection and never answers gives the request thread back. On expiry
    the caller gets the same 503 as an unreachable server.
"""
from __future__ import annotations

import http.client as _http_client
import json as _json
import re as _re
import sys
import threading
import time
import urllib.error
import urllib.request

from . import config
from .eye import RenderUnavailableError

# ── proxied paths + their visibility scope ──────────────────────────────────────
# The KEY is the upstream path (also the Iris path suffix: neoforge/<key>).
# "external" → a caller on another host may use it through Iris. "internal" → Iris only.
# INTERNAL IS THE DEFAULT: a path not listed here is treated as internal (see scope()).
SCOPES: dict[str, str] = {
    "internal/ping":               "external",  # is the render server up
    "sdapi/v1/txt2img":            "internal",  # the render POST
    "sdapi/v1/img2img":            "internal",  # the image-to-image render POST
    "sdapi/v1/extra-single-image": "internal",  # upscale (learned, no diffusion); a GPU job, guarded
    "sdapi/v1/sd-models":          "external",  # which checkpoints the active server has
    "sdapi/v1/loras":              "external",  # which loras it has
}

# No usable answer from the upstream: unreachable, timed out, dropped, or not HTTP.
# (URLError, TimeoutError and ConnectionError are all OSError.)
_TRANSIENT = (OSError, _http_client.HTTPException)


def scope(upstream_path: str) -> str:
    """Visibility of a proxied path. UNLISTED → 'internal' (safe default: not exposed
    unless declared). External callers are allowed only for 'external'."""
    return SCOPES.get(upstream_path.strip("/"), "internal")


def active_url() -> str:
    """The render server Iris is pointed at: `render.url`. The one place it is
    resolved. Empty means rendering is off; the door answers 503 before it gets here."""
    return str(config.get("render", "url") or "").strip().rstrip("/")


# ── family-default fill: read the render server's own /options recipe, apply to renders ──
#
# The render server stores a default recipe per model family (set in its UI, e.g.
# "t2i = 8 steps / cfg 1 / Euler / Simple / 1024x1536") in /sdapi/v1/options, but its
# sdapi render path does not apply them: a request that names no steps gets the schema
# defaults (50 steps, cfg 7, 512x512), which are wrong for most current models. So
# Iris reads the loaded family's recipe from /options and puts the caller's request on
# top of it. A caller can send just a prompt and get a correct render; any value a
# caller sends wins.
#
# /options is the only source and it is per server: another server, or another loaded
# checkpoint, has another recipe. The keys read here (`forge_preset`,
# `{family}_{t2i|i2i}_<suffix>`) are Forge-Neo's; on a server without them the fill
# does nothing. Read through a gateway to several servers, /options may be answered by
# a different server than the one the render lands on.
#
# The recipe differs by mode: a txt2img render fills from {family}_t2i_*, an img2img
# render from {family}_i2i_*.

# /options key suffix (per {family}_{mode}_<suffix>) → sdapi render field name.
_RECIPE_FIELD_MAP = {
    "step":       "steps",
    "cfg":        "cfg_scale",
    "dcfg":       "distilled_cfg_scale",   # the UI's "Shift" for distilled/turbo models
    "sampler":    "sampler_name",
    "scheduler":  "scheduler",
    "batch_size": "batch_size",
    "width":      "width",
    "height":     "height",
}

# Cache: {"family": <forge_preset>, "t2i": {sdapi_field: val}, "i2i": {...}}. Read at
# startup and re-read when older than render.recipe_ttl_secs (default 60), so a recipe
# or checkpoint changed on the server is picked up within that time. The server is the
# authority; this is a short-lived copy of it.
_recipe_cache: dict | None = None
_REASON_TOKEN = _re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_recipe_read_at: float = 0.0
_RECIPE_TTL_S = float(config.get("render", "recipe_ttl_secs", default=60) or 60)


def _build_recipe(options: dict, family: str, mode: str) -> dict:
    """Extract one mode's family recipe from a /options blob → {sdapi_field: value}.
    Reads {family}_{mode}_<suffix> for each mapped suffix; skips any that's absent or a
    sentinel-empty (0/'' = "not set on the server" → let the forge/sdapi default hold, do
    NOT force it). Numeric step/dims coerced to int; cfg/dcfg to float; sampler/scheduler
    left as strings."""
    recipe: dict = {}
    for suffix, field in _RECIPE_FIELD_MAP.items():
        key = f"{family}_{mode}_{suffix}"
        if key not in options:
            continue
        val = options[key]
        # 0 / '' in /options means "unset on the server" (e.g. dims before the UI sliders
        # were set) — skip it so we never inject a 0-dim or a blank sampler.
        if val is None or val == "" or (isinstance(val, (int, float)) and val == 0):
            continue
        if field in ("steps", "width", "height", "batch_size"):
            recipe[field] = int(val)
        elif field in ("cfg_scale", "distilled_cfg_scale"):
            recipe[field] = float(val)
        else:
            recipe[field] = val
    return recipe


def refresh_recipes(*, force: bool = False) -> dict | None:
    """Read the active render server's /options and cache the loaded family's t2i + i2i
    recipes. Returns the cache (or None if /options is unreachable — fill then no-ops, the
    render still goes through with whatever the caller sent). Cheap; call at startup and
    when the loaded checkpoint may have changed. `force` re-reads even if cached."""
    global _recipe_cache, _recipe_read_at
    import time as _time
    now = _time.time()
    if _recipe_cache is not None and not force and (now - _recipe_read_at) < _RECIPE_TTL_S:
        return _recipe_cache
    # Whatever happens below, don't re-ask a dead /options on every render: the stale
    # cache (or nothing) stands for one more TTL. Degraded, not broken.
    _recipe_read_at = now
    try:
        status, raw, _ = _request("sdapi/v1/options", method="GET", timeout=8.0)
        if status >= 400:
            print(f"neoforge-recipe: /options HTTP{status} — fill disabled this cycle",
                  file=sys.stderr)
            return _recipe_cache
        options = _json.loads(raw)
        if not isinstance(options, dict):
            raise ValueError("/options is not a JSON object")
        family = options.get("forge_preset")
        if not family:
            print("neoforge-recipe: no forge_preset in /options — fill disabled",
                  file=sys.stderr)
            return _recipe_cache
        fresh = {
            "family": family,
            "checkpoint": options.get("sd_model_checkpoint"),
            "t2i": _build_recipe(options, family, "t2i"),
            "i2i": _build_recipe(options, family, "i2i"),
        }
    except Exception as e:
        # The fill is a convenience: no failure in reading or decoding the recipe may
        # fail the render it was meant to help. The render goes out as the caller sent it.
        print(f"neoforge-recipe: /options unusable ({type(e).__name__}: {str(e)[:120]}) "
              f"— fill disabled this cycle", file=sys.stderr)
        return _recipe_cache
    # Log on first read and on CHANGE only — a line a minute would bury the render log,
    # and the change is the fact worth a receipt ("who set steps to 12, and when").
    if fresh != _recipe_cache:
        print(f"neoforge-recipe: family={family!r} checkpoint={fresh['checkpoint']!r} "
              f"t2i={fresh['t2i']} i2i={fresh['i2i']}"
              + ("" if _recipe_cache is None else "  (CHANGED on the server)"), file=sys.stderr)
    _recipe_cache = fresh
    return _recipe_cache


def apply_family_defaults(payload: dict, *, is_i2i: bool) -> dict:
    """Overlay the caller's render ON TOP of the loaded family's recipe:
    final = {**recipe_base, **caller_provided_keys}. Absence → the family default fills;
    any key the CALLER sent wins (presence is the signal — an explicit 0/`` from the caller
    is respected, since it's in the payload). Picks the t2i or i2i recipe by mode. If the
    recipe cache is empty (/options was unreachable), returns the payload unchanged — the
    render still runs with whatever the caller sent (no worse than today)."""
    try:
        cache = refresh_recipes()
        base = (cache or {}).get("i2i" if is_i2i else "t2i")
    except Exception as e:                      # best-effort: never fail the render
        print(f"neoforge-recipe: fill skipped ({type(e).__name__})", file=sys.stderr)
        return payload
    if not base:
        return payload
    # {**base, **payload}: the caller's keys (whatever they sent, including explicit values)
    # override the family base; base fills only the keys the caller OMITTED entirely.
    return {**base, **payload}


def _request(upstream_path: str, *, method: str = "GET", body: bytes | None = None,
             headers: dict | None = None, timeout: float | None = None
             ) -> tuple[int, bytes, str]:
    """Forward ONE request to {active}/{upstream_path}. Returns (status, body_bytes,
    content_type) whenever NeoForge ANSWERS — any status, verbatim. Raises
    RenderUnavailableError only when there is no upstream response at all.

    `timeout` is the socket timeout for THIS single call: the longest wait for the
    connection and for each read, not a cap on the whole exchange. The liveness ping
    and info reads pass a small one; a render passes render.read_timeout_secs. None
    waits forever.

    THE ONE LOG SITE + THE ONE SOCKET: every request to the render server, from a
    route or in-process, funnels through here (the single urllib call in the package).
    One grep (`neoforge-req`) shows all of it with elapsed time and outcome."""
    import datetime as _dt
    import time as _time

    base = active_url()
    url = base + "/" + upstream_path.strip("/")

    def _log(outcome: str, elapsed: float, detail: str = ""):
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")
        print(f"neoforge-req {ts} {method} {upstream_path.strip('/')} {outcome} "
              f"{elapsed:.2f}s {url}{detail}", file=sys.stderr)

    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    t0 = _time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            _log(f"HTTP{resp.status}", _time.monotonic() - t0)
            return resp.status, payload, resp.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as e:
        # The upstream answered with an error status: relay its exact code and body.
        # Its body goes in the log too. The render server explains every failure
        # there, and a log line that says only "HTTP500" leaves the reason in an
        # exception string the caller may have thrown away.
        ctype = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
        raw = e.read()
        try:
            snippet = raw.decode("utf-8", "replace")[:700].replace("\n", " | ")
        except Exception:
            snippet = f"<{len(raw)} bytes, undecodable>"
        _log(f"HTTP{e.code}", _time.monotonic() - t0, f"\n  forge-said: {snippet}")
        return e.code, raw, ctype
    except _TRANSIENT as e:
        _log(f"FAIL:{type(e).__name__}", _time.monotonic() - t0)
        raise RenderUnavailableError(
            f"render backend unreachable at {base}: {type(e).__name__}: {e}") from e


def forward(upstream_path: str, *, method: str = "GET", body: bytes | None = None,
            headers: dict | None = None, timeout: float | None = 5.0
            ) -> tuple[int, bytes, str]:
    """PUBLIC proxy entrypoint for the routes: forward + relay verbatim. Thin wrapper
    over _request so the route layer stays declarative. The default 5 s socket timeout
    suits the liveness and discovery reads; a render goes through submit_render."""
    return _request(upstream_path, method=method, body=body, headers=headers, timeout=timeout)


# ── the render call: POST and wait for the image ─────────────────────────────────

# ADMISSION CONTROL: a semaphore sized `render.max_in_flight` (default 1) caps how many
# GPU jobs Iris holds in flight. A job arriving with every slot claimed is refused at
# once (RenderUnavailableError → 503 reason=admission) and the caller retries; Iris
# never queues, the queue belongs to the callers and the render servers.
#
# One render server runs one job at a time, so 1 is right when render.url is a single
# server. When it is a gateway to several, the gateway keeps one job per server and
# this number is how many it has behind it.
_RENDER_MAX_IN_FLIGHT = int(config.get("render", "max_in_flight", default=1))
_render_in_flight = threading.BoundedSemaphore(_RENDER_MAX_IN_FLIGHT)

# Occupancy is tracked alongside the semaphore purely so a REFUSAL can state the
# ceiling (see RenderUnavailableError.admission). The semaphore remains the only
# thing that grants or denies — this counter never gates anything, so it can never
# become a second source of truth about capacity.
_in_flight_n = 0
_in_flight_lock = threading.Lock()

# STALE-SLOT REAPER. A slot is held for as long as the HTTP call behind it, and that
# call has a read timeout, so a slot should never outlive it. Admission must not
# depend on that: if calls do fail to return (a gateway restarted under them, say),
# every slot stays claimed and every render is refused while the render servers sit
# idle. So a claim older than `render.slot_max_age_s` (default 1200, past the render
# read timeout) is released by the next arrival, and the late releaser finds its
# claim gone and does nothing.
_slot_claims: dict[object, float] = {}  # claim token → claimed-at (monotonic)
_slot_local = threading.local()          # .token: this thread's live claim, if any
# (a token, not the thread ident: idents are recycled once a thread exits, and a
#  recycled ident would overwrite a zombie's claim and leak the semaphore count)


def _slot_max_age() -> float:
    return float(config.get("render", "slot_max_age_s", default=1200) or 1200)


def _reap_stale_slots() -> int:
    """Release every claim older than the age cap. Returns how many. Called under
    no lock by acquire_gpu_slot; takes the counter lock itself."""
    global _in_flight_n
    now = time.monotonic()
    cap = _slot_max_age()
    with _in_flight_lock:
        stale = [t for t, at in _slot_claims.items() if now - at > cap]
        for t in stale:
            _slot_claims.pop(t, None)
            _in_flight_n = max(0, _in_flight_n - 1)
    for t in stale:
        try:
            _render_in_flight.release()
        except ValueError:                       # already at the ceiling — nothing to give back
            pass
    if stale:
        print(f"  iris.render: reaped {len(stale)} admission slot(s) held > {cap:.0f}s — "
              f"the call behind each never returned; admitting new renders again",
              file=sys.stderr)
    return len(stale)


def admission_state() -> dict:
    """{max_in_flight, current_in_flight}: what an admission 503 states, so a caller
    that probes for the ceiling learns the whole number from one refusal."""
    with _in_flight_lock:
        return {"max_in_flight": _RENDER_MAX_IN_FLIGHT, "current_in_flight": _in_flight_n}


def acquire_gpu_slot(what: str = "render") -> None:
    """Claim an ADMISSION slot (one of render.max_in_flight). MUST be paired with
    release_gpu_slot() in a finally. Non-blocking: slot busy → RenderUnavailableError
    at once (→ 503 reason=admission; the caller requeues the whole job, no attempt
    burned). This semaphore only caps how many jobs Iris holds in flight in total; one
    job per render server is the gateway's (or the single server's) own rule."""
    global _in_flight_n
    _reap_stale_slots()
    if not _render_in_flight.acquire(blocking=False):
        err = RenderUnavailableError(
            f"admission full — Iris holds {_RENDER_MAX_IN_FLIGHT} render(s) in flight; "
            f"{what} rejected (retry shortly)")
        err.reason = "admission"            # we are full; the fleet is fine
        err.admission = admission_state()   # the ceiling rides in the refusal
        raise err
    token = object()
    with _in_flight_lock:
        _in_flight_n += 1
        _slot_claims[token] = time.monotonic()
    _slot_local.token = token


def release_gpu_slot() -> None:
    """Release the render slot claimed by acquire_gpu_slot(). A claim the reaper
    already released is not released twice."""
    global _in_flight_n
    token = getattr(_slot_local, "token", None)
    _slot_local.token = None
    with _in_flight_lock:
        if token is None or _slot_claims.pop(token, None) is None:
            return                               # reaped as stale; the slot is already free
        _in_flight_n = max(0, _in_flight_n - 1)
    _render_in_flight.release()


# String fields that are settings, not text a caller wrote: logged as they are.
_LOGGABLE_STRINGS = frozenset({"sampler_name", "scheduler", "upscaler_1", "upscaler_2",
                               "hr_upscaler", "hr_scheduler", "hr_sampler_name"})


def loggable(payload: dict) -> dict:
    """What of an outbound payload may go in the log: numbers, booleans and the setting
    names above as they are, everything else as its type and size. The prompt and any
    other text or image a caller sent never reach the log."""
    out: dict = {}
    for k, v in payload.items():
        if v is None or isinstance(v, (bool, int, float)):
            out[k] = v
        elif isinstance(v, str):
            out[k] = v if k in _LOGGABLE_STRINGS and len(v) <= 64 else f"<str {len(v)} chars>"
        elif isinstance(v, (list, tuple)):
            out[k] = f"<list {len(v)}>"
        elif isinstance(v, dict):
            out[k] = f"<object {len(v)} keys>"
        else:
            out[k] = f"<{type(v).__name__}>"
    return out


def submit_gpu_job(endpoint: str, payload: dict, *, what: str = "render",
                   timeout: float | None = None) -> dict:
    """THE ONE FUNNEL for every GPU-bound forge call — render, img2img, upscale.
    POST the request, WAIT for the finished result, return NeoForge's parsed JSON body.

    The admission guard lives in exactly ONE place and cannot be bypassed: every
    GPU-bound forge call goes through here, so forgetting the guard is not a mistake
    the code can express.

    NeoForge's sdapi is synchronous: the POST returns when the job is done. It runs on
    the calling thread, so call this from a worker thread (a sync route), never from
    the event loop.

    Slot busy → RenderUnavailableError at once (→ 503 reason=admission; the caller
    requeues the whole job, no attempt burned).

    `timeout`: socket timeout for the POST (see _request). Renders pass
    render.read_timeout_secs, upscale render.upscale_timeout_secs. An expiry is a
    RenderUnavailableError like any other unreachable backend.
    """
    acquire_gpu_slot(what)
    try:
        body_bytes = _json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}

        # Log what went on the wire after the recipe fill, settings only (see loggable).
        print(f"neoforge-send {what} {endpoint.strip('/')} "
              f"payload={_json.dumps(loggable(payload), sort_keys=True)}", file=sys.stderr)

        status, raw, _ = _request(endpoint, method="POST", body=body_bytes,
                                   headers=headers, timeout=timeout)
        if status >= 500:
            err = RenderUnavailableError(
                f"forge {what} backend {status} at {active_url()}: "
                f"{raw.decode('utf-8', 'replace')[:200]}")
            # The gateway states why it refused; relay its word verbatim rather than
            # calling a busy but healthy fleet "down". Any short lowercase token
            # passes, not an allowlist: a caller parks a job on a reason it does not
            # know and retries only on the ones it does, so squashing an unknown
            # reason into backend_down would make an impossible job look like an
            # outage. Absent or malformed → backend_down, the conservative reading.
            try:
                upstream = _json.loads(raw)
                upstream_reason = upstream.get("reason")
                upstream_scope = upstream.get("scope")
            except Exception:
                upstream_reason = upstream_scope = None
            if isinstance(upstream_reason, str) and _REASON_TOKEN.match(upstream_reason):
                err.reason = upstream_reason
            # scope: "request" means the job itself cannot run as-is; "fleet" means
            # try again shortly. Only those two values; anything else → fleet.
            if upstream_scope in ("request", "fleet"):
                err.scope = upstream_scope
            raise err
        if status >= 400:
            raise RuntimeError(
                f"forge {what} HTTP {status}: {raw.decode('utf-8', 'replace')[:200]}")
        try:
            result = _json.loads(raw)
            if not isinstance(result, dict):
                raise ValueError("not a JSON object")
        except ValueError as e:
            # a 2xx whose body is not the JSON object sdapi returns: the backend's fault
            raise RenderUnavailableError(
                f"forge {what} at {active_url()} answered {status} with an unreadable "
                f"body ({len(raw)} bytes): {e}") from e
        return result
    finally:
        release_gpu_slot()


def render_read_timeout() -> float | None:
    """render.read_timeout_secs: how long a render waits for the render server to answer.
    Default 900. 0 = no limit."""
    v = config.get("render", "read_timeout_secs", default=900)
    try:
        v = 900.0 if v is None else float(v)
    except (TypeError, ValueError):
        v = 900.0
    return v if v > 0 else None


def submit_render(endpoint: str, payload: dict, *, what: str = "render") -> dict:
    """Render lane: apply the /options family recipe, then go through the ONE GPU funnel
    (submit_gpu_job). The family fill is RENDER-SPECIFIC (steps/cfg/sampler/scheduler/dims
    for txt2img/img2img) and lives HERE, not in the funnel: an upscale must not get
    render defaults injected into its payload. Caller values win over the recipe; i2i vs
    t2i by init_images presence. Does nothing if /options could not be read."""
    is_i2i = bool(payload.get("init_images"))
    payload = apply_family_defaults(payload, is_i2i=is_i2i)
    return submit_gpu_job(endpoint, payload, what=what, timeout=render_read_timeout())
