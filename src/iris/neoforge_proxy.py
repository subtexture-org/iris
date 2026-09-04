"""neoforge_proxy — THE ONE AND ONLY interface Iris uses to talk to NeoForge (sdapi).

⚠️ THIS IS THE SOLE sdapi INTERFACE FOR THE WHOLE SYSTEM (Rob, 2026-07-12). ⚠️
    EVERY call from Iris to the render server — render, img2img, upscale, and every read
    (options/sd-models/loras/…) — goes THROUGH THIS MODULE. There is no second door.
    Nothing else in the codebase may open a socket / POST to the forge (no raw urllib, no
    requests, no `_forge_post`-style per-caller client). This is the structure of the
    system, not one option among several. (Pose is NO LONGER a forge caller — it runs
    LOCAL via RTMW/onnxruntime as of 2026-07-16; the forge DWPose path was removed.)

    WHY it's the only door, and the scar that made it law: pose (/controlnet/detect) used
    to POST raw urllib, bypassing this module AND the one-GPU guard entirely. A pose could
    land a 2nd GPU job on the render box concurrently with a render → OOM (the clxbox
    crash, un-diagnosable for ~2 days precisely BECAUSE we believed a guard covered us
    while a hole let calls around it). A guard you can bypass is a half-wall — worse than
    none, because it hides the breach. The fix is not "patch the hole" but "remove the
    ability to make a second door": all forge traffic funnels here, so forgetting the
    guard / the queue / the URL resolution is no longer a mistake the code can express.
    (Pose has since moved off the forge ENTIRELY — even better than funneling it.)

    THE GPU FUNNEL: every GPU-bound forge call goes through submit_gpu_job() (render/
    img2img/upscale). The one-GPU guard lives INSIDE it — impossible to bypass.
    Reads (GET options/sd-models/loras) go through forward(). Both sit on the ONE urllib
    chokepoint, _request(). If you need to reach the forge and none of these fits, EXTEND
    this module — do NOT open a socket elsewhere.

WHY THIS EXISTS
    Pool and CoPIA don't know WHICH NeoForge instance Iris is pointed at (clxbox
    today; could be crunch/chora; could be one of several Iris manages later). Only
    Iris knows — it's Iris' `render.url` config, not theirs. So every NeoForge sdapi
    call Iris uses gets a matching Iris endpoint under the `neoforge/` prefix that
    mirrors the upstream path and routes to the ACTIVE render server. Iris calls its
    OWN proxy (even for the render POST) rather than reaching a hardcoded host — so the
    "which server" decision lives in exactly ONE place (`active_url` below). That is
    what leaves the door open for dynamic render-server switching with zero call-site
    changes.

TRUE PROXY (Rob, Day 10): relay the upstream status code + body VERBATIM whenever the
    render server answers (200 / 4xx / 5xx alike — NOT remapped). Iris originates a
    status ONLY when there is no upstream response at all (unreachable/refused/crashed)
    → RenderUnavailableError → the app's standard 503 bounce Pool already speaks. No
    interpretation, no added fields, no backpressure. NeoForge works fine when used
    correctly; this layer just standardizes + centralizes the calls to it.

VISIBILITY (internal by default): each proxied path declares a scope in SCOPES. A path
    is reachable by external callers (Pool/CoPIA) ONLY if explicitly marked "external".
    Everything else is internal — Iris' own use (e.g. the render task-poll loop). A new
    proxy route is NOT exposed unless you say so. This is Iris' access policy, distinct
    from NeoForge's own `/internal/` path naming (a coincidence of words, not the gate).

RENDER = ADD-TO-QUEUE + WAIT (Rob, 2026-07-12): NeoForge's sdapi txt2img/img2img is
    SYNCHRONOUS — the POST blocks in the server's global `queue_lock` until the render is
    done, then returns the image. The server does ALL the queueing: it FIFO-round-robins
    Iris against every other caller (other renders AND open UI tabs) through that one lock.
    So Iris just POSTs and waits — it gets the multi-caller fairness for FREE. There is NO
    render timeout (a render WAITING its turn in the FIFO is queued, not stuck) and NO
    progress poll (we don't draw a progress bar; we wait for the image). The old
    force_task_id + `/internal/progress` poll was front-end ceremony (a browser forces an
    id so it can poll its own progress bar) — removed; Iris is not a browser. (A genuine
    "stuck render" guard stays UNBUILT until it actually occurs in real usage.)
"""
from __future__ import annotations

import http.client as _http_client
import json as _json
import sys
import threading
import time
import urllib.error
import urllib.request

from . import config
from .eye import RenderUnavailableError

# ── proxied paths + their visibility scope ──────────────────────────────────────
# The KEY is the upstream NeoForge path (also the Iris path suffix: neoforge/<key>).
# "external" → Pool/CoPIA may call it through Iris. "internal" → Iris-only.
# INTERNAL IS THE DEFAULT: a path not listed here is treated as internal (see scope()).
SCOPES: dict[str, str] = {
    "internal/ping":               "external",  # backend-liveness pre-check for Pool/CoPIA
    "sdapi/v1/txt2img":            "internal",  # the render POST — Iris submits its own tickets
    "sdapi/v1/img2img":            "internal",  # i2i render POST — same
    "sdapi/v1/extra-single-image": "internal",  # upscale (learned, no diffusion) — GPU job, guarded
    "sdapi/v1/sd-models":          "external",  # checkpoint discovery — CoPIA/Pool ask what the active server has
    "sdapi/v1/loras":              "external",  # lora discovery — same (sd_forge_lora extension route, same /sdapi ns)
}

_TRANSIENT = (urllib.error.URLError, TimeoutError,
              _http_client.RemoteDisconnected, _http_client.IncompleteRead,
              ConnectionError)


def scope(upstream_path: str) -> str:
    """Visibility of a proxied path. UNLISTED → 'internal' (safe default: not exposed
    unless declared). External callers are allowed only for 'external'."""
    return SCOPES.get(upstream_path.strip("/"), "internal")


def active_url() -> str:
    """The render server Iris is CURRENTLY pointed at. The ONE resolution point — a
    future live switch (dynamic render-server management) hooks HERE and nothing else
    changes. Reads `render.url` today, same value the render path has always used."""
    return (config.get("render", "url") or "http://127.0.0.1:7860").rstrip("/")


# ── family-default fill: read the render server's OWN /options recipe, apply to renders ──
#
# WHY (Rob + Selkie, 2026-07-12): the render server stores per-family default recipes
# (settable in the NeoForge UI, e.g. "krea t2i = 8 steps / cfg 1 / Euler / Simple / 1024x1536")
# in /sdapi/v1/options — but the sdapi RENDER path does NOT apply them. It falls back to the
# pydantic schema defaults (steps=50, cfg=7, distilled=3.5, 512x512) — the "mess" that broke
# conversational renders (a producer sends only a prompt → gets 50-step garbage). Iris is the
# ultimate sdapi client + sees the loaded checkpoint + needs no CoPIA running, so IRIS fills
# the gap: read the family recipe from /options (the render server's OWN authority — we COPY
# nothing, we read live), overlay the client's render on top. Producers send just a prompt and
# get a correct render; anyone overrides by sending explicit values (client value wins).
#
# PER-SERVER: /options is the ONLY source of truth and it's per-server. A different render
# server (or a swapped checkpoint) has a different /options → different recipe, automatically.
# NEVER read the forge SOURCE for the recipe — clxbox runs a different fork than any local
# checkout; only the live /options knows this server's families/values.
#
# t2i vs i2i: the recipe differs by mode ({family}_t2i_* vs {family}_i2i_* — e.g. krea t2i
# steps=8, i2i steps=9). A txt2img render fills from t2i; an img2img render fills from i2i.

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

# Cache: {"family": <forge_preset>, "t2i": {sdapi_field: val}, "i2i": {...}}. Rebuilt on
# startup and whenever the loaded checkpoint changes (a checkpoint swap = a new family).
#
# ...AND EVERY render.recipe_ttl_secs (2026-09-02, Rob's find). Until tonight this was read
# ONCE at boot and held until the next restart: Rob set krea_t2i_step 10→12 on clxbox, the
# server said 12, and Iris kept filling 10 for hours — and told him Horae was doing it.
# The server is the authority; a copy that never re-reads the authority is just a stale
# default with extra steps. Sixty seconds is the default: one ~1s GET per minute on a
# render path measured in tens of seconds, and a UI change lands on the next flight.
_recipe_cache: dict | None = None
import re as _re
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
    except (RenderUnavailableError, ValueError) as e:
        print(f"neoforge-recipe: /options unreachable ({type(e).__name__}) — fill disabled",
              file=sys.stderr)
        return _recipe_cache
    family = options.get("forge_preset")
    if not family:
        print("neoforge-recipe: no forge_preset in /options — fill disabled", file=sys.stderr)
        return _recipe_cache
    fresh = {
        "family": family,
        "checkpoint": options.get("sd_model_checkpoint"),
        "t2i": _build_recipe(options, family, "t2i"),
        "i2i": _build_recipe(options, family, "i2i"),
    }
    # Log on first read and on CHANGE only — a line a minute would bury the render log,
    # and the change is the fact worth a receipt ("who set steps to 12, and when").
    if fresh != _recipe_cache:
        print(f"neoforge-recipe: family={family!r} checkpoint={fresh['checkpoint']!r} "
              f"t2i={fresh['t2i']} i2i={fresh['i2i']}"
              + ("" if _recipe_cache is None else "  (CHANGED on the server)"), file=sys.stderr)
    _recipe_cache = fresh
    return _recipe_cache


def apply_family_defaults(payload: dict, *, is_i2i: bool) -> dict:
    """Overlay the caller's render ON TOP of the loaded family's recipe (Rob's design):
    final = {**recipe_base, **caller_provided_keys}. Absence → the family default fills;
    any key the CALLER sent wins (presence is the signal — an explicit 0/`` from the caller
    is respected, since it's in the payload). Picks the t2i or i2i recipe by mode. If the
    recipe cache is empty (/options was unreachable), returns the payload unchanged — the
    render still runs with whatever the caller sent (no worse than today)."""
    cache = refresh_recipes()
    if not cache:
        return payload
    base = cache["i2i"] if is_i2i else cache["t2i"]
    # {**base, **payload}: the caller's keys (whatever they sent, including explicit values)
    # override the family base; base fills only the keys the caller OMITTED entirely.
    return {**base, **payload}


def _request(upstream_path: str, *, method: str = "GET", body: bytes | None = None,
             headers: dict | None = None, timeout: float | None = None
             ) -> tuple[int, bytes, str]:
    """Forward ONE request to {active}/{upstream_path}. Returns (status, body_bytes,
    content_type) whenever NeoForge ANSWERS — any status, verbatim. Raises
    RenderUnavailableError only when there is no upstream response at all.

    `timeout` is the socket timeout for THIS single call. The liveness ping + info reads
    pass a small one (they should answer fast); a GPU submit passes None (it blocks in
    NeoForge's queue_lock for the whole job — that's not a hang, and the whole point is
    that Iris no longer times renders out).

    THE ONE LOG SITE + THE ONE SOCKET: every NeoForge request — HTTP-route or in-process,
    ping/info or render/upscale/pose — funnels through here (this is the single urllib
    call in the whole system). One grep (`neoforge-req`) shows all backend traffic in one
    place with elapsed + outcome (the diagnostic we lacked when a wall-clock number was
    really queue-wait)."""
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
        # NeoForge answered with an error status → proxy its EXACT code + body.
        # LOG THE BODY (2026-08-08, Rob): the render server explains every failure in this
        # body — errors, tracebacks, the actual reason — and until today Iris read it,
        # stuffed it in an exception string bound for the CALLER, and never wrote it to
        # its own log. 1,246 HTTP500s went by with the answer inside them and the log said
        # only "HTTP500". Debugging blind while the server was talking. Never again: the
        # upstream's own words land in the log, always, at the moment they arrive.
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
    over _request so the route layer stays declarative. Default 5s socket timeout suits
    the liveness/progress passthroughs; callers that need the no-timeout submit use
    submit_render instead of forward."""
    return _request(upstream_path, method=method, body=body, headers=headers, timeout=timeout)


# ── the render call: add-task-to-queue + wait for the image (no poll) ─────────────

# N renders in flight, where N = the number of render BOXES (Rob, Day 11 → 2026-08-26).
# The original invariant was ONE render at a time — full stop: the task-poll +
# asyncio.to_thread offload had removed Iris's accidental structural serialism → two
# renders could stack on the ONE render server's GPU → OOM/crash. That per-BOX
# invariant still holds absolutely, but it moved to where backend selection happens:
# ARKE holds a one-job lock per backend (arke.relay, v0.2), so no box ever sees two
# concurrent GPU jobs no matter what Iris admits. What lives HERE is ADMISSION
# CONTROL: a semaphore sized `render.max_in_flight` (config; DEFAULT 1 = the old
# behavior exactly — set it to the pool size when Iris points at Arke). A render
# arriving with all slots claimed is REJECTED (RenderUnavailableError → 503), and the
# caller requeues it with no attempt burned (the bounce-without-burn contract). Iris
# never queues internally — the queue belongs to the drivers + the render servers.
_RENDER_MAX_IN_FLIGHT = int(config.get("render", "max_in_flight", default=1))
_render_in_flight = threading.BoundedSemaphore(_RENDER_MAX_IN_FLIGHT)

# Occupancy is tracked alongside the semaphore purely so a REFUSAL can state the
# ceiling (see RenderUnavailableError.admission). The semaphore remains the only
# thing that grants or denies — this counter never gates anything, so it can never
# become a second source of truth about capacity.
_in_flight_n = 0
_in_flight_lock = threading.Lock()

# STALE-SLOT REAPER (2026-09-04). A slot is held for exactly as long as the HTTP call
# to Arke; that call has a read timeout, so a slot should never outlive it. It did:
# after an Arke restart whose old process lingered draining ghost renders, all six
# slots stayed claimed for 47 minutes and every /render was refused with
# reason=admission while the fleet sat idle (see M3RCUR14L day-25). Whatever kept
# those calls from returning, admission must not depend on it: a claim older than
# `render.slot_max_age_s` (default 1200 — past any render timeout) is released by
# the next arrival, and the late releaser finds its claim gone and does nothing.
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
              f"the Arke call behind each never returned; admitting new renders again",
              file=sys.stderr)
    return len(stale)


def admission_state() -> dict:
    """{max_in_flight, current_in_flight} — what a 503 tells Horae so one probe
    teaches the whole ceiling instead of one bit."""
    with _in_flight_lock:
        return {"max_in_flight": _RENDER_MAX_IN_FLIGHT, "current_in_flight": _in_flight_n}


def acquire_gpu_slot(what: str = "render", *, block: bool = False,
                     wait_timeout: float = 30.0) -> None:
    """Claim an ADMISSION slot (one of render.max_in_flight; historically the single
    GPU slot) for a forge-bound path that does NOT go through submit_render directly
    (upscale). MUST be paired with release_gpu_slot() in a finally. The per-BOX
    no-two-concurrent-GPU-jobs invariant (the OOM guard) is enforced in Arke's
    per-backend locks; this semaphore caps how many jobs Iris holds in flight total.

    Two contention policies:
    - block=False (DEFAULT, render/upscale): NON-BLOCKING. Slot busy → raise
      RenderUnavailableError immediately (→503, Pool requeues the whole job, no burn).
      Right for a full render/upscale — there's nothing to salvage, requeue it.
    - block=True (pose): WAIT up to wait_timeout for the slot, then run. Right for pose,
      which runs in the perception tail AFTER the image already exists — we don't want to
      silently drop the skeleton just because a later render grabbed the GPU. Bounded wait
      (~one render); on timeout, raise RenderUnavailableError so the caller's best-effort
      contract (see_pose → {}) still holds rather than hanging /run forever."""
    global _in_flight_n

    def _refuse(msg: str) -> RenderUnavailableError:
        err = RenderUnavailableError(msg)
        err.reason = "admission"            # we are full; the fleet is fine
        err.admission = admission_state()   # ceiling in the refusal — @nomia, 2026-08-29
        return err

    _reap_stale_slots()
    if block:
        if not _render_in_flight.acquire(blocking=True, timeout=wait_timeout):
            raise _refuse(
                f"GPU slot busy > {wait_timeout:.0f}s — {what} gave up waiting "
                f"(best-effort, no burn)")
    elif not _render_in_flight.acquire(blocking=False):
        raise _refuse(
            f"admission full — Iris holds {_RENDER_MAX_IN_FLIGHT} render(s) in flight; "
            f"{what} rejected (Pool requeues, no burn)")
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


def submit_gpu_job(endpoint: str, payload: dict, *, what: str = "render",
                   block: bool = False, wait_timeout: float = 45.0,
                   timeout: float | None = None) -> dict:
    """THE ONE FUNNEL for every GPU-bound forge call — render, img2img, upscale, pose.
    POST the request, WAIT for the finished result, return NeoForge's parsed JSON body.

    This exists so the ONE-GPU-JOB guard lives in exactly ONE place and is IMPOSSIBLE to
    bypass. Before (Day 11), each forge-GPU call site held the guard itself (upscale) or —
    the bug that birthed this — FORGOT it entirely (pose POSTed raw urllib, unguarded →
    stacked a 2nd GPU job on a live render → clxbox OOM). Making the guard a wrap-it-
    yourself step at each call site is fragile: the next call can forget too. So now every
    GPU-bound forge call goes THROUGH here; there is no other way to POST GPU work. Forgetting
    the guard is no longer a mistake you can make. (Rob, 2026-07-12: "I don't trust this guard,
    it had such a huge hole" — the fix is to remove the ability to bypass it, not patch holes.)

    "Add task to queue, wait until you get it back": NeoForge's sdapi is SYNCHRONOUS — the
    POST blocks in the server's global `queue_lock` (modules/call_queue.py) until the job
    completes, then returns inline. `add_task_to_queue` (api.py) puts us in the FIFO
    `pending_tasks`; `queue_lock` round-robins us fairly against EVERY other caller (other
    sdapi calls AND open UI tabs — one global lock). So a plain blocking POST participates in
    the exact multi-caller round-robin the UI shows; free, just by waiting. NO force_task_id,
    NO /internal/progress poll (removed 2026-07-12 — browser ceremony; the server names the
    task itself via create_task_id and queues it identically).

    Runs the blocking POST on a daemon thread + joins — NOT to poll, just to keep the POST off
    the event loop (pure HTTP, MLX-free, so a thread is safe; MLX never goes off main thread).

    CONTENTION POLICY (via acquire_gpu_slot):
    - block=False (DEFAULT, render/img2img/upscale): slot busy → REJECT immediately
      (RenderUnavailableError → 503 → Pool requeues the whole job, no burn). Right when
      there's nothing to salvage — requeue it.
    - block=True (pose): WAIT up to wait_timeout for the slot. Right for pose, which runs in
      the perception tail AFTER the image exists — we don't drop the skeleton just because a
      later render grabbed the GPU. On timeout → raises (caller's best-effort {} contract holds).

    `timeout`: socket timeout for the POST. None (default) for renders — a job WAITING its
    turn in the FIFO is queued, not stuck, so we sit through the whole wait. Pose/upscale pass
    a real timeout (they have a bounded detect/upscale cost + shouldn't hang /run).
    """
    acquire_gpu_slot(what, block=block, wait_timeout=wait_timeout)
    try:
        body_bytes = _json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}

        # LOG THE EXACT OUTBOUND PAYLOAD (2026-08-08, Rob). The old `render:` diag printed
        # the CALLER's pre-fill values, so what actually went on the wire — after the
        # /options family fill overlaid steps/cfg/sampler/scheduler/dims — was never
        # recorded anywhere. Every past crash is unreconstructable because of that gap.
        # This prints the real thing. Base64 blobs are replaced by their size so an
        # init_image can't bury the line.
        _loggable = {k: (f"<b64 {len(v[0]) if isinstance(v, list) and v else len(v)} chars>"
                         if k in ("init_images", "image", "mask") else v)
                     for k, v in payload.items()}
        _prompt = _loggable.get("prompt")
        if isinstance(_prompt, str) and len(_prompt) > 2000:
            _loggable["prompt"] = _prompt[:2000] + f"…<+{len(_prompt)-2000} chars>"
        print(f"neoforge-send {what} {endpoint.strip('/')} payload={_json.dumps(_loggable, sort_keys=True)}",
              file=sys.stderr)

        result: dict = {}
        error: list[BaseException] = []

        def _submit():
            try:
                status, raw, _ = _request(endpoint, method="POST", body=body_bytes,
                                           headers=headers, timeout=timeout)
                if status >= 500:
                    err = RenderUnavailableError(
                        f"forge {what} backend {status} at {active_url()}: {raw.decode()[:200]}")
                    # Arke states WHY it refused; relay its word VERBATIM rather than
                    # calling a saturated-but-healthy fleet "down" (@nomia, 2026-08-29).
                    # 2026-09-03: ANY word passes, not an allowlist. Horae parks a row
                    # on a reason it does not know (oversize, unschedulable, ...) and
                    # retries only on busy/starting/warming/loading — so an allowlist
                    # here that squashed `oversize` into backend_down would have made
                    # every impossible job look like an outage and every real reason
                    # invisible. Absent or malformed → backend_down, the conservative
                    # reading. A reason is a short lowercase token, nothing else.
                    try:
                        upstream = _json.loads(raw)
                        upstream_reason = upstream.get("reason")
                        upstream_scope = upstream.get("scope")
                    except Exception:
                        upstream_reason = upstream_scope = None
                    if isinstance(upstream_reason, str) and _REASON_TOKEN.match(upstream_reason):
                        err.reason = upstream_reason
                    # scope rides along verbatim (@nomia, 2026-09-03): "request" means
                    # the job itself cannot run as-is; "fleet" means try again shortly.
                    # Only those two values; anything else → fleet, the loud default.
                    if upstream_scope in ("request", "fleet"):
                        err.scope = upstream_scope
                    error.append(err)
                elif status >= 400:
                    error.append(RuntimeError(f"forge {what} HTTP {status}: {raw.decode()[:200]}"))
                else:
                    result.update(_json.loads(raw))
            except BaseException as e:  # RenderUnavailableError from _request, or parse errors
                error.append(e)

        t = threading.Thread(target=_submit, name=f"neoforge-{what}", daemon=True)
        t.start()
        t.join()   # wait for the result (no poll — the join IS the completion signal)
        if error:
            raise error[0]
        return result
    finally:
        release_gpu_slot()


def submit_render(endpoint: str, payload: dict, *, what: str = "render") -> dict:
    """Render lane: apply the /options family recipe, then go through the ONE GPU funnel
    (submit_gpu_job). The family fill is RENDER-SPECIFIC (steps/cfg/sampler/scheduler/dims
    for txt2img/img2img) and lives HERE, not in the funnel — upscale and pose must NOT get
    render defaults injected into their payloads. Overlay: caller values win over the recipe;
    i2i vs t2i by init_images presence. No-ops if /options was unreachable. (Rob+Selkie,
    2026-07-12.)"""
    is_i2i = bool(payload.get("init_images"))
    payload = apply_family_defaults(payload, is_i2i=is_i2i)
    return submit_gpu_job(endpoint, payload, what=what)   # non-blocking guard (503-requeue)
