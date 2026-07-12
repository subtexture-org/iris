"""neoforge_proxy — Iris' single routing layer to the active NeoForge render server.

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

RENDER TASK SYSTEM: Iris renders through NeoForge's OWN task queue the way its
    front-end does — mint `task(<rand>)`, submit with `force_task_id`, poll
    `/internal/progress` for `completed`. This is why there is NO render timeout: a
    render that merely WAITS in NeoForge's FIFO (behind front-end tabs) is not stuck,
    it's queued, and the poll simply keeps waiting. (A genuine "stuck render" guard is
    intentionally UNBUILT until it actually occurs in real usage.)
"""
from __future__ import annotations

import http.client as _http_client
import json as _json
import random
import string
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
    "internal/ping":      "external",   # backend-liveness pre-check for Pool/CoPIA
    "internal/progress":  "internal",   # Iris' render task-poll loop only
    "sdapi/v1/txt2img":   "internal",   # the render POST — Iris submits its own tickets
    "sdapi/v1/img2img":   "internal",   # i2i render POST — same
    "sdapi/v1/sd-models": "external",   # checkpoint discovery — CoPIA/Pool ask what the active server has
    "sdapi/v1/loras":     "external",   # lora discovery — same (sd_forge_lora extension route, same /sdapi ns)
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
_recipe_cache: dict | None = None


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
    global _recipe_cache
    if _recipe_cache is not None and not force:
        return _recipe_cache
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
    _recipe_cache = {
        "family": family,
        "checkpoint": options.get("sd_model_checkpoint"),
        "t2i": _build_recipe(options, family, "t2i"),
        "i2i": _build_recipe(options, family, "i2i"),
    }
    print(f"neoforge-recipe: family={family!r} checkpoint={_recipe_cache['checkpoint']!r} "
          f"t2i={_recipe_cache['t2i']} i2i={_recipe_cache['i2i']}", file=sys.stderr)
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


def _mint_task_id() -> str:
    """A NeoForge task id in the front-end's format: task(<3× base36 chunk>). The eye
    mints its OWN id (like the front-end's randomId in progressbar.js) so it knows the
    id BEFORE submitting and can poll /internal/progress for it."""
    chunk = lambda: "".join(random.choices(string.ascii_lowercase + string.digits, k=5))
    return f"task({chunk()}{chunk()}{chunk()})"


def _request(upstream_path: str, *, method: str = "GET", body: bytes | None = None,
             headers: dict | None = None, timeout: float | None = None
             ) -> tuple[int, bytes, str]:
    """Forward ONE request to {active}/{upstream_path}. Returns (status, body_bytes,
    content_type) whenever NeoForge ANSWERS — any status, verbatim. Raises
    RenderUnavailableError only when there is no upstream response at all.

    `timeout` is the socket timeout for THIS single call. The liveness/progress polls
    pass a small one (a single poll should answer fast); the render SUBMIT passes None
    (it blocks in NeoForge's queue_lock for the whole render — that's not a hang, and
    the whole point is that Iris no longer times renders out).

    THE ONE LOG SITE: every NeoForge request — HTTP-route or in-process, ping/progress
    or render — funnels through here, so one grep (`neoforge-req`) shows all backend
    traffic in one place with elapsed + outcome (the diagnostic we lacked when a wall-
    clock number was really queue-wait). Progress polls are chatty, so they log only on
    a non-2xx/error, not every 500ms tick."""
    import datetime as _dt
    import time as _time

    base = active_url()
    url = base + "/" + upstream_path.strip("/")
    is_poll = upstream_path.strip("/") == "internal/progress"

    def _log(outcome: str, elapsed: float):
        ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")
        print(f"neoforge-req {ts} {method} {upstream_path.strip('/')} {outcome} "
              f"{elapsed:.2f}s {url}", file=sys.stderr)

    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    t0 = _time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            if not (is_poll and 200 <= resp.status < 300):   # skip the quiet poll ticks
                _log(f"HTTP{resp.status}", _time.monotonic() - t0)
            return resp.status, payload, resp.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as e:
        # NeoForge answered with an error status → proxy its EXACT code + body
        ctype = e.headers.get("Content-Type", "application/json") if e.headers else "application/json"
        _log(f"HTTP{e.code}", _time.monotonic() - t0)
        return e.code, e.read(), ctype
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
    submit_and_poll instead of forward."""
    return _request(upstream_path, method=method, body=body, headers=headers, timeout=timeout)


# ── the render task pattern (mint → submit-on-thread → poll → collect) ───────────
_POLL_PERIOD_S = 0.5   # matches the front-end's progressbar.js refresh cadence

# ONE render at a time — full stop (Rob, Day 11). Iris does NOT hold two renders in
# flight to the render server. Before, the blocking synchronous render POST made Iris
# STRUCTURALLY serial (the event loop was frozen for the whole render, so a 2nd request
# couldn't even be processed). The task-poll + asyncio.to_thread offload removed that
# accidental serialism → two renders could stack on the render server's GPU → OOM/crash
# (a render server that never crashed on serial 50-step renders died once renders could
# overlap). This lock restores the invariant EXPLICITLY: a render request that arrives
# while a render is in flight is REJECTED (RenderUnavailableError → 503), and Pool
# requeues it with no attempt burned (the bounce-without-burn contract). Iris never
# queues internally — the queue belongs to Pool + the render server, not the eye.
_render_in_flight = threading.Lock()


def acquire_gpu_slot(what: str = "render") -> None:
    """Claim the single render slot NON-BLOCKING for a forge-bound path that does NOT
    go through submit_and_poll (i.e. upscale's _forge_post). Raises RenderUnavailableError
    (→503, Pool requeues) if a render/upscale is already in flight. MUST be paired with
    release_gpu_slot() in a finally. This is what keeps upscale from stacking GPU work on
    the render server concurrently with a render — same invariant, same one lock."""
    if not _render_in_flight.acquire(blocking=False):
        raise RenderUnavailableError(
            f"render already in flight — Iris runs one GPU job at a time; {what} rejected "
            f"(Pool requeues, no burn)")


def release_gpu_slot() -> None:
    """Release the render slot claimed by acquire_gpu_slot()."""
    _render_in_flight.release()


def submit_and_poll(endpoint: str, payload: dict, *, what: str = "render") -> dict:
    """Render through NeoForge's task queue the front-end's way, and return NeoForge's
    parsed JSON body (with `images`, `info`) — the SAME shape the old blocking POST
    returned, so the render() caller is unchanged.

    Flow:
      1. Mint our own task_id; set force_task_id on the payload so NeoForge uses it.
      2. Fire the render POST on a background thread — it blocks in NeoForge's
         queue_lock until the render fully completes, then holds the parsed body.
      3. Poll /internal/progress with our id until `completed` (no timeout — a queued
         render is waiting its turn, not stuck).
      4. Join the submit thread and return its body (or re-raise what it caught).

    The submit thread is the source of truth for the RESULT bytes; the poll only tells
    us WHEN to collect, without blocking Iris on a raw socket for the whole FIFO wait.

    ONE AT A TIME: acquires _render_in_flight NON-BLOCKING. If a render is already in
    flight, this REJECTS immediately with RenderUnavailableError (→ 503 → Pool requeues,
    no burn) rather than sending a 2nd render to the server. Iris never holds two.
    """
    if not _render_in_flight.acquire(blocking=False):
        raise RenderUnavailableError(
            f"render already in flight — Iris renders one at a time; {what} rejected "
            f"(Pool requeues, no burn)")
    try:
        # FILL family defaults from the render server's own /options recipe (Rob+Selkie,
        # 2026-07-12): overlay the caller's render on top of the loaded family's recipe so a
        # bare {prompt} gets steps/cfg/sampler/scheduler/dims/etc. filled, caller values win.
        # i2i vs t2i by init_images presence. This is THE one funnel every render passes, so
        # the fill happens in exactly one place. No-ops if /options was unreachable.
        is_i2i = bool(payload.get("init_images"))
        payload = apply_family_defaults(payload, is_i2i=is_i2i)
        task_id = _mint_task_id()
        payload = {**payload, "force_task_id": task_id}
        body_bytes = _json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}

        result: dict = {}
        error: list[BaseException] = []

        def _submit():
            try:
                # No socket timeout: the POST blocks in NeoForge's queue_lock through the
                # queue wait + the render itself. That is exactly the wait we WANT to sit
                # through now (it's not a hang).
                status, raw, _ = _request(endpoint, method="POST", body=body_bytes,
                                           headers=headers, timeout=None)
                if status >= 500:
                    error.append(RenderUnavailableError(
                        f"forge {what} backend {status} at {active_url()}: {raw.decode()[:200]}"))
                elif status >= 400:
                    error.append(RuntimeError(f"forge {what} HTTP {status}: {raw.decode()[:200]}"))
                else:
                    result.update(_json.loads(raw))
            except BaseException as e:  # RenderUnavailableError from _request, or parse errors
                error.append(e)

        t = threading.Thread(target=_submit, name=f"neoforge-{what}", daemon=True)
        t.start()

        # Poll our task's state until the submit thread reports done. We read ONLY our own
        # task (need-to-know): the `completed` flag. Not queue depth, position, or ETA.
        poll_body = _json.dumps({"id_task": task_id, "live_preview": False}).encode()
        while t.is_alive():
            try:
                status, raw, _ = _request("internal/progress", method="POST",
                                           body=poll_body, headers=headers, timeout=10.0)
                if status < 400 and _json.loads(raw).get("completed"):
                    break
            except RenderUnavailableError:
                # A transient poll hiccup is not fatal — the submit thread holds the real
                # outcome. Keep waiting for it rather than aborting a render in flight.
                pass
            time.sleep(_POLL_PERIOD_S)

        t.join()
        if error:
            raise error[0]
        return result
    finally:
        _render_in_flight.release()
