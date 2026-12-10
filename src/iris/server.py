"""irisd — the MODEL process: the FastAPI skin over the Eye engine, on :1218.

THE SPLIT (2026-09-01, see door.py for the measurement and the why): this process
owns the models and the main thread they are bound to. It is reached ONLY through
the door (iris, :1215), which serves the render lane itself and forwards every
gaze here verbatim. A gaze blocking this loop now blocks nothing but other gazes.
Every route below still exists here — /render included — so /run's in-process
chain is unchanged; the public /render is the door's, and nothing outside this
box should address :1218 directly.

ONE Eye singleton per process (models load once, stay resident where they should).
Each gaze is a route. Input is generic (an uploaded image, or a path the server can
read, or text); output is generic JSON (captions/objects, a vector, regions, motion
artifact paths, a pose). NOTHING application-specific — the caller (CoPIA, another
agent) decides what the perception means and where it goes (its own Pool).

Run:
    iris start                 # the DOOR on :1215 — raises Arke and irisd, serves renders
    irisd start                # THIS process alone, on :1218 (script entry)
    python -m iris.server      # same as irisd start

Routes:
  perception (generic, application-agnostic):
    GET  /health                  -> {ok, config_source, models, ready:{sam3,vl,embed,text}}
    POST /warmup                  -> {warmed, ready}  (load all models resident now)
  neoforge/* (proxy to the ACTIVE render server — see neoforge_proxy; visibility per-route):
    GET  /neoforge/internal/ping        -> upstream verbatim  (external: liveness pre-check)
    GET  /neoforge/sdapi/v1/sd-models   -> upstream verbatim  (external: checkpoint discovery)
    GET  /neoforge/sdapi/v1/loras       -> upstream verbatim  (external: lora discovery)
    POST /see        (image)      -> {caption, <model>Caption, sceneObjects?}
    POST /see_embed  (image)      -> {<see fields>, vector:[...], dim}  (atomic see+embed)
    POST /embed      (image|text) -> {vector:[...], dim}
    POST /segment    (image,prompts) -> {regions:[...]}
    POST /move       (text,frames)-> {npz, frames_dir, n_frames, seconds}
    POST /see_pose   (image)      -> {skeleton_png_b64, keypoints?}
    POST /generate_text (prompt)  -> {text}
  render (forge sdapi client, the paint pass):
    POST /compose    (brief)      -> {prompt, loras, dims}
    POST /compose2   (brief)      -> {prompt, ..., tok_per_s, ...}  (A/B experiment bench)
    POST /render     (req)        -> {png_b64, width, height, provenance}
    POST /upscale    (req)        -> {png_b64, width, height}
  stamp (CID-gated XMP write side; app-vocabulary, see the stamping contract):
    POST /blink          (req)    -> {cid, image_path}
    POST /record_regions (req)    -> {cid, image_path, regions}
    POST /record_pose    (req)    -> {cid, image_path, poses}
  orchestrator (the Pool↔eye package contract):
    POST /run        (pkg)        -> the §4 bundle (dispatch on `mode`, run the chain)

Image input convention (all image routes): EITHER an uploaded file (multipart
field `image`) OR a server-readable `image_path` (form/JSON field). Upload is saved
to a temp file the eye reads, then cleaned up. This keeps the eye's path-based
signatures unchanged (copy-and-prove: zero engine rewrite).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request
from fastapi.responses import JSONResponse, Response

from . import config
from .eye import (Eye, CapabilityUnconfiguredError, ModelsOffError, SeePassError,
                  RenderUnavailableError, TextRequestRejectedError,
                  TextServerUnavailableError)

app = FastAPI(
    title="Iris",
    version="0.1.0",
    description="On-device, MLX-first perception service for Apple Silicon.",
)


# ── the live worker timeout, off the wire (kills the twin constant) ─────────────
# THE HEADER: X-Worker-Timeout: <seconds>. Any driver that calls Iris SHOULD send its
# own client timeout on every request. Iris asserts the ordering invariant against that
# LIVE value instead of a documented copy.
#
# WHY (2026-08-06, with @nomia building Horae): the invariant is
# eye render.timeout_secs < caller's client timeout — see _assert_timeout_ordering for
# the zombie-stacking failure it prevents. Iris used to assert against
# render.worker_client_timeout_secs in iris.yml: a hand-copied duplicate of a number
# living in someone else's repo. One twin was already a drift risk; with Pool AND Horae
# both driving renders it became three copies of one invariant that three people have to
# remember to change together. A papered seam. The number belongs to the caller, so the
# caller states it — per request, no copies, nothing to drift.
#
# OPT-IN, and deliberately so: header ABSENT → fall back to the documented copy (exactly
# the old behavior, so Pool keeps working untouched until W4R3Z sends it). Header PRESENT
# → the live value wins and the config copy is ignored for that request.
#
# 422 not 503 on violation: a caller whose timeout sits under the eye's floor is
# MISCONFIGURED, not unlucky. Retrying cannot fix it, so it must be terminal — a 503 here
# would have the driver bounce-and-requeue forever against a wall (down ≠ bad, and this is
# bad). Failing loud at integration time is the whole point; a silently-wrong ordering
# doesn't show up as an error, it shows up weeks later as phantom eye saturation.
_WORKER_TIMEOUT_HEADER = "X-Worker-Timeout"

# ── #51: the floor is PER-ROUTE (2026-08-26, for @nomia wiring /compose) ────────
# The ordering invariant the middleware enforces is a RENDER-LANE property: it exists
# because a caller that walks away while the eye still holds its GPU slot re-claims the
# ticket and STACKS a second blocked render (the zombie-accumulation bug). That slot
# only exists on the routes that claim it — /render and /upscale. Applying the render
# floor to EVERY route meant a caller could never give /compose a compose-sized client
# timeout (anything ≤ render.timeout_secs → permanent 422 — misconfigured-by-decree on
# a route with no GPU slot to protect). So: the check fires ONLY on render-lane routes;
# everywhere else the header is read as documentation and no floor applies. If a
# compose-stacking failure ever actually shows up, a compose floor gets ADDED here with
# its own number — per Iris law, guards stay unbuilt until their failure occurs.
_RENDER_LANE_PATHS = {"/render", "/upscale"}


@app.middleware("http")
async def _assert_caller_timeout(request: Request, call_next):
    """Enforce eye-timeout < caller-timeout per request, using the caller's LIVE number
    — on RENDER-LANE routes only (see _RENDER_LANE_PATHS above; #51). A malformed or
    absent header is simply ignored — this tightens an invariant, it must never become
    a new way for a good request to fail."""
    raw = request.headers.get(_WORKER_TIMEOUT_HEADER)
    if raw is not None and request.url.path in _RENDER_LANE_PATHS:
        try:
            caller_t = float(raw)
        except (TypeError, ValueError):
            caller_t = 0.0  # unparseable → ignore, fall through to the config copy
        if caller_t > 0:
            eye_t = int(config.get("render", "timeout_secs") or 90)
            if eye_t >= caller_t:
                return JSONResponse(
                    status_code=422,
                    content={
                        "error": "timeout_ordering",
                        "detail": (
                            f"caller {_WORKER_TIMEOUT_HEADER}={caller_t:g}s must be strictly "
                            f"GREATER than the eye's render timeout ({eye_t}s). A shorter "
                            f"caller timeout means you give up and requeue while Iris still "
                            f"holds its GPU slot — the re-claimed ticket stacks a second "
                            f"blocked render (zombie accumulation that reads as eye "
                            f"saturation). Raise your client timeout above {eye_t}s."
                        ),
                        "eye_timeout_secs": eye_t,
                        "caller_timeout_secs": caller_t,
                    },
                )
    return await call_next(request)


# ── transient-unavailability → 503 Retry-After (the bounce contract) ────────────
# App-level so EVERY route is covered uniformly — /render, all six /run kinds, and
# any future caller — with no per-route try/except to forget. down ≠ bad: a backend
# that's unreachable/warming is a 503 ("come back later", worker requeues NO attempt
# burn); a wrong request is a 4xx ("this is wrong", worker fails it). See
# pool/docs/2026_06_29_RENDER_UNAVAILABLE_BOUNCE_CONTRACT.md (with @w4r3z).
@app.exception_handler(RenderUnavailableError)
async def _render_unavailable_handler(request: Request, exc: RenderUnavailableError):
    """Forge/render backend unreachable or 5xx → 503. The worker keys on the STATUS
    CODE; the body names what's down for its last_error breadcrumb.

    EVERY 503 carries an explicit `reason`, one of:
      "admission"    — Iris is full; the fleet is fine. Also carries
                       `admission: {max_in_flight, current_in_flight}` so one probe
                       teaches @nomia the whole ceiling instead of one bit (her ask,
                       2026-08-29: a bare refusal cost a 5-15 min climb per change).
      "busy"         — a box exists that could do this, none is free right now.
      "backend_down" — no reachable box, or the chosen one failed. Somebody look.
      <arke's word>  — whatever Arke said, verbatim (e.g. "oversize": the job fits
                       no card in the fleet, retrying will not help). Iris does not
                       translate; Horae keys retry-vs-park on the exact string.

    BUSY IS NOT DOWN (@nomia, 2026-08-29, and she was right — this was a live defect
    for one afternoon): a saturated but perfectly healthy fleet was reporting
    "backend_down" several times a minute, which trains everyone to ignore the word
    and makes a real outage look like a busy Tuesday.

    The discriminator is a VALUE, not the presence of a key. @nomia rejected
    key-presence and she was right: an absent key cannot be distinguished from one a
    serializer dropped, a proxy stripped, or an older version never sent — it fails
    silently and in the safe-LOOKING direction. Same family as the one-name-two-
    contracts bug that cost 120 renders on 2026-08-29. Callers assert on the string
    and should fail LOUDLY on a value they do not recognise."""
    admission = getattr(exc, "admission", None)
    body: dict = {
        "unavailable": "render_server",
        "reason": getattr(exc, "reason", "backend_down"),
        # scope: "fleet" (retry shortly — admission, busy, backend_down and any word
        # Arke invents about the fleet) or "request" (this job cannot run as-is —
        # oversize). Horae reads it before its word list (@nomia, 2026-09-03).
        "scope": getattr(exc, "scope", "fleet"),
        "detail": str(exc),
    }
    if admission:
        body["admission"] = admission
    return JSONResponse(
        status_code=503,
        content=body,
        headers={"Retry-After": "10"},
    )


@app.exception_handler(SeePassError)
async def _see_pass_handler(request: Request, exc: SeePassError):
    """Cold/busy VL (timeout / model crash) → 503. Same transient contract as render:
    the worker requeues with no attempt burn; the same image sees fine once warm.
    (Previously only /see_embed mapped this per-route; now /run honors it too.)"""
    return JSONResponse(
        status_code=503,
        content={"unavailable": "see_model", "detail": str(exc)},
        headers={"Retry-After": "5"},
    )

# ── the one Eye per process ───────────────────────────────────────────────────
_EYE: Optional[Eye] = None


def _ensure_dummy_image(path: Path) -> Path:
    """mlx_vlm wants an --image even for text-only use. Make a 1x1 PNG if absent."""
    path = path.expanduser()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
        Image.new("RGB", (1, 1), (0, 0, 0)).save(path)
    except Exception:
        # last resort: a known 1x1 black PNG byte sequence
        import base64
        path.write_bytes(base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk"
            "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="))
    return path


def eye() -> Eye:
    """Singleton. Built from iris config; ALL models loaded eagerly at daemon
    boot (see _boot_load_models below) and kept resident — this is a dedicated
    perception daemon, it holds its models hot. The lazy `_load_*` guards remain as
    a safety net (first-gaze fallback if a model wasn't pre-loaded, e.g. a debug
    run that skipped startup)."""
    global _EYE
    if _EYE is None:
        # Resolve the capacity TIER roster (max | medium; an explicit model/embed_model/
        # text_model in iris.yml overrides field-by-field). This is the manual switch
        # — flip `tier:` + bounce. The roster's model ids already carry the right
        # defaults, so a config miss still boots a coherent rig, not a stale one.
        roster = config.resolve_tier()
        model = roster["model"] or "mlx-community/Qwen3.5-9B-MLX-8bit"
        embed_model = roster["embed_model"] or "mlx-community/Qwen3-VL-Embedding-2B-8bit"
        text_model = roster["text_model"] or "mlx-community/Qwen3.5-9B-MLX-8bit"
        sam3_checkpoint = roster["sam3_checkpoint"]   # None → hub-default full SAM3
        if roster.get("_unknown_tier"):
            print(f"  iris.boot: unknown tier {roster['_unknown_tier']!r} — falling "
                  f"back to `max`", file=sys.stderr)
        print(f"  iris.boot: tier={roster['tier']} ({roster.get('_note','')}) — "
              f"see/text={model.split('/')[-1]}, embed={embed_model.split('/')[-1]}, "
              f"sam3={(sam3_checkpoint or 'hub-default').split('/')[-1]}", file=sys.stderr)
        dummy = _ensure_dummy_image(Path(
            config.get("dummy_image") or "~/.config/iris/dummy.png"))
        # NO `or <default>` HERE — it clobbers a deliberate 0. `reload_every: 0`
        # MEANS "disable the state-creep reload", and `0 or <n>` is <n>, so the
        # feature ran anyway: it fired ~250 times on 2026-08-23 and the last one
        # HUNG mid-reload, taking Iris off the air for six hours.
        # config.get already returns `default` when the key is absent, so the
        # fallback is pure redundancy that can only do harm. Same for `timeout`.
        reload_every = int(config.get("reload_every", default=0))
        timeout = int(config.get("timeout", default=180))
        _EYE = Eye(model=model, dummy_image=dummy, reload_every=reload_every,
                   timeout=timeout, embed_model=embed_model, text_model=text_model,
                   sam3_checkpoint=sam3_checkpoint)
    return _EYE


@app.on_event("startup")
def _cap_mlx_cache():
    """Cap MLX's buffer cache, the part of the footprint that grows with the work.

    Measured 2026-09-17 on the 64 GB Mac: five minutes after a fresh start on tier
    medium the models held 15.5 GB and the cache 13.4 GB, on its way to the 30 GB
    footprint that had pushed the box into 19 GB of swap. The cache keeps freed Metal
    buffers for reuse; above the cap MLX releases them instead. mlx.cache_limit_gb
    (default 2). 0 disables the cap."""
    gb = config.get("mlx", "cache_limit_gb")
    gb = 2.0 if gb is None else float(gb)
    if gb <= 0:
        return
    try:
        import mlx.core as mx
        mx.set_cache_limit(int(gb * 1024 ** 3))
        print(f"  iris.boot: MLX buffer cache capped at {gb:g} GB")
    except Exception as e:  # non-Mac or an MLX without the call: say so, keep serving
        print(f"  iris.boot: MLX cache cap not applied ({e})")


@app.on_event("startup")
def _assert_timeout_ordering():
    """Enforce the render-timeout ORDERING contract at boot — fail LOUD if violated.

    The invariant (Day 9, the wedged-forge bug): the eye's render timeout MUST be
    strictly less than the Pool worker's reqwest client timeout. If the eye waits
    LONGER than the worker, a WEDGED forge (TCP-accept/never-answer) makes the eye
    hold its render slot after the worker already gave up + requeued → the re-claimed
    ticket stacks a second blocked render → zombie accumulation (reads as eye
    saturation). Keeping eye < worker means the eye 503s and frees its slot BEFORE the
    worker walks, so they stay in sync (one render attempt per ticket).

    This boot check asserts against a DOCUMENTED copy of the worker's number
    (render.worker_client_timeout_secs) — a hand-maintained duplicate of a constant that
    lives in someone else's repo. The live replacement now EXISTS: callers send
    X-Worker-Timeout per request and _assert_caller_timeout enforces the ordering against
    the real value (see that middleware for the full why). This boot assertion stays as
    the FLOOR for callers that don't send the header yet — Pool as of 2026-08-06 — and
    the config copy can be deleted the day every driver sends it. Until then the old
    contract still holds for them: if W4R3Z changes the worker's 120s, this value changes
    too."""
    eye_t = int(config.get("render", "timeout_secs") or 90)
    worker_t = int(config.get("render", "worker_client_timeout_secs") or 120)
    if eye_t >= worker_t:
        raise RuntimeError(
            f"render-timeout ordering VIOLATED: eye render.timeout_secs={eye_t} must be "
            f"< render.worker_client_timeout_secs={worker_t} (else a wedged forge stacks "
            f"zombie renders — see iris.yml). Lower the eye timeout or raise the "
            f"documented worker value to match the worker's actual reqwest timeout.")
    print(f"  iris.boot: render-timeout ordering OK (eye {eye_t}s < worker {worker_t}s)",
          file=sys.stderr)


# ── managed Arke: iris start brings the perimeter up, iris stop takes it down ────
#
# WHY (2026-08-27, the power-outage reboot): render.url points THROUGH Arke
# (:1216) as of task #40, so an Iris that boots without Arke serves a broken render
# lane — exactly what happened after the outage (Iris came back, Arke didn't, every
# render 503'd until a human noticed). Iris depends on Arke, so Iris's lifecycle
# now carries it: `iris start` ensures Arke is up (spawns it detached if not);
# `iris stop` stops it too, so `iris restart` cycles the pair. Managed ONLY when
# render.ensure_arke_cmd is configured AND render.url is local — a remote Arke is
# somebody else's lifecycle.

def _managed_arke():
    """(base_url, port) of the Arke THIS Iris manages, or None when unmanaged —
    ensure_arke_cmd unset, or render.url not a local address."""
    import urllib.parse
    cmd = str(config.get("render", "ensure_arke_cmd", default="") or "").strip()
    if not cmd:
        return None
    parsed = urllib.parse.urlparse(str(config.get("render", "url") or ""))
    if parsed.hostname not in ("127.0.0.1", "localhost") or not parsed.port:
        print("  iris.boot: ensure_arke_cmd set but render.url is not a local "
              "host:port — arke left unmanaged", file=sys.stderr)
        return None
    return f"{parsed.scheme}://{parsed.hostname}:{parsed.port}", parsed.port


def _arke_healthy(base: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def _ensure_arke():
    """Spawn Arke (detached, its own log) if the managed perimeter isn't answering.
    NOT a startup hook of THIS process any more (2026-09-01): the door calls it,
    because the door is what renders — an `irisd restart` for a tier change must
    never cycle the perimeter under live renders. Kept here so one body serves both.
    Registered BEFORE the model load on purpose: Arke boots in parallel with the
    ~minute of MLX loading, so it's healthy by the time the first render arrives.
    Degraded-not-broken: if Arke won't come up, Iris STILL serves — renders 503
    into the bounce-no-burn requeue until the perimeter appears."""
    import os
    import subprocess
    managed = _managed_arke()
    if not managed:
        return
    base, _ = managed
    if _arke_healthy(base):
        print(f"  iris.boot: arke already up at {base}", file=sys.stderr)
        return
    cmd = str(config.get("render", "ensure_arke_cmd")).strip()
    # Arke appends to its own log, ~/.local/state/arke/arke.log (since 2026-11-19).
    # What it prints before that log is open (an import error) lands in arke-start.out.
    out_path = os.path.expanduser("~/.local/state/arke/arke-start.out")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as lf:
        subprocess.Popen(cmd.split(), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  iris.boot: arke not answering at {base} — spawned `{cmd}` "
          f"(log: ~/.local/state/arke/arke.log)", file=sys.stderr)


@app.on_event("startup")
def _boot_load_models():
    """Load every heavy model into memory at daemon start and KEEP them resident.

    This is the whole point of the eye being a long-lived daemon: it holds its
    models hot so no request EVER eats a cold-load. All four are loaded — the two
    that fire on every render (VL caption + embed vector, the atomic see+embed
    pair from #111/#116), plus segment (SAM3) and compose (text LLM). Best-effort
    per model: a load failure logs loud but does NOT abort the daemon (the lazy
    `_load_*` guard will retry on first use), so a missing/slow model never wedges
    boot. After this, /health `ready.*` is all-true and W4R3Z's warmup probe has
    something real to read. (The first-ever SAM3 cold-DOWNLOAD is still a one-time
    disk fetch; this only governs loading the on-disk checkpoint into MLX memory.)"""
    # compose-only mode: serve the routes, load nothing. With the Mac's Qwen server
    # holding ~29 GB there is no room for the MLX roster beside it, and /compose no
    # longer needs it — it writes through Qwen. The gaze routes are then unserveable
    # and say so on first use via the lazy guards (goodlux, 2026-09-20).
    if config.get("models", "load_at_boot", default=True) is False:
        print("  iris.boot: load_at_boot=false — NO models resident; /compose goes to "
              "the local Qwen server, the gaze routes will fail until this is turned back on",
              file=sys.stderr)
        return

    e = eye()
    for name, load in (("vl", e._load_vl), ("embed", e._load_embed),
                       ("sam3", e._load_sam3), ("text", e._load_text_llm)):
        try:
            load()
            print(f"  iris.boot: {name} resident", file=sys.stderr)
        except Exception as ex:
            print(f"  iris.boot: {name} load FAILED (lazy fallback on first "
                  f"use): {type(ex).__name__}: {str(ex)[:160]}", file=sys.stderr)
    # start the memory sampler AFTER models load, so the first sample captures the real
    # resident footprint. Runs IN-PROCESS (the only place MLX unified-mem is readable —
    # ps under-reports it). Best-effort; a sampler failure never affects serving.
    try:
        from . import memlog
        memlog.start_sampler()
    except Exception as ex:
        print(f"  iris.boot: memlog sampler not started "
              f"({type(ex).__name__}: {str(ex)[:120]})", file=sys.stderr)
    # WARM the family-default recipe cache from the render server's /options
    # (2026-07-12): read the loaded family's t2i/i2i recipe so bare {prompt} renders get the
    # right steps/cfg/sampler/dims filled. Best-effort — if the render server is down at boot,
    # the fill lazily reads /options on the first render instead (never wedges boot).
    try:
        from . import neoforge_proxy
        neoforge_proxy.refresh_recipes(force=True)
    except Exception as ex:
        print(f"  iris.boot: recipe warm skipped "
              f"({type(ex).__name__}: {str(ex)[:120]})", file=sys.stderr)


# ── helper: resolve image input (upload OR server path) to a readable path ─────
class _TempImage:
    """Context manager: yields a path the eye can read. If `upload` is given, saves
    it to a temp file and removes it on exit; if `image_path` is given, yields it
    directly (no cleanup). Raises 400 if neither / not found."""
    def __init__(self, upload: Optional[UploadFile], image_path: Optional[str]):
        self.upload = upload
        self.image_path = image_path
        self._tmp: Optional[Path] = None

    async def __aenter__(self) -> Path:
        if self.upload is not None:
            suffix = Path(self.upload.filename or "img.png").suffix or ".png"
            fd, name = tempfile.mkstemp(suffix=suffix, prefix="iris_")
            self._tmp = Path(name)
            import os
            with os.fdopen(fd, "wb") as f:
                f.write(await self.upload.read())
            return self._tmp
        if self.image_path:
            p = Path(self.image_path).expanduser()
            if not p.exists():
                raise HTTPException(404, f"image_path not found: {p}")
            # KNOWN SURFACE (candidate #98): this accepts ANY existing local path and
            # hands it to the model subprocess. Verified live:
            # image_path=/etc/hosts → 200 {} (the VL fails to decode + see() returns {});
            # a real PNG anywhere on disk would be SEEN. It does NOT read+return file
            # CONTENTS to the caller (the classic LFI), so the risk is NARROWER than
            # "file read": it's arbitrary-path existence-probing (404-vs-{} leaks
            # exists/not) + feeding the model bytes from outside the pool. Mitigated
            # today ONLY by loopback-bind + no-CORS (browser-blocked); a local process
            # can still probe. FIX (#98): allowlist image_path to configured roots
            # (pool blob tree + upload tmp) — reject paths outside with 403. This is
            # the eye's ONE open door; everything else is clean-by-design.
            return p
        raise HTTPException(400, "provide an `image` upload or an `image_path`")

    async def __aexit__(self, *exc):
        if self._tmp and self._tmp.exists():
            self._tmp.unlink(missing_ok=True)


import contextlib as _contextlib


@_contextlib.contextmanager
def _eye_owned_tempfile(data: bytes, suffix: str = ".png"):
    """Yield a path to a PRIVATE, eye-owned tempfile holding `data`, unlinked on exit.
    The output-side twin of _TempImage: /run's stamp step (blink/record_*) is file-based
    (XMP into a PNG on disk), but the eye RETURNS bytes — Pool never reads this file. So
    we write the render bytes to an iris_-prefixed temp, let blink stamp XMP in place
    (it only touches the XMP chunk, can't move the pixel cid), read the FINAL stamped
    bytes back, return them, unlink. Private + never-a-handoff + read-back-then-unlink =
    inside containment (same logic that's made _TempImage safe since day one; confirmed
    Selkie Day 92). The iris_ prefix lets an orphan-temp sweep find a crash-skipped
    file by name."""
    import os
    fd, name = tempfile.mkstemp(suffix=suffix, prefix="iris_")
    p = Path(name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield p
    finally:
        p.unlink(missing_ok=True)


# A route asked for something this install is not configured to do (models.load_at_boot
# false, or an optional engine with no path set). Not an error in the request and not a
# crash: 503 with the capability and the config key to set, so a caller stops retrying.
# `error`, `capability` and `hint` are the contract; the remaining keys are the body
# this answer carried before and stay for callers that read them.
@app.exception_handler(CapabilityUnconfiguredError)
async def _capability_unconfigured_handler(request: Request,
                                           exc: CapabilityUnconfiguredError):
    return JSONResponse(status_code=503,
                        content={"error": "capability_unconfigured",
                                 "capability": exc.capability, "hint": exc.hint,
                                 "unavailable": "models", "reason": "backend_down",
                                 "scope": "irisd", "detail": str(exc)})


# /compose and /generate_text through the local model server (vlm.local): the server
# being down is a 503 the caller may retry; the server refusing the request is a 422
# that carries its status and body. Neither is a 500.
@app.exception_handler(TextServerUnavailableError)
async def _text_server_unavailable_handler(request: Request,
                                           exc: TextServerUnavailableError):
    return JSONResponse(status_code=503,
                        content={"unavailable": "text_server", "reason": "backend_down",
                                 "scope": "irisd", "detail": str(exc)},
                        headers={"Retry-After": "10"})


@app.exception_handler(TextRequestRejectedError)
async def _text_request_rejected_handler(request: Request, exc: TextRequestRejectedError):
    return JSONResponse(status_code=422,
                        content={"error": "text_request_rejected",
                                 "upstream_status": exc.upstream_status,
                                 "detail": exc.body})


# ── routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    e = eye()
    # readiness = which HEAVY models are loaded INTO MEMORY (lazy-load state), a
    # cheap introspection (no model fires). A daemon supervisor reads `ready.sam3`
    # to surface `warmup: in-progress` in `pool service status` instead of eating a
    # silent first-render stall (the SAM3 cold-load, Day 80 / W4R3Z). `loaded` here
    # means resident in MLX memory; the on-disk checkpoint is cached separately and
    # persists across reboots (~/.cache/huggingface), so cold-download is once-ever.
    return {
        "ok": True,
        "role": "mlx",
        "config_source": config.source(),
        "tier": config.get("tier") or "max",
        "models": {"vl": e.model, "embed": e.embed_model, "text": e.text_model,
                   "sam3": e.sam3_checkpoint or "hub-default"},
        "ready": {
            "sam3": e._sam3 is not None,         # segment — the slow cold-loader
            "vl": e._resident is not None,        # see / caption (resident VL)
            "embed": e._embed is not None,        # recall vectors
            "text": e._text_llm is not None,      # compose / generate_text
        },
        # models_off says the readiness above will never become true on its own: this
        # server is holding nothing on purpose and the gaze routes refuse. A warmup
        # probe should stop waiting rather than read "not ready yet" forever.
        "models_off": config.get("models", "load_at_boot", default=True) is False,
    }


# ── neoforge/* : Iris' proxy layer to the ACTIVE render server ───────────────────
# Every NeoForge sdapi call Iris uses gets a matching route here that mirrors the
# upstream path and routes to whatever render server Iris is configured for. Pool/CoPIA
# don't know which NeoForge that is — only Iris does — so this is how they reach it.
# Visibility is per-route, INTERNAL BY DEFAULT (neoforge_proxy.SCOPES): a route is
# externally reachable only if declared "external". See neoforge_proxy for the why.
def _require_internal(request: Request, upstream_path: str):
    """Gate: if a proxied path is internal-scoped, reject non-loopback callers. Iris
    calls its own proxy from localhost; Pool/CoPIA on other hosts are external and only
    reach paths declared 'external' (e.g. internal/ping)."""
    from . import neoforge_proxy
    if neoforge_proxy.scope(upstream_path) == "external":
        return
    host = request.client.host if request.client else None
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=404, detail="not found")   # 404, not 403 — don't advertise it


def _proxy_response(status: int, body: bytes, ctype: str) -> Response:
    """Relay NeoForge's status + body VERBATIM."""
    return Response(content=body, status_code=status, media_type=ctype)


@app.get("/neoforge/internal/ping")
def neoforge_ping(request: Request):
    """EXTERNAL — backend-liveness pre-check for Pool/CoPIA. Proxies the active render
    server's /internal/ping verbatim (200 {} when up; 503 when unreachable — nothing to
    relay). NB: 'up' ≠ 'Iris will serve you now' — Iris' gaze cycle is sequential; this
    only reports the render backend's liveness, not Iris' own readiness."""
    from . import neoforge_proxy
    _require_internal(request, "internal/ping")
    return _proxy_response(*neoforge_proxy.forward("internal/ping", method="GET"))


@app.get("/neoforge/sdapi/v1/sd-models")
def neoforge_sd_models(request: Request):
    """EXTERNAL — checkpoint discovery. CoPIA/Pool ask the ACTIVE render server what
    models it has (so a caller can pick a valid checkpoint without knowing which server
    Iris points at). Proxies /sdapi/v1/sd-models verbatim."""
    from . import neoforge_proxy
    _require_internal(request, "sdapi/v1/sd-models")
    return _proxy_response(*neoforge_proxy.forward("sdapi/v1/sd-models", method="GET"))


@app.get("/neoforge/sdapi/v1/loras")
def neoforge_loras(request: Request):
    """EXTERNAL — lora discovery. Same as sd-models: ask the active render server what
    loras it has, verbatim. (sd_forge_lora extension route, same /sdapi namespace.)"""
    from . import neoforge_proxy
    _require_internal(request, "sdapi/v1/loras")
    return _proxy_response(*neoforge_proxy.forward("sdapi/v1/loras", method="GET"))


@app.get("/meminfo")
def meminfo(note: Optional[str] = None, append: bool = False):
    """A live memory snapshot: MLX unified-mem (the eye's real model footprint — ps
    RSS under-reports it) + the system view (free / swap / compressed). Read IN-PROCESS
    so mlx_active is the truth. ?append=true also writes a row to the memlog CSV; ?note
    tags that row (e.g. a model id right after a swap). The background sampler
    (memlog.start_sampler at boot) writes the over-time baseline; this is the on-demand
    read of the same numbers."""
    from . import memlog
    snap = memlog.snapshot(note=note or "")
    if append:
        try:
            memlog._append(snap)
        except Exception as ex:
            snap["append_error"] = f"{type(ex).__name__}: {ex}"
    return snap


@app.post("/warmup")
async def warmup():
    """Load ALL heavy models into memory NOW and keep them resident. Boot already
    does this (_boot_load_models); /warmup is the manual/idempotent re-trigger a
    supervisor can call to re-assert hot state (e.g. if a model's boot-load failed
    and the dep is now available). Best-effort per model; returns post-warmup
    readiness. Loading an already-resident model is a no-op.

    `async def` on purpose: it runs on the event-loop thread, the one the boot load
    ran on. MLX binds a model to the thread that loaded it, so a load on a worker
    thread would abort the first gaze that used it. With models.load_at_boot false
    it loads nothing and answers 503 capability_unconfigured."""
    if config.get("models", "load_at_boot", default=True) is False:
        raise ModelsOffError(
            "models", "models.load_at_boot",
            "warmup is unavailable: models.load_at_boot is false, so this server loads "
            "no MLX models. Set models.load_at_boot: true and restart irisd.")
    e = eye()
    warmed = {}
    for name, load in (("vl", e._load_vl), ("embed", e._load_embed),
                       ("sam3", e._load_sam3), ("text", e._load_text_llm)):
        try:
            load()
            warmed[name] = True
        except Exception as ex:
            warmed[name] = f"{type(ex).__name__}: {str(ex)[:120]}"
    return {"warmed": warmed,
            "ready": {"sam3": e._sam3 is not None, "vl": e._resident is not None,
                      "embed": e._embed is not None, "text": e._text_llm is not None}}


@app.post("/see")
async def see(image: Optional[UploadFile] = File(None),
              image_path: Optional[str] = Form(None),
              max_tokens: int = Form(320),
              resident: bool = Form(False)):
    """image → honest caption + segmentable objects.

    `resident` defaults FALSE: each see runs in a FRESH subprocess (state-creep-
    immune). The resident in-process VL slides into a degenerate '!!!!' state
    across calls and silently strands renders (no caption → no embed → no .npy →
    invisible to the gallery). The subprocess path is a hair slower per call but
    never corrupts. Pass resident=true to opt into the hot in-process path."""
    async with _TempImage(image, image_path) as p:
        fn = eye().see_resident if resident else eye().see
        return fn(p, max_tokens=max_tokens)


@app.post("/aes")
async def aes(image: Optional[UploadFile] = File(None),
              image_path: Optional[str] = Form(None)):
    """DUMB MODEL-RUNNER: image → ERNIE-Image-Aes aesthetic score.
    Returns {"score": <float 0-100>, "scale": "0-100", "model": <id>} — the canonical
    ArtiMuse protocol (single 448px tile, one forward pass, softmax-expectation over the
    101 score tokens). Deterministic: same image → same score. No prompt parameter —
    the scoring question is the fixed string the model was trained against.

    LAZY: the FIRST call loads the 16GB bf16 model onto torch/MPS (~1-2 min) — it is
    NOT in the /health ready gate and not warmup-loaded, so eye bounces stay cheap when
    nobody is scoring. Loaded, it runs INLINE like every gaze (calls serialize).
    Built for Selkie's aesthetic baseline (2026-07-21); she owns the score testing."""
    async with _TempImage(image, image_path) as p:
        result = eye().aes(p)
        if not result:
            raise HTTPException(422, "aes: unreadable image")
        return result


@app.post("/vl")
async def vl(image: Optional[UploadFile] = File(None),
             image_path: Optional[str] = Form(None),
             prompt: str = Form(...),
             max_tokens: int = Form(320),
             temperature: float = Form(0.3)):
    """DUMB MODEL-RUNNER: image + the CALLER'S prompt → the resident VL's raw text.
    No parsing, no schema, no orchestration — {"text": ..., "model": ...} and done;
    the caller owns the prompt and the parse (empty text = unreadable image or model
    error → caller retries/skips). /see remains the fixed caption contract; this is
    the bare model. Runs INLINE on the event loop (MLX main-thread law), so calls
    naturally serialize — send one at a time. First of the 'dumber endpoints'
    (2026-07-16)."""
    async with _TempImage(image, image_path) as p:
        return eye().vl(p, prompt, max_tokens=max_tokens, temperature=temperature)


@app.post("/see_embed")
async def see_embed(image: Optional[UploadFile] = File(None),
                    image_path: Optional[str] = Form(None),
                    max_tokens: int = Form(320),
                    resident: bool = Form(False)):
    """image → caption + segmentable objects AND the recall vector, in ONE image
    load (the see-pass + embed fused). The contract for #111 (the embed gap): a
    landed render needs a blob+vector PAIR or the Pool walker skips it. Folding
    embed into see makes the perception ATOMIC at the call boundary — the caller
    (the Rust pool worker) writes BOTH the see XMP and the .npy sidecar, or
    NEITHER. Two separate /see + /embed calls re-open the partial-failure window
    (see ok, embed dies → an orphan caption-but-no-vector Moment, the exact #111
    shape). One call, one image open, both perceptions returned together.

    Still the "eye returns, caller writes" contract: this route does NOT touch
    disk — it returns {caption, …see fields…, vector, dim}; the worker derives
    the vector sidecar path (pool/vectors/<index-id>/<rel>.npy) and writes it.
    The vector is 1-D float32, unit-norm (the embed model normalizes — verified
    ‖v‖≈1.0; np.save it straight, no reshape/normalize). See vector_path_for in
    the Pool walker for the sidecar derivation."""
    async with _TempImage(image, image_path) as p:
        # The atomic see+embed gate + its THREE-outcome contract (#116/#117) now lives
        # in Eye.see_embed() — the single Python source so /see_embed AND /run classify
        # identically (no dual-builder drift). This route only TRANSLATES the three
        # outcomes to HTTP (transport stays at the edge; the Eye object is web-free):
        #   SeePassError → 503 Retry-After  (transient cold-VL — worker retries)
        #   {}           → 422              (degenerate/non-image — worker skips)
        #   fused dict   → 200              (caption + objects + vector; both or neither)
        try:
            result = eye().see_embed(p, max_tokens=max_tokens, resident=resident)
        except SeePassError as ex:
            # transient — tell the caller to retry, don't strand the render.
            raise HTTPException(503, f"see-pass transient failure (retry): {ex}",
                                headers={"Retry-After": "5"})
        if not result:
            raise HTTPException(422, "see-pass returned no caption (degenerate/non-image); "
                                     "embed skipped — write NEITHER (see+embed are atomic)")
        return result


def _provenance(kind: str) -> dict:
    """model/precision/provider for one local answer, the same three fields a remote
    percept node stamps, so a caller never mixes vectors from different builds unawares."""
    e = eye()
    if kind == "embed":
        m = str(e.embed_model)
        return {"model": m, "precision": "8bit-mlx" if "8bit" in m else "mlx",
                "provider": "local"}
    if kind == "sam3":
        m = str(getattr(e, "sam3_checkpoint", None) or "facebook/sam3")
        return {"model": m, "precision": "8bit-mlx" if "8bit" in m else "mlx",
                "provider": "local"}
    device = str(config.get("pose", "device") or "cpu")
    return {"model": "rtmlib/RTMW-x-l", "precision": f"onnx-{device}", "provider": "local"}


@app.post("/embed")
async def embed(image: Optional[UploadFile] = File(None),
                image_path: Optional[str] = Form(None),
                text: Optional[str] = Form(None)):
    """One recall vector (2048-d, L2-normalized by the embed model): image alone, text
    alone, or image AND text embedded jointly in one input, the same as a percept node.
    Text never silently wins over an image."""
    if image is None and not image_path:
        if not text:
            raise HTTPException(400, "image or text required")
        vec = eye().embed({"text": text})
        return {"vector": vec.tolist(), "dim": int(vec.shape[0])} | _provenance("embed")
    async with _TempImage(image, image_path) as p:
        item = {"image": str(p), "text": text} if text else {"image": str(p)}
        vec = eye().embed(item)
        return {"vector": vec.tolist(), "dim": int(vec.shape[0])} | _provenance("embed")


@app.post("/segment")
async def segment(prompts: str = Form(...),
                  image: Optional[UploadFile] = File(None),
                  image_path: Optional[str] = Form(None),
                  confidence: float = Form(0.4),
                  polygon_verts: int = Form(16)):
    """image + comma-separated prompts → grounded regions (no masks over HTTP)."""
    prompt_list = [s.strip() for s in prompts.split(",") if s.strip()]
    async with _TempImage(image, image_path) as p:
        regions = eye().segment(str(p), prompt_list, confidence=confidence,
                                polygon_verts=polygon_verts, with_mask=False)
        return {"regions": regions} | _provenance("sam3")


@app.post("/move")
async def move(text: str = Form(...), frames: int = Form(60),
               rewrite_host: Optional[str] = Form(None),
               out_dir: Optional[str] = Form(None)):
    """text → OpenPose skeleton frames. Returns artifact PATHS (frames live on the
    server's disk; the caller fetches/streams them as needed)."""
    try:
        return eye().move(text, frames=frames, rewrite_host=rewrite_host,
                          out_dir=out_dir)
    except CapabilityUnconfiguredError:
        raise                         # paths.hy_motion_spike unset: 503, not a 500
    except Exception as e:
        raise HTTPException(500, f"move failed: {type(e).__name__}: {e}")


@app.post("/see_pose")
async def see_pose(image: Optional[UploadFile] = File(None),
                   image_path: Optional[str] = Form(None),
                   with_keypoints: bool = Form(True)):
    """image → skeleton PNG (b64) + COCO-WholeBody-133 keypoints. Runs LOCAL RTMW
    (rtmlib/onnxruntime) in-process — fully on-device, no forge dependency."""
    async with _TempImage(image, image_path) as p:
        out = eye().see_pose(str(p), with_keypoints=with_keypoints)
        return out | _provenance("pose") if out else out


@app.post("/generate_text")
async def generate_text(prompt: str = Form(...), max_tokens: int = Form(256),
                        no_think: bool = Form(True),
                        system: Optional[str] = Form(None)):
    """plain text generation: the local model server (vlm.local.url) when
    vlm.local.enabled, else the resident text LLM. No fallback between them: with
    vlm.local enabled and its server down this answers 503; a request that server
    refuses answers 422 with its body.

    `system` is a ONE-OFF for the iprompt tool test (2026-08-20): it rides
    the chat template as a TRUE system role, which an external composer needs —
    inlined instructions get echoed back instead of followed (the Day-82 compose
    regression, see eye.generate_text). No Iris-internal caller uses it. REMOVE
    the param if iprompt is retired or goes standalone (its own mlx_lm load) —
    tracked as a task; do not let it grow more callers.

    PRIVACY NOTE (why iprompt can use this at all): nothing on this path logs
    request bodies — uvicorn's access line is method+path+status only, so prompts
    never land in iris.log."""
    return {"text": eye().generate_text(prompt, system=system,
                                        max_tokens=max_tokens,
                                        no_think=no_think)}


@app.post("/compose")
async def compose(brief: dict = Body(...),
                  compose_model: Optional[str] = None,
                  max_tokens: int = 320):
    """brief (JSON) → render request {prompt, loras, dims, compose_model}.
    compose_model (query) names an mlx_lm model to write the scene instead; without
    it the local model server writes when vlm.local.enabled, else the resident text
    model. The returned compose_model is the one that wrote the prompt. The local
    model server down → 503; it refusing the request → 422."""
    return eye().compose(brief, compose_model=compose_model, max_tokens=max_tokens)


@app.post("/compose2")
async def compose2(brief: dict = Body(...),
                   compose_model: str = "mlx-community/Qwen3.5-9B-MLX-8bit",
                   max_tokens: int = 320):
    """EXPERIMENT bench (Day 81) — the SEPARATE compose path for A/B-ing prompt
    writers, off the live /compose. Same brief, swappable mlx_lm model, returns
    metrics (tok_per_s, gen_tokens, load_s, gen_s) for the {model × speed × quality}
    table. Models are cached across calls so the bench loops over briefs cheaply."""
    return eye().compose2(brief, compose_model=compose_model, max_tokens=max_tokens)


# ── THE NETWORK LANE (2026-08-26) ────────────────────────────────────────────
# `def`, NOT `async def`, and that one word is the whole change. FastAPI runs a SYNC
# route on a worker thread; an ASYNC route runs on the single event loop. Every route
# in Iris used to be `async def` doing blocking work inline, which made the whole
# server strictly one-request-at-a-time — a caption blocked the next render and a
# render blocked the next caption.
#
# THE SEAM IS LOCAL-GPU vs NETWORK, not render-vs-model. Render is pure HTTP to the render box
# and touches ZERO GPU on this Mac (verified: eye.render is urllib + PIL, no mx.*). So
# it has no business holding the one lane while it waits on another machine. Captioning,
# embedding, segmenting and composing are MLX and MUST stay on the main thread — MLX
# binds its Metal command stream to the creating thread, and a model call on a worker
# thread dies with an uncatchable C++ abort that kills the daemon (the 9694 crash).
#
# THIS IS THE NARROW VERSION OF THE REVERT. My 7fc1f1b offload moved EVERYTHING off the
# main thread, including MLX, and had to be reverted. The correct split moves only the
# lane that never touches Metal. Same idea, right blast radius.
#
# THE ONE-RENDER LOCK STILL HOLDS. Concurrency here does NOT mean concurrent renders:
# neoforge_proxy's threading.Lock (:296) still admits exactly one GPU job to the render
# server, and a second arrival gets 503 → the caller requeues with no attempt burned.
# That lock is what keeps the render box alive; making it a real threading.Lock rather than an
# accident of the blocking event loop is precisely why this move is now safe.
#
# KNOWN REMAINING LIMIT (task #37, the real service split): the MLX routes are still
# `async def` blocking the event loop, so while a caption runs, a finished render's
# RESPONSE waits for the loop to free even though the render itself already overlapped.
# The GPU work overlaps; the handoff still queues. Fixing that means running every model
# call on ONE dedicated thread that also LOADS the models (MLX binds to the loader's
# thread — moving execution without moving the load is exactly the 9694 crash again).
# That is a boot-order change, not a one-word change, and it is not tonight's.
@app.post("/render")
def render(req: dict = Body(...)):
    """render request → PNG (base64) + provenance receipt. The headless paint pass
    (SPIKE Day 79) — self-contained forge sdapi, NO copia, NO UI armed-tray read.
    LoRAs come ONLY from req['loras'] (conversational sends [] → base). Body:
    {prompt, loras?, dims?:[w,h], steps?, seed?, guidance?, negative?, sampler?,
    reference_b64?, reference_strength?, render_url?}. Returns {png_b64, width,
    height, provenance}. provenance (#135) = forge's RESOLVED receipt (genModel,
    genModelHash, genSeed, genSteps, genGuidance, genSampler, genLoras) so the
    caller stamps the honest model/seed instead of forge's 'schnell' fallback."""
    import base64 as _b64
    # required-field validation → 422 TERMINAL (the request is wrong, not the
    # backend). A KeyError here would surface as a 500, which the worker reads as
    # TRANSIENT and would requeue forever — a malformed ticket must FAIL, not wait.
    prompt = req.get("prompt")
    if not prompt or not str(prompt).strip():
        raise HTTPException(422, "render needs a non-empty `prompt`")

    # ── DUAL-READ (render-payload respec, 2026-07-11, docs/2026_07_11_RENDER_PAYLOAD_SPEC.md) ──
    # copia is migrating to an sdapi-NATIVE payload (steps/cfg_scale/sampler_name/width/height
    # scalars/...). During migration, /render reads sdapi-native if present, ELSE falls back to
    # the OLD field names. This makes the cutover ORDER-INDEPENDENT: an old-shape ticket still
    # renders via fallback, a new-shape ticket via native — any sequence of (copia cuts / eye
    # flips / queue drains) is safe. No timing-coordinated flip (the failure class that birthed
    # this respec). TEMPORARY — delete the .get(old) fallbacks once the queue holds only
    # sdapi-native tickets and a real render is proven. NB: absent → None → omitted downstream
    # (never null on the wire — steps:null 500-crashes NeoForge).
    def _pick(native, old=None):
        v = req.get(native)
        return v if v is not None else (req.get(old) if old else None)

    # width/height: sdapi-native SCALARS, else the old dims:[w,h] array.
    _dims = req.get("dims")
    width = _pick("width") if req.get("width") is not None else (_dims[0] if _dims else None)
    height = _pick("height") if req.get("height") is not None else (_dims[1] if _dims else None)
    steps      = _pick("steps")                                  # same name both shapes
    cfg_scale  = _pick("cfg_scale")                              # same name both shapes
    guidance   = _pick("distilled_cfg_scale", "guidance")        # native distilled_cfg_scale, old guidance
    sampler    = _pick("sampler_name", "sampler")                # native sampler_name, old sampler
    negative   = _pick("negative_prompt", "negative")            # native negative_prompt, old negative
    seed       = _pick("seed")                                   # same
    batch_size = _pick("batch_size")                             # native-only (no old equivalent)
    scheduler  = _pick("scheduler")                              # native-only, NEW
    n_iter     = _pick("n_iter")                                 # native-only, NEW

    # ON A WORKER THREAD (2026-08-26) — this route is sync `def`, see the block above it.
    # eye.render is pure HTTP to the render box with zero MLX, so it is safe off the main thread
    # and has no business blocking it for ~18s while another machine does the work.
    # /health and the perception routes now stay answerable during a render.
    pngs, provenance = eye().render(
        prompt,
        loras=req.get("loras"),
        width=int(width) if width is not None else None,
        height=int(height) if height is not None else None,
        steps=steps,
        seed=seed,
        guidance=guidance,
        negative=negative,
        sampler=sampler,
        cfg_scale=cfg_scale,
        batch_size=batch_size,
        scheduler=scheduler,
        n_iter=n_iter,
        reference_b64=req.get("reference_b64"),
        reference_strength=_pick("denoising_strength", "reference_strength"),
    )
    # ── BATCH RESPONSE (2026-08-26) ──────────────────────────────────────────
    # `images` is the real shape: EVERY png the forge produced, in its order. A batch
    # request (batch_size / n_iter) returns >1 and the CALLER splits them — Horae hands
    # each image to Pool separately, so Iris never has to know how a batch is divided.
    #
    # `png_b64` stays as images[0], and is NOT deprecated-by-stealth: iprompt and any
    # single-render caller reads it, and silently changing a live response shape is the
    # kind of cutover that fails at 3am on someone else's machine. Both keys, one
    # source, no flag day — a single-image render's response is byte-identical to what
    # it was before this change.
    # ── `info` — FORGE'S OWN BLOB, VERBATIM (2026-08-26) ──────────────────────────
    # Iris does not interpret it, split it, reorder it, or derive anything from it.
    # It is what the render server said, handed over unchanged. Batches report one
    # seed per image in here (all_seeds); reading that is the caller's job. Anything
    # Iris computed in between would be a third version of the truth nobody asked
    # for. A gateway that edits the payload is not a gateway.
    #
    # So: consumers read `info` and decide for themselves. `provenance` remains the
    # pre-existing re-keyed receipt /run depends on — untouched, and NOT extended.
    return {"images": [_b64.b64encode(p).decode("ascii") for p in pngs],
            "png_b64": _b64.b64encode(pngs[0]).decode("ascii"),   # == images[0]
            "count": len(pngs),
            "info": provenance.get("_forge_info"),                # forge's own, verbatim
            # forge's RESOLVED dims (provenance) are authoritative; may be None if caller sent none.
            "width": int(provenance.get("width") or (width or 0)),
            "height": int(provenance.get("height") or (height or 0)),
            "provenance": provenance}


@app.post("/upscale")
def upscale(req: dict = Body(...)):          # NETWORK LANE — sync `def`, see /render
    """PNG → upscaled PNG via the forge's learned upscaler (no diffusion). Fills the
    idle GPU window the PoolRenderQueue freed up (Day 81). Body: {image_path, scale?,
    upscaler?}. Same-box: pass a path, the eye reads it. Returns {png_b64, width, height}
    of the upscaled image. The CALLER writes the sidecar (the eye returns, the caller
    writes — the /embed contract). The active render server is resolved by neoforge_proxy
    (THE ONE sdapi interface) — no per-call URL override."""
    import base64 as _b64
    from PIL import Image
    import io as _io
    image_path = req["image_path"]
    src = open(image_path, "rb").read()
    # INLINE on the main thread (see /render + /run): not offloaded — the render/upscale
    # path shares the one-GPU lock and the see tail is MLX (main-thread-only).
    out = eye().upscale(
        src,
        scale=float(req.get("scale", 2.0)),
        upscaler=req.get("upscaler", "ESRGAN"),
    )
    w, h = Image.open(_io.BytesIO(out)).size
    return {"png_b64": _b64.b64encode(out).decode("ascii"),
            "width": int(w), "height": int(h)}


@app.post("/blink")
async def blink(req: dict = Body(...)):
    """Stamp fields into a PNG's copia: XMP → return its cid. The universal stamp
    (Iris commits the Moment into the pixels). Body: {image_path, fields:{...}}.
    List values ride as rdf:Bag, scalars flat. CID-gated. Same-box: pass a path."""
    image_path = req["image_path"]
    fields = req.get("fields") or {}
    cid = eye().blink(image_path, fields)
    return {"cid": cid, "image_path": image_path}


@app.post("/record_regions")
async def record_regions(req: dict = Body(...)):
    """Stamp SAM3 regions into a PNG as Sam3Region RDF objects (the segment
    see-pass WRITE side). Body: {image_path, regions:[{prompt|descriptor, bbox,
    score, polygon}, ...]}. Mints Sam3Region:<descriptor>/<NN>, rides copia:hasRegionId
    (v0.16 — the pixel-evidence channel, NOT copia:depictsId; Id suffix per
    ontology 0.28), each region its own
    rdf:Description. CID-gated. Returns {cid, image_path, regions: <count>}. Decoupled
    from copia — the eye records what it segments."""
    image_path = req["image_path"]
    regions = req.get("regions") or []
    cid = eye().record_regions(image_path, regions)
    return {"cid": cid, "image_path": image_path, "regions": len(regions)}


@app.post("/record_pose")
async def record_pose(req: dict = Body(...)):
    """Stamp see_pose keypoints into a PNG as PoseDetection RDF objects (the pose
    see-pass WRITE side, keypoints half). Body: {image_path, pose_result:{keypoints:
    [...], skeleton_png_b64?}, detector?, sidecar_rel?}. One PoseDetection:<NN> per
    person (multi-person natural). Keypoints-only — the SKELETON bytes are the
    caller's job (same as /embed: eye returns, caller writes the sidecar). CID-gated.
    Returns {cid, image_path, poses: <count>}."""
    image_path = req["image_path"]
    pose_result = req.get("pose_result") or {}
    detector = req.get("detector") or "dw_openpose_full"
    sidecar_rel = req.get("sidecar_rel")
    cid = eye().record_pose(image_path, pose_result, detector=detector,
                            sidecar_rel=sidecar_rel)
    return {"cid": cid, "image_path": image_path,
            "poses": len(pose_result.get("keypoints") or [])}


# ── POST /run — the orchestrator-flip endpoint (Pool↔Iris package contract) ──
#
# THE INVERSION (contract §2.5/§4): today the Pool worker sequences the eye's stage
# primitives (/compose → /render → /see_embed → …). /run flips that: the worker makes
# ONE call with a `mode`, the EYE owns the chain, and returns ONE self-contained bundle
# the worker just files. The stage routes above DON'T go away — /run composes them.
#
# Invariants (all from the contract, all already respected by the eye):
#   1. Dispatch on `mode` ALONE. `origin` is stamp-data — never a branch.
#   2. Everything arrives RESOLVED + DEREFERENCED: brief.must_have is already canon
#      (Pool SPARQL'd the soul graph), source_image carries BYTES not a path. The eye
#      is graph-blind and disk-blind to Pool — it never resolves a chevron, never reads
#      Pool's disk. chevron_raw rides to the STAMP only, never into compose.
#   3. Eye-returns / Pool-writes: /run returns png_b64 + sidecar bytes + stamped_meta;
#      Pool writes every file. The eye stamps XMP into a PNG IT owns (a tempfile in the
#      eye's own scratch — NOT Pool's disk), reads the final stamped bytes back, returns
#      them. The cid is computed from those final returned bytes (the §6 cid-agreement
#      seam: must equal Pool's land_png hash of the same bytes).

# The brief-adapter (confirmed w/ Selkie, contract §2.5): the spec brief{} is NOT 1:1
# with eye.compose()'s brief. The split in brief{} IS the compose-vs-stamp split —
# must_have feeds the PROMPT (resolved canon); scene_fields + chevron_raw feed the STAMP
# (they describe/attribute the Moment). compose() has no scene_fields arg BY DESIGN.
def _compose_brief_from_spec(brief: dict, render_opts: dict) -> dict:
    """spec brief{} → eye.compose()'s brief shape. Pass must_have + prev_seen; fold
    dims/loras from render_opts. NEVER pass scene_fields (→ stamp) or chevron_raw (→
    stamp; re-injecting the raw chevron into compose would re-open the containment hole
    — must_have already IS the resolved canon)."""
    cb = {"must_have": brief.get("must_have")}
    if brief.get("prev_seen"):
        cb["prev_seen"] = brief["prev_seen"]
    if render_opts.get("dims"):
        cb["dims"] = render_opts["dims"]
    if render_opts.get("loras"):
        cb["loras"] = render_opts["loras"]
    return cb


def _stamp_fields_from_brief(brief: dict) -> dict:
    """The brief's STAMP half: scene_fields (depictsId/place/...) + chevron_raw (as
    chevronString, provenance-only). These go to blink(), never to compose()."""
    fields = dict(brief.get("scene_fields") or {})
    if brief.get("chevron_raw"):
        fields["chevronString"] = brief["chevron_raw"]
    return fields


def _render_opts_from_pkg(pkg: dict) -> dict:
    """DUAL-READ the render settings (respec, 2026-07-11) → the `render_opts` shape the
    four render-producing handlers already consume. THE ONE seam-delete point.

    copia's new payload rides as an OPAQUE sdapi-native dict at `pkg["render_payload"]`
    (Door stores verbatim, worker forwards the whole payload blob → arrives here nested).
    Its keys are sdapi-verbatim: {steps, cfg_scale, distilled_cfg_scale, width, height,
    sampler_name, scheduler, seed, batch_size, n_iter, negative_prompt, loras}. The old
    path is a flat `render_opts` dict with Iris' OWN spellings ({sampler, guidance, dims}).

    Precedence (spec §Precedence): render_payload WINS when present (the complete forward
    object); else fall back to render_opts; else {}. Order-INDEPENDENT — copia can cut over
    whenever, this reads either shape (the migration-safety property, [[render-payload-sdapi-native]]).

    This normalizes render_payload's native names into the render_opts keys the handlers +
    _render() + eye.render() already read (sampler_name→sampler, distilled_cfg_scale→guidance,
    negative_prompt→negative, width/height scalars→dims:[w,h]); every other native key is a
    verbatim passthrough (cfg_scale/scheduler/n_iter/batch_size/steps/seed/loras) — those
    already ride to eye.render() under their own names. NEVER mints a default for an absent
    key (only-set-keys ride, [[feedback_no_mid_pipeline_defaults]]); no `null` is emitted
    (a null steps 500-crashes NeoForge). i2i source-native-dims override still wins eye-side."""
    # The worker forwards copia's payload blob to /run; render_payload arrives either as a
    # TOP-LEVEL key of the /run body OR nested one level under a `payload` wrapper, depending
    # on how the worker spreads the ticket. Read BOTH so the fix is correct regardless of the
    # worker's nesting (removes a coordination round-trip; confirmed harmless either way).
    rp = pkg.get("render_payload")
    if not isinstance(rp, dict) or not rp:
        nested = pkg.get("payload")
        if isinstance(nested, dict):
            rp = nested.get("render_payload")
    if not isinstance(rp, dict) or not rp:
        return pkg.get("render_opts") or {}
    # sdapi-native → render_opts-shape. Copy only keys the payload actually SET (absent =
    # sdapi's own default holds; never inject one here). Names Iris reads under an old
    # spelling get mapped; everything else passes through verbatim (already sdapi-native).
    opts: dict = {}
    _RENAME = {"sampler_name": "sampler",
               "distilled_cfg_scale": "guidance",
               "negative_prompt": "negative"}
    for k, v in rp.items():
        if v is None:
            continue                      # never carry a null forward (NeoForge 500 on null steps)
        if k in ("width", "height"):
            continue                      # folded into dims below (sdapi scalars → Iris' [w,h])
        opts[_RENAME.get(k, k)] = v       # mapped name if Iris reads an old spelling, else verbatim
    w, h = rp.get("width"), rp.get("height")
    if w is not None and h is not None:
        opts["dims"] = [int(w), int(h)]   # the handlers unpack dims[0/1]→width/height scalars
    return opts


@app.post("/run")
async def run(pkg: dict = Body(...)):
    """The orchestrator endpoint — dispatch on `mode`, run the chain, return the §4
    bundle. SCAFFOLD (Day 92, m3rc): structure + envelope parse + the six-mode dispatch
    skeleton + the brief-adapter. The per-mode chain bodies + bundle assembly + the
    stamp-to-eye-tempfile mechanics are the live-pairing work (Selkie on mode→chain +
    stamped_meta cross-gaze assembly; the cid-agreement seam pinned with w4r3z, §6)."""
    # THE TWO AXES (descriptive names only): a package carries a MODE
    # (the verb the eye RUNS: compose_render_see / render_see / img2img / raw / see_only /
    # recaption_embed) and an ORIGIN (the provenance STAMPED on the output Moment:
    # direct-prompt / conversational / composed-chevron / ...). The eye dispatches on
    # MODE ALONE; origin is stamp-data, never a dispatch branch (invariant #1). `mode`
    # is the canonical (and only) wire field the Door sends.
    mode = pkg.get("mode")
    origin = pkg.get("origin")
    # DUAL-READ (respec, 2026-07-11): render_payload (sdapi-native, opaque copia blob) WINS;
    # else the old flat render_opts. Normalized to the render_opts shape all four handlers +
    # _render() already consume — the ONE seam-delete point. See _render_opts_from_pkg.
    render_opts = _render_opts_from_pkg(pkg)

    # /run REQUEST log — the mode-dispatch instrument (the access log only shows the STATUS,
    # not WHICH mode arrived or WHY a 422 fired, so a producer sending the wrong mode was
    # invisible). Logs: incoming mode, origin (echoed, not dispatched — invariant #1), and
    # which payload fields are present (prompt/brief/composeText/source_image) so a
    # "renders but ignores my direct prompt" / "422 unknown mode" bug is legible at a glance.
    _present = [k for k in ("prompt", "brief", "composeText", "raw_request", "source_image",
                            "set_id")
                if pkg.get(k)]
    print(f"run: mode={mode!r} origin={origin!r} fields={_present}", file=sys.stderr)
    if not mode:
        print("run: REJECT 400 — missing `mode`", file=sys.stderr)
        raise HTTPException(400, "package missing required `mode` (the dispatch verb)")

    # NOTE: update_meta is deliberately NOT here — it's the origin-less maintenance mode
    # where Pool writes XMP directly and the eye is NEVER called. Accepting it would mean
    # a handler-less 500. It lives only on the Pool/Door mode enum (contract doc §4).
    _MODES = {"compose_render_see", "render_see", "img2img", "raw",
              "see_only", "recaption_embed"}
    if mode not in _MODES:
        print(f"run: REJECT 422 — unknown mode {mode!r} (known: {sorted(_MODES)})",
              file=sys.stderr)
        raise HTTPException(422, f"unknown mode {mode!r} (known: {sorted(_MODES)})")

    e = eye()
    # THREADING RULE (2026-07-11): MLX NEVER runs off the main thread. MLX binds its
    # Metal command stream to the thread that created it; running a gaze on a rotating
    # asyncio.to_thread worker → `libc++abi: There is no Stream(gpu, N) in current thread`
    # → HARD process kill (an uncaught C++ error bypasses Python try/except). Every /run
    # mode runs INLINE on the main thread where the models live. The render lane lives
    # in the door process now, so this blocks only other gazes.
    if mode == "compose_render_see":
        return _run_compose_render_see(e, pkg, render_opts)
    if mode == "render_see":
        return _run_render_see(e, pkg, render_opts)
    if mode == "img2img":
        return _run_img2img(e, pkg, render_opts)
    if mode == "raw":
        return _run_raw(e, pkg, render_opts)
    if mode in ("see_only", "recaption_embed"):
        return _run_see_pixels(e, mode, pkg)
    raise HTTPException(500, f"mode {mode!r} passed validation but has no handler")


def _assemble_render_bundle(e: "Eye", mode: str, pkg: dict, png: bytes, provenance: dict,
                            stamp_fields: dict, dims, stage_status: dict,
                            *, do_seg: bool = True, do_pose: bool = True) -> dict:
    """Shared §4 bundle assembly for every RENDER-producing mode (compose_render_see,
    render_see, img2img, raw). Takes the rendered PNG bytes + provenance, runs the
    see+stamp tail, shapes the bundle. Eye stamps into its OWN tempfile, returns bytes;
    Pool writes (containment). moment_id = sha256(final file bytes) — the §6.1 seam."""
    import base64 as _b64

    # ── PACKAGE-LEVEL STAMP FIELDS — read HERE, once, for every render mode ─────
    # `pkg` is required-positional on purpose. This is the ONE funnel all four
    # render-producing modes pass through, so a package field that belongs on the
    # Moment gets read once instead of at each caller. Doing it per-caller is a
    # convention; doing it here is a structure — and the difference is not academic:
    # set_id was already handled at three call sites in th34's inventory and _run_raw
    # was missed, because raw passes its stamp_fields as a bare `{}` inline and never
    # matched a `stamp_fields =` grep. A fifth mode added later would forget the same
    # way. With pkg required, forgetting is a TypeError at import-time-ish (loud),
    # never a silently unstamped field.
    #
    # RELAY, NOT MINT (the eye's governing law): the key is the ontology's spelling
    # and the value is the caller's, untouched. Pool's walker resolves XMP localnames
    # to predicate IRIs VERBATIM (no fold table), so `inSetId` → copia:inSetId and any
    # other spelling silently misses the ontology-derived ingest gate.
    #   copia:inSetId — ObjectProperty, copia.ttl:1237, subPropertyOf inGroupId.
    #   Declared multi-valued (a Moment may join several Sets); stamping the single
    #   string the package carries is the correct v1 — one set per burst is all
    #   coquette mints today.
    # Absence stays absence: no set_id on the package → no key stamped, never "".
    if pkg.get("set_id"):
        stamp_fields = {**stamp_fields, "inSetId": pkg["set_id"]}

    stage_status["render"] = "ok"
    bundle_meta, sidecars, moment_id, final_png = _see_and_stamp(
        e, png, stamp_fields, provenance, stage_status, do_seg=do_seg, do_pose=do_pose)
    return {
        "moment_id": moment_id,
        # which_mode = the §4 bundle field telling the worker WHICH mode the eye ran.
        # (Descriptive names only, 2026-07-06.) This is a WIRE field the worker
        # reads; W4R3Z's reader must match — informed.
        "which_mode": mode,
        "image": {"png_b64": _b64.b64encode(final_png).decode("ascii"),
                  # forge's RESOLVED dims (provenance) are authoritative; dims is only a
                  # fallback and may be None now (caller sent no dims → forge default won).
                  "width": int(provenance.get("width") or (dims[0] if dims else 0)),
                  "height": int(provenance.get("height") or (dims[1] if dims else 0))},
        "sidecars": sidecars,
        "stamped_meta": bundle_meta,
        "stage_status": stage_status,
    }


def _run_compose_render_see(e: "Eye", pkg: dict, render_opts: dict) -> dict:
    """The richest chain: compose → render → stamp → see+embed → segment → pose."""
    brief = pkg.get("brief")
    compose_text = pkg.get("composeText")
    if not brief and not compose_text:
        raise HTTPException(422, "compose_render_see needs `brief` or `composeText`")

    # COMPOSE — write the prompt. must_have is RESOLVED canon → the prompt; scene_fields
    # + chevron_raw are STAMP data (never compose) — the brief-adapter split.
    if brief:
        composed = e.compose(_compose_brief_from_spec(brief, render_opts))
    else:
        composed = e.compose({"conversation": compose_text,
                              "dims": render_opts.get("dims"),
                              "loras": render_opts.get("loras")})
    prompt = composed["prompt"]
    loras = composed.get("loras") or render_opts.get("loras") or []
    dims = composed.get("dims") or render_opts.get("dims")   # None → forge's own default wins

    # i2i-as-field (§1): Pool derefs the optional i2i_source_img cid → source_image.bytes.
    # Present → render-from-pixels; absent → from scratch. _render owns the branch + the
    # pixelSource provenance stamp (keyed off field-present, never mode==img2img).
    source_image = pkg.get("source_image")
    png, provenance = _render(e, prompt, loras, dims, render_opts,
                              source_image, pkg.get("strength"))
    # promptModel (v0.9.2, copia: home, scalar): the model that COMPOSED the prompt —
    # a fact only the compose lanes know (render lanes use a verbatim prompt, no composer).
    # Distinct from genModel (the diffusion backend). composed carries it (eye.py:1393).
    if composed.get("compose_model"):
        provenance = dict(provenance)
        provenance["promptModel"] = composed["compose_model"]
    stamp_fields = _stamp_fields_from_brief(brief) if brief else {}
    return _assemble_render_bundle(e, "compose_render_see", pkg, png, provenance,
                                   stamp_fields, dims, {})


def _run_render_see(e: "Eye", pkg: dict, render_opts: dict) -> dict:
    """render(prompt) VERBATIM → stamp → see+embed → segment → pose. NO compose — the
    prompt is the caller's exact diffusion string.

    Two callers, ONE lane:
      • direct-prompt (#127): a bare prompt string, no chevron/scene_fields.
      • DIRECT-CHEVRON: Pool EXPANDED the chevron → the diffusion prompt UPSTREAM (before the
        Door), so `prompt` is already the finished string — we render it verbatim, NO compose,
        Iris stays chevron-blind. The stamp data rides TOP-LEVEL (W4R3Z-confirmed wire, not a
        brief): pkg["chevron"] = raw chevron → chevronString; pkg["scene_fields"] → spread onto
        XMP identically to composed. Direct-chevron = composed-chevron minus compose(): same
        chevronString + scene_fields stamp, but the prompt is pre-expanded not composed.

    i2i-as-field (§1): an optional i2i_source_img (Pool deref'd → source_image.bytes)
    turns this into render-from-pixels with the verbatim prompt — no separate mode."""
    prompt = pkg.get("prompt")
    if not prompt:
        raise HTTPException(422, "render_see needs `prompt`")
    dims = render_opts.get("dims")   # None → forge's own default wins
    source_image = pkg.get("source_image")
    png, provenance = _render(e, prompt, render_opts.get("loras") or [], dims,
                              render_opts, source_image, pkg.get("strength"))
    # STAMP the chevron + scene_fields exactly like compose_render_see — the ONLY difference
    # between the lanes is that we skipped compose(). Direct-chevron carries the stamp data at
    # the TOP LEVEL of the package (NOT in a brief — W4R3Z-confirmed wire shape, serve.rs
    # fold_input_fields + flat to_package): pkg["chevron"] = raw chevron string (literal, not
    # renamed) → chevronString; pkg["scene_fields"] = the scene object (depictsId/place/
    # chevronDirection/…, chevron-derived on the direct path) → spread onto XMP identically to
    # composed. A bare direct-PROMPT has neither → {} (nothing to stamp), same as before.
    stamp_fields = dict(pkg.get("scene_fields") or {})
    if pkg.get("chevron"):
        stamp_fields["chevronString"] = pkg["chevron"]
    return _assemble_render_bundle(e, "render_see", pkg, png, provenance, stamp_fields, dims, {})


def _run_img2img(e: "Eye", pkg: dict, render_opts: dict) -> dict:
    """render-FROM-PIXELS (source_image as the latent seed) → full see+stamp tail.
    Echoes pixel_source_cid into stamped_meta.provenance so Pool writes the
    copia:pixelSource lineage edge (kit-copia v0.15). Composes a prompt from brief/
    composeText if given, else uses a verbatim prompt."""
    src = pkg.get("source_image") or {}
    src_b64 = src.get("bytes")
    if not src_b64:
        raise HTTPException(422, "img2img needs source_image.bytes (the pixel seed)")
    # prompt: brief → compose, composeText → compose, or verbatim prompt
    brief = pkg.get("brief")
    if brief:
        prompt = e.compose(_compose_brief_from_spec(brief, render_opts))["prompt"]
    elif pkg.get("composeText"):
        prompt = e.compose({"conversation": pkg["composeText"]})["prompt"]
    elif pkg.get("prompt"):
        prompt = pkg["prompt"]
    else:
        raise HTTPException(422, "img2img needs one of brief / composeText / prompt")
    dims = render_opts.get("dims")
    pngs, provenance = e.render(          # LIST since 2026-08-26; /run takes [0] (see _render)
        prompt, loras=render_opts.get("loras") or [],
        width=int(dims[0]) if dims else None, height=int(dims[1]) if dims else None,
        steps=render_opts.get("steps"), seed=render_opts.get("seed"),
        guidance=render_opts.get("guidance"), sampler=render_opts.get("sampler"),
        # sdapi-native respec: forward the full native set (see _render). i2i dims are
        # overridden source-native eye-side, but cfg_scale/scheduler/n_iter still ride.
        cfg_scale=render_opts.get("cfg_scale"), scheduler=render_opts.get("scheduler"),
        n_iter=render_opts.get("n_iter"), negative=render_opts.get("negative"),
        batch_size=render_opts.get("batch_size"),
        reference_b64=src_b64,
        reference_strength=pkg.get("strength"),
    )
    # pixel_source_cid lives in PROVENANCE only (Selkie's ruling, Day 92): it IS
    # provenance — a fact about HOW this render was made, exactly like genSeed/genModel.
    # Pool reads stamped_meta.provenance.pixel_source_cid → writes the copia:pixelSource
    # lineage edge (kit-copia v0.15). A top-level copy would split provenance across two
    # homes (the §4 doc example at line 260 contradicts its own line 215 — Selkie's
    # fixing the doc to provenance-only).
    if src.get("cid"):
        provenance = dict(provenance)
        provenance["pixel_source_cid"] = src["cid"]
    stamp_fields = _stamp_fields_from_brief(brief) if brief else {}
    return _assemble_render_bundle(e, "img2img", pkg, pngs[0], provenance, stamp_fields, dims, {})


def _run_raw(e: "Eye", pkg: dict, render_opts: dict) -> dict:
    """render(raw sdapi blob) VERBATIM → FULL see+stamp tail (see+embed+segment+pose).
    The escape hatch is on the INPUT only: the caller's full sdapi request is pushed to
    the forge unchanged (NO compose). The OUTPUT is still a first-class Moment, so it gets
    the same perception tail as every other render-producing mode — a raw render is a
    Moment like any other (2026-06-30: the earlier seg/pose skip was an oversight, not
    design). Path is unchanged: CoPIA → Pool Door → worker → here; `raw` is the prompt/
    settings SHAPE, never a direct-to-forge bypass — Pool still owns the write."""
    raw_request = pkg.get("raw_request")
    if not raw_request:
        raise HTTPException(422, "raw needs `raw_request` (the sdapi blob)")
    prompt = raw_request.get("prompt", "")
    # raw = sdapi passthrough: honor ONLY what the caller set; unset w/h/steps → OMIT so the
    # forge's own defaults win (no code-minted 1024/8). dims is None when the caller sent none.
    dims = [raw_request["width"], raw_request["height"]] if (
        raw_request.get("width") and raw_request.get("height")) else None
    # raw_request is an sdapi-native blob (the escape hatch) → map native field names to
    # e.render's kwargs (sampler_name→sampler, distilled_cfg_scale→guidance,
    # negative_prompt→negative), passing through only keys the caller SET (unset → OMIT,
    # forge default holds). Accept the OLD spellings too for any legacy raw caller.
    pngs, provenance = e.render(          # LIST since 2026-08-26; /run takes [0] (see _render)
        prompt, loras=raw_request.get("loras"),
        width=raw_request.get("width"), height=raw_request.get("height"),
        steps=raw_request.get("steps"), seed=raw_request.get("seed"),
        guidance=raw_request.get("distilled_cfg_scale", raw_request.get("guidance")),
        sampler=raw_request.get("sampler_name", raw_request.get("sampler")),
        cfg_scale=raw_request.get("cfg_scale"),
        scheduler=raw_request.get("scheduler"),
        n_iter=raw_request.get("n_iter"),
        batch_size=raw_request.get("batch_size"),
        negative=raw_request.get("negative_prompt", raw_request.get("negative")),
    )
    return _assemble_render_bundle(e, "raw", pkg, pngs[0], provenance, {}, dims, {})


def _run_see_pixels(e: "Eye", mode: str, pkg: dict) -> dict:
    """see_only + recaption_embed — pixels ALREADY exist (Pool dereferenced the cid/
    inbox → source_image.bytes). NO render. see_only runs the full perceive (see+embed
    +seg+pose) and MINTS a Moment; recaption_embed is see+embed ONLY (refresh-in-place)
    and ASSERTS returned_cid == input cid (same pixels in/out → a mismatch = the bytes
    got mangled in transit, a real bug caught loud). The MINT vs UPDATE fork is POOL-side
    (it knows the cid is new vs existing); the eye does the same thing either way."""
    import base64 as _b64
    src = pkg.get("source_image") or {}
    src_b64 = src.get("bytes")
    if not src_b64:
        raise HTTPException(422, f"{mode} needs source_image.bytes (pixels exist, no render)")
    png = _b64.b64decode(src_b64)
    do_seg = do_pose = (mode == "see_only")   # recaption_embed: see+embed ONLY
    stage_status: dict = {"render": "skipped"}
    bundle_meta, sidecars, moment_id, _final = _see_and_stamp(
        e, png, {}, {}, stage_status, do_seg=do_seg, do_pose=do_pose)

    # DEGENERATE-SEE for a PURE-SEE mode → 422 terminal (the §6 seam, w4r3z's ruling):
    # there is NO render to keep, so a degenerate see means the operation produced
    # NOTHING — surface it like standalone /see_embed (the #116/#117 contract: worker
    # writes neither, skips, no retry). (Render modes differ: they carry the miss in the
    # bundle + keep the un-captioned pixels — that's handled in _see_and_stamp/the render
    # bundlers, NOT here.) A SeePassError (transient) already propagates from _see_and_stamp
    # → /run 503; this only catches the degenerate {} → "miss:degenerate".
    if stage_status.get("see", "").startswith("miss:"):
        raise HTTPException(422, f"{mode}: see-pass degenerate/non-image — nothing to keep "
                                 f"(no render to fall back on); terminal skip")

    # CONTRACT NOTE (recaption_embed, flagged to Selkie/w4r3z): "refresh-in-place, no new
    # cid" CANNOT mean file-byte cid equality. _see_and_stamp re-writes the XMP (new
    # caption) → the FILE bytes change → sha256(file bytes) != the input cid by design of
    # file-byte content-addressing. So the eye echoes the INPUT cid as the Moment identity
    # (Pool updates that existing Moment's caption+vector in place; the pixels — and thus
    # the PIXEL cid blink's gate guards — are unchanged). The free correctness check that
    # DOES hold is the pixel cid (Selkie's intent), not the file-byte cid; pinning that is
    # the §6 recaption seam to settle with w4r3z. For now: trust the input cid as identity.
    if mode == "recaption_embed":
        if src.get("cid"):
            moment_id = src["cid"]   # identity is the existing Moment's; no new blob
        return {"moment_id": moment_id, "which_mode": mode,   # §4 bundle wire field
                "sidecars": sidecars, "stamped_meta": bundle_meta,
                "stage_status": stage_status}
    return {
        "moment_id": moment_id,
        "which_mode": mode,   # §4 bundle wire field (which mode the eye ran)
        # no `image` — pixels already exist in Pool (see_only mints from the cid,
        # recaption refreshes in place). The contract: render kinds carry pixels back,
        # see-only kinds do not.
        "sidecars": sidecars,
        "stamped_meta": bundle_meta,
        "stage_status": stage_status,
    }


def _render(e: "Eye", prompt: str, loras: list, dims, render_opts: dict,
            source_image: dict | None = None, strength: float | None = None):
    """The shared text→PNG render call (compose_render_see + render_see). Returns
    (png_bytes, provenance).

    i2i-AS-FIELD (§1, 2026-06-30): if `source_image` carries bytes, this renders
    FROM-PIXELS (the source is the latent seed) instead of from scratch — the branch
    keys off FIELD-PRESENT, not a separate `img2img` mode (the img2img mode is being
    retired; this is the present-or-not branch lifted out of the old _run_img2img).
    `strength` is the i2i modifier (top-level payload field per the spec, 0=match source /
    1=ignore), valid only with a source. When a source cid is present, pixel_source_cid is
    folded into PROVENANCE only (Selkie's Day-92 ruling) → Pool writes the copia:pixelSource
    edge. The stamp logic NEVER checks the mode — only whether the field was set."""
    src = source_image or {}
    src_b64 = src.get("bytes")
    # eye.render returns a LIST (batch support, 2026-08-26). /run's chains are
    # single-Moment by contract — one render, one caption, one stamp — so this funnel
    # takes the first image. A batch belongs on the /render lane, where the CALLER
    # splits it; folding N images into a chain that stamps one Moment would silently
    # discard N-1 renders. Loud single-take here, real batch there.
    pngs, provenance = e.render(
        prompt, loras=loras,
        width=int(dims[0]) if dims else None, height=int(dims[1]) if dims else None,
        steps=render_opts.get("steps"), seed=render_opts.get("seed"),
        guidance=render_opts.get("guidance"), sampler=render_opts.get("sampler"),
        # sdapi-native respec (2026-07-11): forward the full native set. render_opts is
        # normalized upstream (_render_opts_from_pkg), so these are present whenever copia
        # sent them; absent → e.render OMITS (forge default holds, no code-minted value).
        cfg_scale=render_opts.get("cfg_scale"), scheduler=render_opts.get("scheduler"),
        n_iter=render_opts.get("n_iter"), negative=render_opts.get("negative"),
        batch_size=render_opts.get("batch_size"),
        # i2i branch: present → render-from-pixels; absent → from scratch (e.render
        # ignores reference_b64=None). strength only meaningful when a source is set;
        # unset → OMITTED (forge's own denoise default wins), never a code-minted 0.55.
        reference_b64=src_b64,
        reference_strength=strength if src_b64 else None,
    )
    if src_b64 and src.get("cid"):
        provenance = dict(provenance)
        provenance["pixel_source_cid"] = src["cid"]   # → copia:pixelSource (Pool writes)
    return pngs[0], provenance


def _see_and_stamp(e: "Eye", png: bytes, stamp_fields: dict, provenance: dict,
                   stage_status: dict, *, do_seg: bool, do_pose: bool):
    """The shared perception+stamp tail for every render-producing mode (and, with
    png = the source bytes, for see_only). Against an EYE-OWNED tempfile holding `png`:
    see+embed → (segment) → (pose) → blink ALL fields in one stamp → read final bytes.
    Returns (stamped_meta, sidecars, moment_id, final_png_bytes).

    Best-effort stages (segment, pose) NEVER fail the bundle — a miss is recorded in
    stage_status (ok | skipped | miss:<reason>), never a silent drop. see+embed IS
    load-bearing: a SeePassError propagates (→ /run maps 503), a degenerate {} is
    recorded but still produces a (caption-less) Moment so the render isn't stranded."""
    import base64 as _b64

    stamped_meta: dict = {"provenance": provenance}
    sidecars: list = []

    with _eye_owned_tempfile(png) as ptmp:
        # SEE + EMBED (atomic, the single-sourced contract). NOT wrapped in try/except:
        # a SeePassError MUST propagate (→ /run maps the transient 503); a degenerate {}
        # is returned (not raised), legible in stage_status, never fatal to the bundle.
        seen = e.see_embed(ptmp, resident=True)
        if seen:
            vec = seen.pop("vector", None)
            dim = seen.pop("dim", None)
            stamped_meta["caption"] = seen.get("caption")
            if seen.get("sceneObjects"):
                stamped_meta["sceneObjects"] = seen["sceneObjects"]
            stamped_meta["scene_fields"] = {k: v for k, v in seen.items()
                                            if k.startswith("scene") and k != "sceneObjects"}
            if vec is not None:
                import numpy as _np
                npy = _np.asarray(vec, dtype=_np.float32).tobytes()
                sidecars.append({"tag": "embedding", "sidecar_file_type": "f32_1d",
                                 "dim": int(dim or len(vec)),
                                 "data_b64": _b64.b64encode(npy).decode("ascii")})
                stage_status["see"] = stage_status["embed"] = "ok"
            else:
                stage_status["see"] = "ok"; stage_status["embed"] = "miss:no-vector"
        else:
            stage_status["see"] = "miss:degenerate"; stage_status["embed"] = "skipped"

        # SEGMENT (best-effort): nouns from the caption drive the segment prompts.
        if do_seg:
            nouns = stamped_meta.get("sceneObjects") or []
            if not nouns:
                stage_status["segment"] = "miss:no-nouns"
            else:
                try:
                    regions = e.segment(str(ptmp), nouns)
                    stamped_meta["regions"] = regions
                    stage_status["segment"] = "ok" if regions else "miss:no-regions"
                    # sam3ExtractedAt (v0.9.4, copia: home, scalar): the "we RAN SAM3,
                    # found N regions" marker — set whenever a segment pass completed,
                    # REGARDLESS of N (N=0 is "ran, found nothing", distinct from "never
                    # ran"). Lets re-extraction queries skip already-processed Moments
                    # and distinguish zero-region renders. Only set on a real pass (not on
                    # a no-nouns skip or an exception — those didn't run SAM3).
                    import datetime as _dt
                    stamped_meta["sam3ExtractedAt"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
                except Exception as ex:
                    stage_status["segment"] = f"miss:{type(ex).__name__}"
        else:
            stage_status["segment"] = "skipped"

        # POSE (best-effort): local RTMW. Skeleton PNG → a sidecar; keypoints → stamp.
        if do_pose:
            try:
                pose = e.see_pose(str(ptmp))
                if pose and pose.get("keypoints"):
                    stamped_meta["pose"] = {"keypoints": pose["keypoints"]}
                    if pose.get("skeleton_png_b64"):
                        sidecars.append({"tag": "pose/dw_openpose_full",
                                         "sidecar_file_type": "png",
                                         "data_b64": pose["skeleton_png_b64"]})
                    stage_status["pose"] = "ok"
                else:
                    stage_status["pose"] = "miss:no-pose"
            except Exception as ex:
                stage_status["pose"] = f"miss:{type(ex).__name__}"
        else:
            stage_status["pose"] = "skipped"

        # STAMP — blink ALL collected fields into the XMP in ONE pass (the Moment born
        # complete), then record_* for regions/pose. blink()'s pixel-cid return is the
        # INTEGRITY gate (IDAT-untouched proof) — we keep that gate but do NOT use its
        # value as moment_id. See the §6.1 cid note below.
        #
        # GUARD: only stamp on a SUCCESSFUL see. If the see degenerated (non-image or VL
        # garbage), there's nothing to stamp — and a non-image would crash blink's
        # Image.open. Render kinds still return their real pixels un-stamped + the
        # see:"miss" in stage_status (land-with-miss); pure-see kinds turn the miss into a
        # 422 at their caller (_run_see_pixels). Either way, never blink a non-image.
        if stage_status.get("see") == "ok" or stamped_meta.get("caption"):
            flat = dict(stamp_fields)
            # RENDER-PROVENANCE into the XMP too (not just the bundle): the PNG is
            # self-describing (png-is-database) and the gate principle reads the graph
            # FROM the XMP — so a render-side fact with an ontology home (genModel, seed,
            # width, height, renderPrompt, renderRequest, renderTimestamp, …) must be in
            # the XMP to reach the moments-graph. provenance keys are already copia: field
            # names (eye.py:1094); blink writes each verbatim. Non-homed extras (genModelHash,
            # genGuidance, genSampler) ride inert per the gate — harmless. scene_fields/
            # caption below win on key-collision (the see-pass is the fresher read).
            # UNDERSCORE = TRANSPORT-ONLY, NEVER STAMPED. Everything in provenance is
            # written into the PNG verbatim, so any key added for a CALLER's benefit
            # would silently become an XMP field on the live /run path — a real trap I
            # walked into within the hour, adding a batch receipt that would have
            # stamped as garbage. Making it a naming rule means the next person cannot
            # make the mistake by forgetting; a guard you have to remember is not a
            # guard (see: the second sdapi door). `_forge_info` is the first user.
            flat.update({k: v for k, v in (provenance or {}).items()
                         if v not in (None, [], "") and not k.startswith("_")})
            flat.update({k: v for k, v in (stamped_meta.get("scene_fields") or {}).items()})
            if stamped_meta.get("caption"):
                flat["caption"] = stamped_meta["caption"]
            if stamped_meta.get("sceneObjects"):
                flat["sceneObjects"] = stamped_meta["sceneObjects"]
            if stamped_meta.get("sam3ExtractedAt"):    # the "SAM3 ran, found N" marker
                flat["sam3ExtractedAt"] = stamped_meta["sam3ExtractedAt"]
            e.blink(str(ptmp), flat)                   # stamps + runs the pixel-cid gate
            if stamped_meta.get("regions"):
                e.record_regions(str(ptmp), stamped_meta["regions"])
            if stamped_meta.get("pose", {}).get("keypoints"):
                e.record_pose(str(ptmp), {"keypoints": stamped_meta["pose"]["keypoints"]})

        # §6.1 cid-agreement seam (TWO hashes, TWO jobs — confirmed w4r3z + Selkie):
        #   • blink's pixel-array hash stays the INTERNAL integrity gate (proves the XMP
        #     write never moved IDAT). Untouched.
        #   • moment_id is the CONTENT ADDRESS = sha256 of the FINAL PNG FILE bytes —
        #     the exact bytes we base64 into image.png_b64, AFTER all stamping. This is
        #     Pool's compute_cid domain (sha256 of the bytes on disk, re-verifiable), so
        #     compute_cid(decode(png_b64)) == moment_id by construction (same byte slice).
        final_png = ptmp.read_bytes()   # FINAL stamped bytes — Pool writes + hashes these
        import hashlib as _hashlib
        moment_id = "sha256:" + _hashlib.sha256(final_png).hexdigest()

    return stamped_meta, sidecars, moment_id, final_png


def _port() -> int:
    """irisd's port (mlx.port). The door owns server.port (:1215)."""
    return int(config.get("mlx", "port", default=1218) or 1218)


def _listener_pid(port: int):
    """Pid of the process LISTENing on `port`, or None. lsof by port — never a
    pgrep/pkill cmdline pattern (those miss: the cmdline is `<venv>/python3
    .venv/bin/iris start`, a relative arg, proven 2026-07-22)."""
    import subprocess
    out = subprocess.run(
        ["lsof", f"-tiTCP:{port}", "-sTCP:LISTEN"],
        capture_output=True, text=True,
    ).stdout.split()
    return int(out[0]) if out else None


class _LogFile:
    """Append-only log with a hard size cap and N rotations.

    ONE shared instance backs BOTH tees on purpose. Two independent handles to the
    same path would desync the moment one of them rotated — the other keeps writing
    into the renamed inode, and stderr (where every diagnostic lives) silently
    vanishes from the file everyone reads. Coordinating rotation in one place is the
    only way the cap can't eat the evidence.

    UNCONDITIONAL FLUSH is the other half. Iris dies by SIGKILL — jetsam takes the
    fattest process when the Mac runs out of memory, and at tier `max` that is
    reliably us (~24GB resident). SIGKILL gives no shutdown, no handler, no drain:
    a buffered line is lost exactly when it is the only evidence of the death.
    Buffering is fine for a process that gets to exit. It is useless for one that
    gets shot."""

    def __init__(self, path, max_bytes: int, keep: int):
        import os
        self._os = os
        self.path, self.max_bytes, self.keep = path, max_bytes, keep
        self._fh = None
        self._size = 0
        self._bol = True          # at the start of a line: the next text gets a timestamp
        self._open()

    def _open(self):
        os = self._os
        d = os.path.dirname(self.path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._fh = open(self.path, "a", buffering=1, encoding="utf-8", errors="replace")
        try:
            self._size = os.path.getsize(self.path)
        except OSError:
            self._size = 0

    def _rotate(self):
        """iris.log → iris.log.1 → … → iris.log.<keep>, oldest dropped."""
        os = self._os
        try:
            self._fh.close()
        except Exception:
            pass
        try:
            for i in range(self.keep - 1, 0, -1):
                src = f"{self.path}.{i}"
                if os.path.exists(src):
                    os.replace(src, f"{self.path}.{i + 1}")
            if self.keep > 0:
                os.replace(self.path, f"{self.path}.1")
            else:
                os.remove(self.path)
        except OSError:
            pass          # couldn't rotate → just keep appending, never lose the log
        self._open()

    def _stamped(self, data: str) -> str:
        """Every line in the file starts with local wall-clock time (2026-10-20: without
        it a Salad outage could not be lined up against anything). The console copy is
        left as it was. print() hands over text and newline in separate writes, so the
        stamp goes on the first text after a newline, not on each write."""
        import time
        out = []
        for piece in data.splitlines(keepends=True):
            if self._bol:
                out.append(time.strftime("%Y-%m-%d %H:%M:%S "))
            out.append(piece)
            self._bol = piece.endswith("\n")
        return "".join(out)

    def write(self, data):
        try:
            data = self._stamped(data)
            self._fh.write(data)
            self._fh.flush()
            # Approximate: len() counts characters, the cap counts bytes. Logs are
            # near-ASCII so they agree closely, and a cap does not need to be exact —
            # calling getsize() or encoding twice per line would cost more than the
            # precision is worth.
            self._size += len(data)
            if self._size >= self.max_bytes:
                self._rotate()
        except Exception:
            pass          # a broken log must never take the server down with it

    def flush(self):
        try:
            self._fh.flush()
        except Exception:
            pass


class _Tee:
    """Write-through to the original stream AND the shared _LogFile. The console
    keeps everything, so a foreground run looks exactly as it always did."""

    def __init__(self, stream, logfile: "_LogFile"):
        self._stream, self._log = stream, logfile

    def write(self, data):
        n = self._stream.write(data)
        self._log.write(data)
        return n

    def flush(self):
        self._stream.flush()
        self._log.flush()

    def isatty(self):
        return self._stream.isatty()

    def fileno(self):
        return self._stream.fileno()


def _log_path():
    """Where irisd's durable log lives (mlx.log_file); defaults ~/.local/state/iris/irisd.log.
    The door logs to server.log_file — two processes, two files, no interleaving."""
    import os
    p = config.get("mlx", "log_file") or "~/.local/state/iris/irisd.log"
    return os.path.expanduser(str(p))


def _serve():
    """Start the Iris server (blocking). Host/port from config, defaults :1215
    (IRIS encoded: i→1 r→2 i→1 s→5). Refuses cleanly if the port is already
    held (instead of uvicorn's bind traceback).

    ALWAYS tees stdout+stderr to the durable log, however it was launched. Learned
    2026-08-14: Iris vanished overnight and left NOTHING behind — the log file had
    stopped being written on Aug 8 because that instance was started from a terminal,
    so its output went to a tty that was gone by morning. The death of the service
    was unrecorded, and we were left dating it from a jetsam report. A log that only
    exists when someone remembers to redirect is not a log. Same family as
    `feedback_never_discard_upstream_errors` and `feedback_make_danger_unreachable`:
    the record has to live in the substrate, not in how somebody typed the command."""
    import os
    import sys
    import uvicorn
    host = config.get("server", "host") or "127.0.0.1"
    port = _port()
    pid = _listener_pid(port)
    if pid is not None:
        print(f"irisd: already running on :{port} (pid {pid}) — use `irisd restart`", file=sys.stderr)
        raise SystemExit(1)

    # Tee BEFORE uvicorn configures logging: its default StreamHandler binds whatever
    # sys.stderr is at handler-construction time, so installing the tee first is what
    # captures the access log too, not just our own prints.
    log_path = _log_path()
    max_mb = float(config.get("server", "log_max_mb") or 25)
    keep = int(config.get("server", "log_keep") or 2)
    try:
        _lf = _LogFile(log_path, int(max_mb * 1024 * 1024), keep)
        sys.stdout = _Tee(sys.stdout, _lf)
        sys.stderr = _Tee(sys.stderr, _lf)
        import datetime as _dt
        print(f"=== irisd start {_dt.datetime.now(_dt.timezone.utc).isoformat()} "
              f"pid {os.getpid()} → {log_path} "
              f"(cap {max_mb:g}MB × {keep + 1} files) ===")
    except OSError as e:
        # Degraded, not broken: an unwritable log is a one-line report, never a
        # refusal to serve. The wheels keep turning.
        print(f"iris: WARNING — cannot open log {log_path} ({e}); console only",
              file=sys.stderr)

    print(f"irisd (models) serving on http://{host}:{port}  (config: {config.source()})")
    uvicorn.run(app, host=host, port=port)


def _stop() -> bool:
    """SIGTERM the listener and WAIT for the OS to free the port. The gate matters:
    SIGTERM returns before the port frees if the old pid is mid-gaze (uvicorn's
    graceful shutdown lets it finish); starting during that drain fails to bind and
    the eye ends up DOWN. Returns True once the port is free, False if it never
    freed. Stops irisd ONLY — the door owns Arke's lifecycle (2026-09-01), so a
    models-only restart never lowers the perimeter under live renders."""
    import os
    import signal
    import sys
    import time
    port = _port()
    pid = _listener_pid(port)
    if pid is None:
        print(f"irisd: nothing listening on :{port}")
        return True
    print(f"irisd: stopping pid {pid} on :{port}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for waited in range(150):
        if _listener_pid(port) is None:
            print(f"irisd: port {port} free after {waited}s")
            return True
        time.sleep(1)
    print(f"irisd: ERROR — port {port} still held after 150s (gaze not draining?)", file=sys.stderr)
    return False


def _status():
    """One-line liveness + /health readiness for the configured port."""
    import json
    import sys
    import urllib.request
    port = _port()
    pid = _listener_pid(port)
    if pid is None:
        print(f"irisd: DOWN — nothing listening on :{port}")
        raise SystemExit(1)
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.load(r)
        ready = health.get("ready", {})
        tag = "READY" if ready and all(ready.values()) else "LOADING"
        models = ", ".join(f"{k}={'up' if v else '...'}" for k, v in ready.items())
        print(f"irisd: {tag} on :{port} (pid {pid}, tier {health.get('tier')}) — {models}")
    except Exception as exc:
        print(f"irisd: UP on :{port} (pid {pid}) but /health failed: {exc}", file=sys.stderr)
        raise SystemExit(1)


def main():
    """The MODEL process CLI (`irisd`): start | stop | restart | status, this process
    alone. `restart` = stop with the port-drain gate, then serve in THIS terminal —
    foreground always; daemonizing is the caller's business (the door spawns us
    detached). The whole rig is `iris ...` (door.py). Anything else prints usage."""
    import sys
    args = sys.argv[1:]
    if args == ["start"]:
        _serve()
    elif args == ["stop"]:
        raise SystemExit(0 if _stop() else 1)
    elif args == ["restart"]:
        if not _stop():
            raise SystemExit(1)
        _serve()
    elif args == ["status"]:
        _status()
    else:
        print("usage: irisd start | stop | restart | status   (whole rig: iris ...)", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
