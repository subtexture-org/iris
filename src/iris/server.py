"""irisd: the MODEL process, the FastAPI skin over the Eye engine (mlx.port, 7500).

Iris runs as two processes. This one owns the models and the main thread they are
bound to. It is reached only through the door (door.py, server.port, 7406), which
serves the render routes itself and forwards every gaze here verbatim, so a gaze
blocking this event loop blocks other gazes and nothing else. /render, /upscale and
/neoforge/* are defined here and registered by the door, which is where callers reach
them; nothing outside this machine should address this process directly.

ONE Eye singleton per process (models load once and stay resident). Each gaze is a
route. Input is generic (an uploaded image, a path the server can read, or text);
output is generic JSON (captions and objects, a vector, regions, motion artifact
paths, a pose). Nothing application-specific: the caller decides what a perception
means and where it goes.

Run:
    iris start                 # the door: raises the render gateway and irisd, serves renders
    irisd start                # THIS process alone (script entry)
    python -m iris.server      # same as irisd start

Routes:
  state:
    GET  /health                  -> {ok, config_source, models, ready:{sam3,vl,embed,text}}
    GET  /meminfo                 -> a memory snapshot
    POST /warmup                  -> {warmed, ready}  (load all models resident now)
  perception:
    POST /see        (image)      -> {caption, <model>Caption, sceneObjects?}
    POST /see_embed  (image)      -> {<see fields>, vector:[...], dim}  (see and embed, both or neither)
    POST /vl         (image,prompt) -> {text, model}
    POST /embed      (image|text) -> {vector:[...], dim}
    POST /segment    (image,prompts) -> {regions:[...]}
    POST /see_pose   (image)      -> {skeleton_png_b64, keypoints?}
    POST /aes        (image)      -> {score, scale, model}
    POST /move       (text,frames)-> {npz, frames_dir, n_frames, seconds}
  text:
    POST /generate_text (prompt)  -> {text}
    POST /compose    (brief)      -> {prompt, loras, dims, compose_model}
    POST /compose2   (brief)      -> {prompt, ..., tok_per_s, ...}  (model comparison bench)
  render (registered by the door):
    POST /render     (sdapi body) -> {images, png_b64, count, info, width, height, provenance}
    POST /upscale    ({image_b64}) -> {png_b64, width, height}
    GET  /neoforge/internal/ping        -> the render server's answer, verbatim
    GET  /neoforge/sdapi/v1/sd-models   -> the same (which checkpoints it has)
    GET  /neoforge/sdapi/v1/loras       -> the same (which loras it has)

Image input (every image route): EITHER an uploaded file (multipart field `image`) OR a
server-readable `image_path` (form field). An upload is saved to a temp file the eye
reads and removed afterwards, which keeps the eye's signatures path-based.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Body, Request
from fastapi.responses import JSONResponse, Response

from . import __version__, config
from .eye import (SAM3_DEFAULT_REPO, Eye, CapabilityUnconfiguredError, ModelsOffError,
                  PoseFailedError, SeePassError, UnseeableError,
                  RenderUnavailableError, TextRequestRejectedError,
                  TextServerUnavailableError)

app = FastAPI(
    title="Iris",
    version=__version__,
    description="On-device, MLX-first perception service for Apple Silicon.",
)


# ── transient unavailability → 503 Retry-After ─────────────────────────────────
# App-level so EVERY route is covered uniformly, with no per-route try/except to
# forget. Down is not bad: a backend that is unreachable or warming is a 503 ("come
# back later"; a caller retries without counting it against the job), and a wrong
# request is a 4xx ("this is wrong"; a caller fails the job).
@app.exception_handler(RenderUnavailableError)
async def _render_unavailable_handler(request: Request, exc: RenderUnavailableError):
    """Render server unreachable or 5xx → 503. A caller keys on the status code; the
    body says what is down.

    EVERY 503 carries an explicit `reason`, one of:
      "admission"    Iris is full; the render servers are fine. Also carries
                     `admission: {max_in_flight, current_in_flight}`, so a caller
                     that probes for the ceiling learns the whole number from one
                     refusal.
      "busy"         a server exists that could do this, none is free right now.
      "backend_down" no reachable server, or the chosen one failed.
      <any word>     whatever the render gateway said, verbatim (e.g. "oversize": the
                     job fits no card it has, retrying will not help). Iris does not
                     translate it; callers decide retry or park on the exact string.

    Busy is not down: a full but healthy set of servers reporting "backend_down"
    teaches everyone to ignore the word and makes a real outage look like a busy day.

    The discriminator is a VALUE, never the presence of a key: an absent key cannot be
    told apart from one a serializer dropped, a proxy stripped or an older version
    never sent, and it fails silently in the safe-looking direction. Callers should
    compare the string and fail loudly on a value they do not recognise."""
    admission = getattr(exc, "admission", None)
    body: dict = {
        "unavailable": "render_server",
        "reason": getattr(exc, "reason", "backend_down"),
        # scope: "fleet" (retry shortly: admission, busy, backend_down and any other
        # word about the servers) or "request" (this job cannot run as it is, e.g.
        # oversize). A caller reads scope before the reason.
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


@app.exception_handler(UnseeableError)
async def _unseeable_handler(request: Request, exc: UnseeableError):
    """The image cannot be used → 422. Final for that image."""
    return JSONResponse(status_code=422, content={"error": "unseeable_image", "detail": str(exc)})


@app.exception_handler(PoseFailedError)
async def _pose_failed_handler(request: Request, exc: PoseFailedError):
    """The pose model failed on a good image → 503; a caller may ask again."""
    return JSONResponse(status_code=503, headers={"Retry-After": "5"},
                        content={"unavailable": "pose_model", "detail": str(exc)})


@app.exception_handler(SeePassError)
async def _see_pass_handler(request: Request, exc: SeePassError):
    """Cold/busy VL (timeout / model crash) → 503. Same transient contract as render:
    a caller retries; the same image sees fine once the model is warm."""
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
    """Singleton, built from iris config. With local_models_load_at_boot true (the default)
    every model is loaded at startup (_boot_load_models) and kept resident, and the
    lazy `_load_*` guards retry a model whose boot load failed. With it false nothing
    is loaded and those guards refuse."""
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
        sam3_checkpoint = roster["sam3_checkpoint"]   # None → eye.SAM3_DEFAULT_REPO
        if roster.get("_unknown_tier"):
            print(f"  iris.boot: unknown tier {roster['_unknown_tier']!r} — falling "
                  f"back to `max`", file=sys.stderr)
        print(f"  iris.boot: tier={roster['tier']} ({roster.get('_note','')}) — "
              f"see/text={model.split('/')[-1]}, embed={embed_model.split('/')[-1]}, "
              f"sam3={(sam3_checkpoint or SAM3_DEFAULT_REPO).split('/')[-1]}", file=sys.stderr)
        dummy = _ensure_dummy_image(Path(
            config.get("dummy_image") or "~/.config/iris/dummy.png"))
        # No `or <default>` here: it would turn a deliberate `reload_every: 0` (the
        # count-based reload switched off) back into the default. config.get already
        # returns `default` when the key is absent. Same for `timeout`.
        reload_every = int(config.get("reload_every", default=0))
        timeout = int(config.get("timeout", default=180))
        _EYE = Eye(model=model, dummy_image=dummy, reload_every=reload_every,
                   timeout=timeout, embed_model=embed_model, text_model=text_model,
                   sam3_checkpoint=sam3_checkpoint)
    return _EYE


@app.on_event("startup")
def _cap_mlx_cache():
    """Cap MLX's buffer cache, the part of the footprint that grows with the work.

    The cache keeps freed Metal buffers for reuse. Uncapped it can grow to about the
    size of the models themselves within minutes of a start and push the machine into
    swap; above the cap MLX releases buffers instead. mlx.cache_limit_gb (default 2).
    0 disables the cap."""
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


# ── the managed render gateway: iris start brings it up, iris stop takes it down ──
#
# render.url normally points at Arke, the render gateway, so an Iris that starts
# without it serves renders that all fail. When render.ensure_arke_cmd is set AND
# render.url is local, Iris's lifecycle carries the gateway: `iris start` makes sure it
# is up (spawns it detached if not) and `iris stop` stops it, so `iris restart` cycles
# the pair. A remote gateway is somebody else's lifecycle.

def _managed_arke():
    """(base_url, port) of the render gateway this Iris manages, or None when
    unmanaged: ensure_arke_cmd unset, or render.url not a local address."""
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
    """Spawn the render gateway (detached, its own log) if the managed one is not
    answering. Called by the door, not by this process: the door is what renders, and
    an `irisd restart` for a model change must not cycle the gateway under live
    renders. The door calls it before irisd loads, so the gateway starts in parallel
    with the model load. Degraded, not broken: if it will not come up, Iris still
    serves, and renders answer 503 until it appears."""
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
    # The gateway appends to its own log, <state>/logs/arke.log. What it prints before
    # that log is open (an import error) lands in arke-start.out beside it.
    from . import paths
    out_path = str(paths.logs_dir() / "arke-start.out")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as lf:
        subprocess.Popen(cmd.split(), stdout=lf, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"  iris.boot: arke not answering at {base} — spawned `{cmd}` "
          f"(log: {paths.log_file('arke')})", file=sys.stderr)


@app.on_event("startup")
def _boot_load_models():
    """Load every heavy model into memory at start and keep them resident, so no
    request pays for a cold load: the VL (see), the embed model, SAM3 (segment) and
    the text LLM (compose, generate_text). Best-effort per model: a load failure is
    logged and does not abort the start (the lazy `_load_*` guard retries on first
    use). After this /health `ready.*` is all true. (The first-ever download of a
    checkpoint is a one-time disk fetch; this only governs loading it into memory.)"""
    # local_models_load_at_boot false: serve the routes, load nothing. The machine's memory
    # is meant for something else (the local model server, vlm.local); /compose and
    # /generate_text write through that server when it is enabled, and the routes that
    # need a resident model answer 503 capability_unconfigured.
    if config.get("local_models_load_at_boot", default=True) is False:
        print("  iris.boot: local_models_load_at_boot=false — no models resident; routes that "
              "need one answer 503 until it is set true", file=sys.stderr)
        return

    e = eye()
    # local_models_skip names models to leave out of the boot load (vl, embed, sam3,
    # text): their memory stays free, and the lazy `_load_*` guard still loads one on
    # its first call.
    skip = {str(n) for n in (config.get("local_models_skip", default=None) or [])}
    for name, load in (("vl", e._load_vl), ("embed", e._load_embed),
                       ("sam3", e._load_sam3), ("text", e._load_text_llm)):
        if name in skip:
            print(f"  iris.boot: {name} skipped (local_models_skip); loads on first use",
                  file=sys.stderr)
            continue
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
    # Warm the recipe cache from the render server's /options, so a render that sends
    # only a prompt gets the right steps/cfg/sampler/dims filled. Best-effort: if the
    # render server is down now, the first render reads /options instead.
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
            # KNOWN SURFACE: this accepts ANY existing local path and hands it to the
            # model. It does not return the file's contents to the caller, so it is
            # narrower than a file read: a caller can probe whether a path exists
            # (404 or not) and have an image anywhere on disk described. Mitigated
            # only by the loopback bind and the absence of CORS; a local process can
            # still probe. The fix is an allowlist of roots, as /upscale has.
            return p
        raise HTTPException(400, "provide an `image` upload or an `image_path`")

    async def __aexit__(self, *exc):
        if self._tmp and self._tmp.exists():
            self._tmp.unlink(missing_ok=True)


# A route asked for something this install is not configured to do (local_models_load_at_boot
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
    # readiness = which heavy models are loaded into memory: a cheap look, no model
    # runs. A supervisor reads `ready.*` to show "still loading" instead of sending a
    # first request into a cold load. On-disk checkpoints are cached separately
    # (~/.cache/huggingface) and survive restarts.
    return {
        "ok": True,
        "role": "mlx",
        "config_source": config.source(),
        "tier": config.get("tier") or "max",
        "models": {"vl": e.model, "embed": e.embed_model, "text": e.text_model,
                   "sam3": e.sam3_checkpoint or SAM3_DEFAULT_REPO},
        "ready": {
            "sam3": e._sam3 is not None,         # segment — the slow cold-loader
            "vl": e._resident is not None,        # see / caption (resident VL)
            "embed": e._embed is not None,        # recall vectors
            "text": e._text_llm is not None,      # compose / generate_text
        },
        # The config value local_models_load_at_boot, as set. false says the readiness above
        # will never become true on its own: this server is holding nothing on purpose
        # and the gaze routes refuse. A warmup probe should stop waiting rather than
        # read "not ready yet" forever.
        "local_models_load_at_boot": config.get("local_models_load_at_boot", default=True) is not False,
    }


# ── neoforge/* : the proxy to the active render server ──────────────────────────
# Each route mirrors an upstream sdapi path and goes to whatever render server Iris is
# configured for. A caller does not know which server that is; only Iris does.
# Visibility is per route and internal by default (neoforge_proxy.SCOPES).
def _require_internal(request: Request, upstream_path: str):
    """Gate: a proxied path that is not declared "external" is refused to callers that
    are not on loopback."""
    from . import neoforge_proxy
    if neoforge_proxy.scope(upstream_path) == "external":
        return
    host = request.client.host if request.client else None
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=404, detail="not found")   # 404, not 403: do not advertise it


def _proxy_response(status: int, body: bytes, ctype: str) -> Response:
    """Relay the render server's status and body verbatim."""
    return Response(content=body, status_code=status, media_type=ctype)


@app.get("/neoforge/internal/ping")
def neoforge_ping(request: Request):
    """EXTERNAL. Is the render server up: the active server's /internal/ping, verbatim
    (200 {} when up; 503 when unreachable). It says nothing about Iris's own
    readiness."""
    from . import neoforge_proxy
    _require_internal(request, "internal/ping")
    return _proxy_response(*neoforge_proxy.forward("internal/ping", method="GET"))


@app.get("/neoforge/sdapi/v1/sd-models")
def neoforge_sd_models(request: Request):
    """EXTERNAL. Which checkpoints the active render server has, so a caller can pick
    a valid one without knowing which server Iris points at. /sdapi/v1/sd-models,
    verbatim."""
    from . import neoforge_proxy
    _require_internal(request, "sdapi/v1/sd-models")
    return _proxy_response(*neoforge_proxy.forward("sdapi/v1/sd-models", method="GET"))


@app.get("/neoforge/sdapi/v1/loras")
def neoforge_loras(request: Request):
    """EXTERNAL. Which loras the active render server has, verbatim. (A route of the
    render server's lora extension, in the same /sdapi namespace.)"""
    from . import neoforge_proxy
    _require_internal(request, "sdapi/v1/loras")
    return _proxy_response(*neoforge_proxy.forward("sdapi/v1/loras", method="GET"))


@app.get("/meminfo")
def meminfo(note: Optional[str] = None, append: bool = False):
    """A live memory snapshot: MLX unified-mem (the eye's real model footprint — ps
    RSS under-reports it) + the system view (free / swap / compressed). Read IN-PROCESS
    so mlx_active is the truth. ?append=true also writes a row to the memlog CSV; ?note
    tags that row (e.g. a model id right after a change). The background sampler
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
    thread would abort the first gaze that used it. With local_models_load_at_boot false
    it loads nothing and answers 503 capability_unconfigured."""
    if config.get("local_models_load_at_boot", default=True) is False:
        raise ModelsOffError(
            "models", "local_models_load_at_boot",
            "warmup is unavailable: local_models_load_at_boot is false, so this server loads "
            "no MLX models. Set local_models_load_at_boot: true and restart irisd.")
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

    `resident` defaults FALSE: each see runs the VL in a fresh subprocess, which
    cannot carry a bad state from one call to the next. The resident in-process VL
    can slide into emitting collapsed output across calls. The subprocess loads the
    model each time, so it is much slower; pass resident=true for the in-process
    model that boot already loaded. Both answer 503 with local_models_load_at_boot false."""
    async with _TempImage(image, image_path) as p:
        fn = eye().see_resident if resident else eye().see
        seen = fn(p, max_tokens=max_tokens)
        if not seen:
            # {} from the eye: not an image, or the model's output collapsed. Final for
            # this image, and never a 200 that could be read as an empty caption.
            return JSONResponse(status_code=422, content={
                "error": "unseeable_image",
                "detail": "no caption: the file is not an image the model can read, or "
                          "its output collapsed"})
        return seen


@app.post("/aes")
async def aes(image: Optional[UploadFile] = File(None),
              image_path: Optional[str] = Form(None)):
    """image → ERNIE-Image-Aes aesthetic score.
    Returns {"score": <float 0-100>, "scale": "0-100", "model": <id>}: the ArtiMuse
    protocol (single 448px tile, one forward pass, softmax expectation over the 101
    score tokens). Deterministic: same image, same score. No prompt parameter; the
    scoring question is the fixed string the model was trained against.

    LAZY BY DESIGN: the first call loads the 16 GB bf16 model onto torch/MPS (1-2
    minutes) whatever local_models_load_at_boot says. It is not in the /health ready gate
    and not loaded by /warmup, so a restart stays cheap when nobody is scoring. Once
    loaded it runs inline like every gaze (calls serialize). The model is loaded with
    its repository's own code (trust_remote_code)."""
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
    """image + the caller's prompt → the resident VL's raw text. No parsing and no
    schema: {"text": ..., "model": ...}. The caller owns the prompt and the parse
    (empty text = unreadable image or model error). /see is the fixed caption
    contract; this is the bare model. Runs inline on the event loop (MLX is bound to
    the main thread), so calls serialize: send one at a time."""
    async with _TempImage(image, image_path) as p:
        return eye().vl(p, prompt, max_tokens=max_tokens, temperature=temperature)


@app.post("/see_embed")
async def see_embed(image: Optional[UploadFile] = File(None),
                    image_path: Optional[str] = Form(None),
                    max_tokens: int = Form(320),
                    resident: bool = Form(False)):
    """image → caption + segmentable objects AND the recall vector, in one call.

    Folding embed into see makes the perception atomic at the call boundary: a caller
    that stores a caption and a vector per image gets both or neither, and never the
    caption-without-vector that two separate calls leave behind when the second fails.

    This route does not touch disk: it returns {caption, ...see fields..., vector,
    dim} and the caller stores them. The vector is 1-D float32 and unit-norm (the
    embed model normalizes), so it can be saved as it is."""
    async with _TempImage(image, image_path) as p:
        # Eye.see_embed() defines the three outcomes; this route only translates
        # them to HTTP:
        #   SeePassError → 503 Retry-After  (transient, a cold or busy VL: retry)
        #   {}           → 422              (not an image, or collapsed output: skip)
        #   fused dict   → 200              (caption + objects + vector; both or neither)
        try:
            result = eye().see_embed(p, max_tokens=max_tokens, resident=resident)
        except SeePassError as ex:
            # transient: tell the caller to retry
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
def move(text: str = Form(...), frames: int = Form(60),
         rewrite_host: Optional[str] = Form(None),
         out_dir: Optional[str] = Form(None)):
    """text → OpenPose skeleton frames. Returns artifact PATHS (frames live on the
    server's disk; the caller fetches/streams them as needed).

    A sync `def`, so it runs on a worker thread: the work is two subprocesses in
    HY-Motion's own environment and touches no MLX model, and it takes minutes, which
    on the event loop would block every gaze. Each subprocess is limited to
    paths.hy_motion_timeout_secs (default 900); past it the answer is 504."""
    try:
        return eye().move(text, frames=frames, rewrite_host=rewrite_host,
                          out_dir=out_dir)
    except CapabilityUnconfiguredError:
        raise                         # paths.hy_motion_spike unset: 503, not a 500
    except subprocess.TimeoutExpired as e:
        raise HTTPException(504, f"move timed out after {e.timeout:g}s "
                                 f"(paths.hy_motion_timeout_secs)")
    except Exception as e:
        raise HTTPException(500, f"move failed: {type(e).__name__}: {e}")


@app.post("/see_pose")
async def see_pose(image: Optional[UploadFile] = File(None),
                   image_path: Optional[str] = Form(None),
                   with_keypoints: bool = Form(True)):
    """image → skeleton PNG (b64) + COCO-WholeBody-133 keypoints. Runs RTMW
    (rtmlib/onnxruntime) in-process, on this machine. Nobody in the image is 200 with
    `keypoints: []`; an unreadable image is 422 and a model failure 503."""
    async with _TempImage(image, image_path) as p:
        return eye().see_pose(str(p), with_keypoints=with_keypoints) | _provenance("pose")


@app.post("/generate_text")
async def generate_text(prompt: str = Form(...), max_tokens: int = Form(256),
                        no_think: bool = Form(True),
                        system: Optional[str] = Form(None)):
    """plain text generation: the local model server (vlm.local.url) when
    vlm.local.enabled, else the resident text LLM. No fallback between them: with
    vlm.local enabled and its server down this answers 503; a request that server
    refuses answers 422 with its body.

    `system` rides the chat template as a true system role. An instruction-heavy
    prompt needs that: instructions inlined in the user turn tend to be echoed back
    instead of followed.

    Nothing on this path logs request bodies (the access line is method, path and
    status), so prompts do not reach the log."""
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
    """The bench for comparing prompt writers, separate from /compose. Same brief, a
    caller-named mlx_lm model, and metrics (tok_per_s, gen_tokens, load_s, gen_s).

    LAZY BY DESIGN: it loads the named model on demand, whatever local_models_load_at_boot
    says, and keeps it for the next call. One model is held at a time; naming another
    drops the first."""
    return eye().compose2(brief, compose_model=compose_model, max_tokens=max_tokens)


# ── the routes that run on a worker thread ───────────────────────────────────────
# `def`, not `async def`, and that word matters. FastAPI runs a sync route on a worker
# thread and an async route on the single event loop.
#
# The line is drawn between work on this machine's GPU and work on the network.
# /render and /upscale are HTTP to the render server and touch no model here
# (eye.render is urllib and PIL), so they must not hold the event loop while another
# machine works. Captioning, embedding, segmenting and composing are MLX and MUST stay
# on the main thread: MLX binds its Metal command stream to the thread that created
# it, and a model call from a worker thread dies with a C++ abort that no Python
# handler can catch and that takes the process down.
#
# Concurrency here does not mean unbounded renders: neoforge_proxy's semaphore admits
# render.max_in_flight jobs and refuses the next with a 503.
# The /render body keys Iris reads by name. Every other key is forwarded untouched.
_RENDER_NAMED_KEYS = frozenset({
    "prompt", "loras", "reference_b64",                                   # Iris's own
    "width", "height", "steps", "seed", "cfg_scale", "distilled_cfg_scale",
    "sampler_name", "scheduler", "negative_prompt", "batch_size", "n_iter",
    "denoising_strength",                                                 # sdapi, typed
    "dims", "guidance", "sampler", "negative", "reference_strength",      # older names
    "render_url",                                                         # never honoured
})


@app.post("/render")
def render(req: dict = Body(...)):
    """render request → PNG(s), base64, plus the render server's receipt.

    The body is the render server's own sdapi txt2img/img2img request, with a few
    Iris fields beside it:

      prompt         required, non-empty.
      loras          Iris: [{"name", "strength"}] or ["name:strength"]; appended to the
                     prompt as <lora:name:strength> tags. Absent or [] = none.
      reference_b64  Iris: a start image. Its presence makes this an img2img, rendered
                     at the image's own size.
      any sdapi field (width, height, steps, cfg_scale, distilled_cfg_scale,
                     sampler_name, scheduler, negative_prompt, seed, subseed,
                     batch_size, n_iter, denoising_strength, enable_hr,
                     override_settings, ...) is sent to the render server under the
                     same name with the same value. Iris does not keep a list of them:
                     a key it does not know is forwarded, not dropped. A null value is
                     left out, which leaves that setting to the render server.
      older names    dims:[w,h], guidance, sampler, negative, reference_strength are
                     still read as width/height, distilled_cfg_scale, sampler_name,
                     negative_prompt, denoising_strength; the sdapi name wins when
                     both are sent.

    A setting the caller leaves out is filled from the render server's own recipe for
    the loaded model (neoforge_proxy.apply_family_defaults), else left to the server.

    Returns {images:[b64...], png_b64 (== images[0]), count, info, width, height,
    provenance}. 422 for a request that is wrong (no prompt, a non-numeric number, a
    malformed lora); 503 when the render server is down or Iris is full."""
    import base64 as _b64
    from .eye import normalize_loras
    if not isinstance(req, dict):
        raise HTTPException(422, "render needs a JSON object")
    # A wrong request must be a 422, which a caller treats as final. A 500 reads as
    # transient and would be retried forever.
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise HTTPException(422, "render needs a non-empty `prompt`")

    def _pick(native, old=None):
        v = req.get(native)
        return v if v is not None else (req.get(old) if old else None)

    def _num(name, value, cast):
        if value is None:
            return None
        try:
            if isinstance(value, bool):
                raise ValueError
            return cast(value)
        except (TypeError, ValueError):
            raise HTTPException(422, f"render: `{name}` must be a number")

    dims = req.get("dims")
    if dims is not None and not (isinstance(dims, (list, tuple)) and len(dims) == 2):
        raise HTTPException(422, "render: `dims` must be [width, height]")
    width = _pick("width") if req.get("width") is not None else (dims[0] if dims else None)
    height = _pick("height") if req.get("height") is not None else (dims[1] if dims else None)
    try:
        loras = normalize_loras(req.get("loras"))
    except (TypeError, ValueError) as e:
        raise HTTPException(422, f"render: malformed `loras` ({e})")
    reference_b64 = req.get("reference_b64")
    if reference_b64 is not None and not isinstance(reference_b64, str):
        raise HTTPException(422, "render: `reference_b64` must be a base64 string")

    # Everything Iris does not read by name goes to the render server as it came.
    extra = {k: v for k, v in req.items() if k not in _RENDER_NAMED_KEYS and v is not None}

    # This route is a sync `def`, so it runs on a worker thread: eye.render is HTTP to
    # the render server and touches no model.
    pngs, provenance = eye().render(
        prompt,
        loras=loras,
        width=_num("width", width, int),
        height=_num("height", height, int),
        steps=_num("steps", _pick("steps"), int),
        seed=_num("seed", _pick("seed"), int),
        guidance=_num("distilled_cfg_scale", _pick("distilled_cfg_scale", "guidance"), float),
        negative=_pick("negative_prompt", "negative"),
        sampler=_pick("sampler_name", "sampler"),
        cfg_scale=_num("cfg_scale", _pick("cfg_scale"), float),
        batch_size=_num("batch_size", _pick("batch_size"), int),
        scheduler=_pick("scheduler"),
        n_iter=_num("n_iter", _pick("n_iter"), int),
        reference_b64=reference_b64,
        reference_strength=_num("denoising_strength",
                                _pick("denoising_strength", "reference_strength"), float),
        extra=extra,
    )
    # `images` is every PNG the render server produced, in its order. A batch request
    # (batch_size / n_iter) returns more than one and the caller splits them.
    # `png_b64` is images[0], kept for callers that render one image and read that key.
    #
    # `info` is the render server's own blob, verbatim: Iris does not interpret,
    # reorder or derive anything from it. A batch reports one seed per image in it
    # (all_seeds); reading that is the caller's job. `provenance` is Iris's re-keyed
    # receipt of the same render.
    return {"images": [_b64.b64encode(p).decode("ascii") for p in pngs],
            "png_b64": _b64.b64encode(pngs[0]).decode("ascii"),   # == images[0]
            "count": len(pngs),
            "info": provenance.get("_forge_info"),                # the render server's own, verbatim
            # the size the render server reports it rendered at; 0 if it reported none
            # and the caller sent none
            "width": int(provenance.get("width") or (width or 0)),
            "height": int(provenance.get("height") or (height or 0)),
            "provenance": provenance}


@app.post("/upscale")
def upscale(req: dict = Body(...)):          # NETWORK LANE — sync `def`, see /render
    """PNG → upscaled PNG via the render server's learned upscaler (no diffusion).

    Body: {image_b64, scale?, upscaler?}: the image itself, base64. Returns {png_b64,
    width, height} of the upscaled image.

    {image_path} instead of image_b64 is honoured only for a file inside
    paths.upscale_root, which is empty by default: this route returns the pixels of
    what it reads, so it does not read a path a request names unless the operator has
    said which folder is fair game. Outside it, or with no root set: 403."""
    import base64 as _b64
    import binascii
    import io as _io
    from PIL import Image
    if not isinstance(req, dict):
        raise HTTPException(422, "upscale needs a JSON object")
    image_b64, image_path = req.get("image_b64"), req.get("image_path")
    if isinstance(image_b64, str) and image_b64:
        try:
            src = _b64.b64decode(image_b64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(422, "upscale: `image_b64` is not base64")
    elif isinstance(image_path, str) and image_path:
        src = _read_under_upscale_root(image_path)
    else:
        raise HTTPException(422, "upscale needs `image_b64` (the image, base64)")
    try:
        scale = float(req.get("scale", 2.0))
    except (TypeError, ValueError):
        raise HTTPException(422, "upscale: `scale` must be a number")
    upscaler = req.get("upscaler", "ESRGAN")
    if not isinstance(upscaler, str):
        raise HTTPException(422, "upscale: `upscaler` must be a string")
    # A sync `def`: runs on a worker thread. HTTP to the render server, no model.
    out = eye().upscale(src, scale=scale, upscaler=upscaler)
    w, h = Image.open(_io.BytesIO(out)).size
    return {"png_b64": _b64.b64encode(out).decode("ascii"),
            "width": int(w), "height": int(h)}


def _read_under_upscale_root(image_path: str) -> bytes:
    """The bytes of `image_path` if it resolves to a file inside paths.upscale_root.
    403 when no root is configured or the path is outside it; 404 when it is inside
    and not there. Symlinks and `..` are resolved before the comparison."""
    root = str(config.get("paths", "upscale_root") or "").strip()
    if not root:
        raise HTTPException(
            403, "upscale: reading `image_path` is off (paths.upscale_root is not set); "
                 "send the image as `image_b64`")
    root_p = Path(root).expanduser().resolve()
    p = Path(image_path).expanduser().resolve()
    if not p.is_relative_to(root_p):
        raise HTTPException(403, "upscale: `image_path` is outside paths.upscale_root")
    if not p.is_file():
        raise HTTPException(404, "upscale: `image_path` not found")
    with open(p, "rb") as f:
        return f.read()


def _port() -> int:
    """irisd's port (mlx.port). The door owns server.port (:7406)."""
    return int(config.get("mlx", "port", default=7500) or 7500)


def _listener_pid(port: int):
    """Pid of the process LISTENing on `port`, or None. lsof by port, never a
    pgrep/pkill command-line pattern: the command line is `<venv>/python3
    .venv/bin/iris start` with a relative argument, which such patterns miss."""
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

    UNCONDITIONAL FLUSH is the other half. Iris dies by SIGKILL: macOS kills the
    largest process when the machine runs out of memory, and at tier `max` that is
    reliably this one (~24GB resident). SIGKILL gives no shutdown, no handler, no drain:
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
        """Every line in the file starts with local wall-clock time, so an event here
        can be lined up against other logs. The console copy carries no stamp. print()
        hands over text and newline in separate writes, so the stamp goes on the first
        text after a newline, not on each write."""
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
    """Where irisd's durable log lives: mlx.log_file, else <state>/logs/irisd.log.
    The door logs to server.log_file — two processes, two files, no interleaving."""
    import os
    from . import paths
    p = config.get("mlx", "log_file") or paths.log_file("irisd")
    return os.path.expanduser(str(p))


def _serve():
    """Start irisd (blocking) on 127.0.0.1, port from mlx.port (default 7500). irisd
    checks no credentials, so it never listens on another address: server.host
    applies to the door only. Refuses cleanly if the port is already held, instead of uvicorn's bind
    traceback.

    ALWAYS tees stdout and stderr to the durable log, however it was launched. A
    process started from a terminal otherwise writes to a tty that may be gone by the
    time it dies, and its death goes unrecorded. A log that exists only when someone
    remembers to redirect is not a log."""
    import os
    import sys
    import uvicorn
    host = "127.0.0.1"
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
    freed. Stops irisd ONLY: the door owns the render gateway's lifecycle, so a
    restart of the models never takes the gateway down under live renders."""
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
    """One line: is irisd listening, and what /health says is ready."""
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
