"""Iris — the seeing eye, as a standalone class.

Extracted from CoPIA's `copia.iris.Iris` (Day 66). This is the ENGINE layer: the
model lifecycles + the raw gazes that take bytes/paths/text and return generic,
application-agnostic data (captions, vectors, regions, skeleton frames, poses).

What it does NOT contain — by design, the CoPIA "art director" half stays in CoPIA:
  - watch/read  (conversation → 15-element copia Scene + chevron precedence)
  - blink/stamp (writing copia: EXIF fields)
  - the qwen_scene taxonomy + transcript reading
Those are application logic. Iris answers "what is in this image / move this
text / where is this pose" generically; the consumer decides what to DO with it.

Config-driven (no env vars), via Iris's OWN config (iris.config), NOT
copia.config.json. The two paths it needs — the HY-Motion spike root and the forge
render url — read from there.

BACKEND POLICY: mlx-FIRST, on-device, Apple-Silicon-opinionated. Qwen3.5-9B
(mlx-vlm) drives see/watch-class captioning AND generate_text (the Day-9
centralized rig — one model for see + text); embed is Qwen3-VL-Embedding-2B (the
embedding-head sibling); SAM3 (mlx) grounds segment; HY-Motion (own venv,
subprocess) drives move. ONE exception: with vlm.local.enabled, compose and
generate_text write through the local model server (vlm.local.url) instead of the
resident text model. There is no fallback between the two: with vlm.local enabled and
its server down, both answer 503.

The four gazes are the *seeing*. In CoPIA there was a fifth verb (blink) that
*recorded* — that lives in the consumer now, because recording is application-shaped.
"""
from __future__ import annotations

import re as _re
import subprocess
import sys
from pathlib import Path

from . import config


class RenderUnavailableError(RuntimeError):
    """The RENDER backend (forge) or a required model is UNAVAILABLE — transient,
    NOT a bad request. The render-side twin of SeePassError; same load-bearing split
    (the Day-93 render-unavailable bounce contract with @w4r3z):

      - backend UNREACHABLE (connection refused / DNS / timeout) or forge 5xx →
        raise THIS → /render and /run map it to 503 Retry-After → the Pool worker
        REQUEUES with NO attempt burn (the render server is bounced/swapped/OOM;
        the same ticket renders fine once the operator brings it back).
      - the REQUEST is wrong (forge 4xx — bad prompt, unknown model) → a plain
        RuntimeError → 4xx → the worker FAILS it toward `dead`.

    The one rule (W4R3Z's spec): down ≠ bad. Backend's the problem → 503; request's
    the problem → 4xx. Detection keys off config.render.url (the sole forge talker),
    never a hardcoded host.

    `admission` (2026-08-29, @nomia's ask): when the refusal is ADMISSION CONTROL
    rather than a dead backend, the raiser attaches {"max_in_flight": N,
    "current_in_flight": M} and the 503 handler copies it into the body. Reason:
    Horae discovers our concurrency ceiling by probing — one refusal used to teach
    it exactly one bit ("that was too deep"), so climbing 2→6 cost four separate
    successful probes and 5-15 min of partly-idle fleet after every change. With
    the ceiling stated in the refusal, one probe teaches the whole number.
    This is ENRICHMENT of an answer we already send, never a feed anyone
    subscribes to — Horae keeps exactly one scheduler, and the concurrency number
    stays a reading it takes, never a setting we push."""

    #: Set ONLY on an admission refusal — {max_in_flight, current_in_flight}.
    admission: dict | None = None

    #: The DISCRIMINATOR, always emitted as an explicit value in the 503 body, never
    #: inferred from which keys are present (@nomia's ruling, 2026-08-29: an absent
    #: key cannot be told apart from one a serializer dropped or an old version never
    #: sent — it fails silently and in the safe-LOOKING direction):
    #:   "admission"    — Iris is full. The fleet is fine; come back in seconds.
    #:   "busy"         — a box exists that could do this, none is free right now.
    #:   "backend_down" — no reachable box, or the chosen one failed. Somebody look.
    #: Default is the conservative reading, so a path that forgets to set it never
    #: quietly downgrades a real outage into "just busy".
    reason: str = "backend_down"
    scope: str = "fleet"                # "fleet" = retry shortly; "request" = this job cannot run as-is


class SeePassError(RuntimeError):
    """A see-pass FAILED for an INFRA reason (timeout / nonzero exit / cold model),
    NOT because the image was un-seeable. The distinction is load-bearing (#117):

      - INFRA failure  → raise THIS → /see_embed maps to 503 Retry-After → the worker
        RETRIES (the eye was cold/busy; the same image will see fine warm).
      - genuinely empty (non-image, truly degenerate) → return {} → /see_embed 422 →
        the worker SKIPS (re-seeing a non-image is pointless).

    THE BUG THIS FIXES (Day 88, the cold-VL strand): see() used to return {} on a
    timeout too, indistinguishable from a real empty. Combined with #116's 422-on-{},
    a render that landed while the VL was cold (e.g. right after an eye restart) got
    PERMANENTLY stranded — PNG on disk, no vector, never in the gallery (2,664 such
    blobs found Day 88). A timeout is a FAILURE, not a result; it must be loud +
    retryable, never a silent empty. See also: the worker should warmup-gate the
    see-pass so a cold call never happens (W4R3Z's half), and there is NO central
    error log yet — these failures only land in scattered per-daemon stderr, which is
    why this went unnoticed until the gallery gap (TODO: a shared failure sink)."""


# ── THE ABORT GUARD: always mx.eval() BEFORE numpy touches an MLX array ──────────
def _mx_settle(x, *, where: str):
    """Force MLX evaluation before handing `x` to numpy. Returns `x` unchanged.

    WHY THIS EXISTS — the Day-20 crash (2026-08-20), which killed Iris four times in
    five days and took the whole server down each time, mid-request:

    MLX is LAZY. `np.asarray(mlx_array)` is what actually runs the GPU work, and it
    runs it from inside CPython's buffer-protocol slot — a C boundary with no C++
    handler above it. When MLX's allocator throws in there (Metal resource limit,
    oversize buffer, …) the exception finds NO CATCH, hits std::terminate, and
    SIGABRTs the entire process. Calling mx.eval() first moves the identical throw
    into a nanobind-wrapped call, which translates it into a normal Python
    RuntimeError. Same failure; survivable instead of fatal.

    MEASURED BOTH WAYS on the same over-limit allocation (scratchpad/catch3.py):
        mx.eval(a)     -> RuntimeError("[metal::malloc] …")   process lives
        np.array(a)    -> libc++abi: terminating due to uncaught exception  ABORT

    READ THIS BEFORE DELETING A `_mx_settle` CALL: wrapping the numpy conversion in
    `try/except Exception` does NOT protect it. It cannot — the process dies at the
    C++ level and no Python exception is ever raised. eye.py's segment() had exactly
    such a try/except around `np.array(state["masks"])` and it caught nothing. The
    guard has to be the eval, not the except. Eval first, always.

    This does NOT fix the underlying buffer leak (task #45) — it converts a total
    outage into one failed request, which the Pool worker requeues without burning
    an attempt (confirmed with @th34 against ticket 30228).
    """
    # Only MLX arrays need settling. SAM3/embed sometimes hand back plain numpy or a
    # list already — evaluating those is a no-op at best and a surprise at worst, so
    # narrow by the value's own module rather than guessing from the call site.
    def _is_mlx(v) -> bool:
        return type(v).__module__.split(".")[0] == "mlx"

    probe = x[0] if isinstance(x, (list, tuple)) and x else x
    if not _is_mlx(probe):
        return x
    try:
        import mlx.core as mx
    except Exception:
        return x                       # no MLX in this process — nothing to settle
    try:
        mx.eval(x)
    except RuntimeError as e:
        msg = str(e)
        if "metal::malloc" in msg or "Resource limit" in msg:
            # The buffer ceiling (or an oversize request). A bounce clears it, so this
            # is transient by the worker's contract: 503, requeue, no attempt burned.
            raise SeePassError(
                f"{where}: MLX GPU allocator exhausted ({msg[:160]}) — Iris needs a "
                f"bounce; see task #45"
            ) from e
        raise
    except Exception:
        # Anything else at eval time is a real compute error — let it surface as-is
        # rather than being mistranslated into a transient.
        raise
    return x


# ── BLINK: the universal PNG stamp (Iris writes into the pixels after render) ──
#
# SPIKE (Day 79): blink USED to live on copia's Moment object — but conceptually it
# is "Iris commits the Moment into the PNG," so it belongs in the EYE. Pulled here
# so everyone-without-copia can stamp. ZERO copia/ontology imports: the SHAPE is
# decided by the VALUE TYPE (list → rdf:Bag, scalar → flat), not an ontology lookup.
# Output is byte-identical to copia.base.write_fields (the copia: namespace =
# the shared Pool vocabulary, so W4R3Z's xmp.rs reads it unchanged).
_XMP_CHUNK = "XML:com.adobe.xmp"
_COPIA_URI = "https://repolex.ai/ontology/copia/"
_RDF_URI = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"


def _xmp_esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def _xmp_ensure_ns(xmp: str) -> str:
    """Ensure xmlns:copia + xmlns:rdf are declared; build a minimal packet if empty."""
    if not xmp.strip():
        return (
            '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
            '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
            f'  <rdf:RDF xmlns:rdf="{_RDF_URI}">\n'
            f'    <rdf:Description rdf:about="" xmlns:copia="{_COPIA_URI}">\n'
            '    </rdf:Description>\n'
            '  </rdf:RDF>\n'
            '</x:xmpmeta>\n'
            '<?xpacket end="w"?>'
        )
    if "xmlns:copia=" not in xmp and "<rdf:Description" in xmp:
        xmp = xmp.replace("<rdf:Description",
                          f'<rdf:Description xmlns:copia="{_COPIA_URI}"', 1)
    return xmp


def _xmp_set_field(xmp: str, field: str, value) -> str:
    """Insert/replace one copia field. List value → rdf:Bag; scalar → flat. The
    shape comes from the VALUE, not an ontology (the no-copia-dep difference)."""
    import re as _re2
    if isinstance(value, (list, tuple)):
        vals = [v for v in value if v is not None and str(v) != ""]
        lis = "".join(f"<rdf:li>{_xmp_esc(v)}</rdf:li>" for v in vals)
        el = f"<copia:{field}><rdf:Bag>{lis}</rdf:Bag></copia:{field}>"
    else:
        el = f"<copia:{field}>{_xmp_esc(value)}</copia:{field}>"
    pat = rf"<copia:{field}>.*?</copia:{field}>"
    if _re2.search(pat, xmp, _re2.S):
        return _re2.sub(pat, lambda _: el, xmp, flags=_re2.S)
    return _re2.sub(r"(</rdf:Description>)",
                    lambda m: f"      {el}\n    {m.group(1)}", xmp, count=1)


# ── nested OBJECT writer (a Sam3Region, a PoseDetection, …) ─────────────────────
# An object stored in a Moment IS an RDF object — its own <rdf:Description
# rdf:about="<iri>"> with rdf:type + ontology-shaped props, NOT JSON / packed
# strings / parallel bags (feedback: png-is-database, objects-are-rdf-objects).
# Lifted from copia.base.write_objects, but DECOUPLED: the Bag-vs-flat shape comes
# from the VALUE TYPE (list → Bag), not a copia.ontology lookup — same no-copia-dep
# rule the field writer follows. Byte-compatible with copia.base so W4R3Z's xmp.rs
# Description-aware reader parses it unchanged.

def _xmp_object_block(iri: str, type_iri: str, props: dict) -> str:
    """One object as a self-contained <rdf:Description rdf:about="<iri>"> block:
    rdf:type + each non-empty prop (list → rdf:Bag, scalar → flat)."""
    lines = [f'  <rdf:Description rdf:about="{_xmp_esc(iri)}">']
    lines.append(f'    <rdf:type rdf:resource="{_xmp_esc(type_iri)}"/>')
    for field, value in props.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple)):
            vals = [v for v in value if v is not None and str(v) != ""]
            lis = "".join(f"<rdf:li>{_xmp_esc(v)}</rdf:li>" for v in vals)
            lines.append(f"    <copia:{field}><rdf:Bag>{lis}</rdf:Bag></copia:{field}>")
        else:
            lines.append(f"    <copia:{field}>{_xmp_esc(value)}</copia:{field}>")
    lines.append("  </rdf:Description>")
    return "\n".join(lines)


def _xmp_set_objects(xmp: str, type_iri: str, objects: list) -> str:
    """Write a list of (iri, props) objects into the packet, each as its OWN
    rdf:Description sibling to the Moment's, inserted before </rdf:RDF>. Idempotent
    per iri: an existing Description for the same rdf:about is replaced (re-segment
    overwrites cleanly). Never touches the Moment's own fields."""
    import re as _re2
    if not objects:
        return xmp
    for iri, props in objects:
        block = _xmp_object_block(iri, type_iri, props)
        existing = _re2.compile(
            rf'\s*<rdf:Description rdf:about="{_re2.escape(_xmp_esc(iri))}">.*?</rdf:Description>',
            _re2.S)
        if existing.search(xmp):
            xmp = existing.sub(lambda _: "\n" + block, xmp)
        else:
            xmp = _re2.sub(r"(\s*</rdf:RDF>)", lambda m: f"\n{block}{m.group(1)}",
                           xmp, count=1)
    return xmp


def _singular(word: str) -> str:
    """Lightweight English singularizer for region descriptors (the rule: store
    `rock`, never `rocks`, so corpus queries don't reconcile plurals). Handles the
    common cases SAM3/Qwen emit; leaves already-singular + irregulars alone. Lifted
    verbatim from copia.moment so the eye mints identical region ids."""
    w = word.strip()
    if len(w) <= 3 or " " in w:          # short words + multi-word phrases: leave
        return w
    for suf, repl in (("ies", "y"), ("ses", "s"), ("ches", "ch"),
                      ("shes", "sh"), ("xes", "x"), ("zes", "z")):
        if w.endswith(suf):
            return w[: -len(suf)] + repl
    if w.endswith("ss"):                  # glass, moss — already singular
        return w
    if w.endswith("s") and not w.endswith("us"):  # rocks→rock, eyes→eye; not cactus
        return w[:-1]
    return w


def _slug_descriptor(raw: str) -> str:
    """Slug a region descriptor for use in an IRI TOKEN (Sam3Region:<slug>/NN).
    A space (or any non-IRI code point) in the id token makes Pool's walker reject
    the NamedNode → the WHOLE region block drops silently on ingest (the multi-word
    bug, pool/docs/2026_07_01_SAM3REGION_DESCRIPTOR_SLUG_CONTRACT.md, W4R3Z). So the
    id token must be IRI-safe: 'concrete wall' → 'concrete-wall'.

    Rule (matches Pool's contract test): lowercase, whitespace → '-', drop anything
    not [a-z0-9-], collapse runs of '-', trim leading/trailing '-'. This is the ID
    TOKEN ONLY — the copia:regionDescriptor LITERAL stays the raw human label. The
    /NN counter groups on the SLUG (not the raw): counter-key == slug-key so the
    ordinal and the id token can't desync, and two distinct raws that slug the same
    get distinct /NN (never a same-subject overwrite). See record_regions."""
    s = _re.sub(r"\s+", "-", raw.strip().lower())
    s = _re.sub(r"[^a-z0-9-]", "", s)
    s = _re.sub(r"-{2,}", "-", s).strip("-")
    return s


def _xmp_read_field_list(xmp: str, field: str) -> list:
    """Read a copia:<field> back as a list — handles both rdf:Bag (multi) and flat
    (scalar). Used to merge into an existing copia:hasRegionId before re-writing it.
    Returns [] if absent. (The read companion to _xmp_set_field, list side.)"""
    import re as _re2
    m = _re2.search(rf"<copia:{field}>(.*?)</copia:{field}>", xmp, _re2.S)
    if not m:
        return []
    inner = m.group(1)
    lis = _re2.findall(r"<rdf:li>(.*?)</rdf:li>", inner, _re2.S)
    if lis:
        vals = lis
    else:                                   # flat scalar — single value
        vals = [_re2.sub(r"<[^>]+>", "", inner).strip()]
    # unescape the entities _xmp_esc wrote
    out = []
    for v in vals:
        v = (v.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")).strip()
        if v:
            out.append(v)
    return out


def _pack_keypoints(pose) -> str:
    """Flatten one detected pose to a compact 'x,y,c;x,y,c;…' string (one ';'
    per joint). Forge/OpenPose entries vary in shape — a flat [x,y,c,x,y,c,…]
    list, or {pose_keypoints_2d:[…]}, or {people:[{pose_keypoints_2d:[…]}]}. We
    dig out the first flat numeric run we find and group it in triples. Returns
    '' if there's nothing numeric (so the caller skips an empty PoseDetection)."""
    def _flat(obj):
        if isinstance(obj, dict):
            for key in ("pose_keypoints_2d", "keypoints", "pose_keypoints"):
                if key in obj:
                    return _flat(obj[key])
            if "people" in obj and obj["people"]:
                return _flat(obj["people"][0])
            return []
        if isinstance(obj, (list, tuple)):
            # nested one level (e.g. [[x,y,c],…]) → flatten; else assume flat run
            if obj and isinstance(obj[0], (list, tuple)):
                return [v for pt in obj for v in pt]
            return list(obj)
        return []
    nums = _flat(pose)
    triples = []
    for i in range(0, len(nums) - 2, 3):
        try:
            x, y, c = float(nums[i]), float(nums[i + 1]), float(nums[i + 2])
        except (TypeError, ValueError):
            continue
        triples.append(f"{x:.4g},{y:.4g},{c:.3g}")
    return ";".join(triples)


def _rewrite_xmp_cid_gated(png_path, transform, *, who: str = "blink") -> str:
    """The CID-gated XMP rewrite core, shared by every stamping verb (blink,
    record_regions, …). Opens the PNG, computes the pixel cid, hands the current
    copia: XMP packet + cid to `transform(xmp, cid) -> xmp`, then re-saves —
    preserving every OTHER text chunk and NEVER touching IDAT. Aborts (raises) if
    the pixel cid changed on write: the gate that proves we only edited text.
    Returns the cid (== momentId)."""
    from pathlib import Path as _P
    from PIL import Image, PngImagePlugin
    import hashlib

    png_path = _P(png_path)

    def _cid_of(im) -> str:
        return "sha256:" + hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()

    im = Image.open(png_path)
    cid = _cid_of(im)
    before = cid

    xmp = (getattr(im, "text", {}) or {}).get(_XMP_CHUNK, "")
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", "replace")
    xmp = _xmp_ensure_ns(xmp or "")
    xmp = transform(xmp, cid)

    # re-save preserving every OTHER text chunk; pixels untouched.
    info = PngImagePlugin.PngInfo()
    for k, v in (getattr(im, "text", {}) or {}).items():
        if k != _XMP_CHUNK:
            info.add_text(k, v)
    info.add_text(_XMP_CHUNK, xmp)
    tmp = png_path.with_suffix(png_path.suffix + ".tmp")
    im.save(tmp, format="PNG", pnginfo=info)
    after = _cid_of(Image.open(tmp))
    if before != after:                       # the gate that must never fire
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{who}: CID changed on write "
                           f"({before} -> {after}); aborted")
    tmp.replace(png_path)
    return cid


def _is_degenerate(text: str) -> bool:
    """True if a VL output is collapsed garbage, not a real description. The
    resident model occasionally slides into a degenerate state and emits
    repeated-char spew ("!!!!!!!!", "........", "aaaaaa") — NON-empty, so a plain
    truthiness check lets it through and stamps junk. Heuristic: starts with 6+ of
    the same char, or the whole string has <=2 distinct non-space characters."""
    if not text:
        return False  # empty is handled separately (not "degenerate")
    s = text.strip()
    if _re.match(r"^(.)\1{5,}", s):           # 6+ leading identical chars
        return True
    compact = s.replace(" ", "")
    if compact and len(set(compact)) <= 2:    # whole thing is ~1-2 chars
        return True
    return False



# ── compose and generate_text on the local model server ──────────────────────
# With vlm.local.enabled, the scene prompt is written by the local model server (the
# same `vlm.local` block the caption relay uses, so one place says where it is) rather
# than the resident text model. Which of the two writes is decided by config alone:
# nothing falls back from one to the other at request time.

class TextServerUnavailableError(RuntimeError):
    """The local model server (vlm.local) did not answer, or answered 5xx or something
    that is not a chat completion. Transient: 503, the caller may retry."""


class TextRequestRejectedError(ValueError):
    """The local model server refused the request with a 4xx. The request is at fault:
    422, carrying the server's own status and body."""

    def __init__(self, upstream_status: int, body: str):
        super().__init__(f"the local model server answered {upstream_status}: {body[:300]}")
        self.upstream_status = upstream_status
        self.body = body


class CapabilityUnconfiguredError(RuntimeError):
    """A route was asked for something this install is not configured to do. The server
    answers 503 {"error": "capability_unconfigured", "capability", "hint"}; `hint` names
    the config key to set."""

    def __init__(self, capability: str, hint: str, detail: str):
        super().__init__(detail)
        self.capability = capability
        self.hint = hint


class ModelsOffError(CapabilityUnconfiguredError):
    """A model was asked for while models.load_at_boot is false.

    The switch means the machine's memory belongs to something else, so loading the MLX
    roster beside it on the first request is the failure the switch exists to prevent.
    Refusing is the point."""


def _models_off() -> bool:
    from . import config
    return config.get("models", "load_at_boot", default=True) is False


def _refuse(kind: str, capability: str):
    raise ModelsOffError(
        capability, "models.load_at_boot",
        f"{kind} is unavailable: models.load_at_boot is false, so this server loads no "
        f"MLX model for it. Set models.load_at_boot: true and restart irisd.")


def _compose_via_qwen_spec():
    from . import config
    s = config.get("vlm", "local", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def _local_text_model_id(spec: dict | None = None) -> str:
    """The model id the local model server is asked for and credited with:
    vlm.local.alias."""
    s = spec if spec is not None else (_compose_via_qwen_spec() or {})
    return str(s.get("alias") or "").strip() or "vlm.local"


def _compose_via_qwen(system: str | None, user: str, max_tokens: int,
                      thinking: bool = False) -> str:
    """system+user → the model's text, from the local model server's OpenAI chat route.
    Serves compose() and generate_text() (which may send no system part).

    Raises TextServerUnavailableError when the server is unreachable, times out,
    answers 5xx or 429 or answers something unreadable, and TextRequestRejectedError
    when it answers any other 4xx. Never returns a silently worse prompt from another model."""
    import httpx
    s = _compose_via_qwen_spec() or {}
    url = str(s.get("url") or "http://127.0.0.1:1219").rstrip("/")
    body = {
        "model": _local_text_model_id(s),
        "max_tokens": max_tokens,
        # thinking OFF: compose wants the scene, not the reasoning that reached it.
        "chat_template_kwargs": {"enable_thinking": thinking},
        # the composer is a writer, not a sampler experiment: keep it close to the
        # settings the resident path uses so swapping the model is the only change.
        "temperature": 0.7, "top_p": 0.8,
        "messages": ([{"role": "system", "content": system}] if system else [])
                    + [{"role": "user", "content": user}],
    }
    try:
        r = httpx.post(f"{url}/v1/chat/completions", json=body,
                       timeout=httpx.Timeout(connect=2.0,
                                             read=float(s.get("timeout_s", 300) or 300),
                                             write=30.0, pool=5.0))
    except httpx.HTTPError as e:      # refused, DNS, timeout, dropped mid-answer
        raise TextServerUnavailableError(
            f"the local model server at {url} did not answer "
            f"({type(e).__name__}: {str(e)[:160]})") from e
    if r.status_code >= 500 or r.status_code == 429:      # down, or busy: come back
        raise TextServerUnavailableError(
            f"the local model server at {url} answered {r.status_code}: {r.text[:300]}")
    if r.status_code >= 400:
        raise TextRequestRejectedError(r.status_code, r.text[:2000])
    try:
        return (r.json()["choices"][0]["message"]["content"] or "").strip()
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise TextServerUnavailableError(
            f"the local model server at {url} answered {r.status_code} with something "
            f"that is not a chat completion ({type(e).__name__})") from e

def _strip_think(text: str) -> str:
    """Drop any thinking-model scaffolding from a generated prompt. Qwen3 is a
    thinking model; even with /no_think it sometimes emits a stray `<think>...`
    block or a bare closing `</think>` before the real answer. Strip a leading
    think block, any orphan tags, and surrounding whitespace so the prompt that
    reaches the renderer is clean prose (render-tells-the-truth: caught this on the
    first /compose call, Day 79)."""
    s = (text or "").strip()
    # a full <think>...</think> block: keep only what's after it
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    # any orphan tags
    s = s.replace("<think>", "").replace("</think>", "")
    return s.strip()


# Map a model name → its model-keyed caption field. The model is encoded IN the
# field name so a re-caption by a different model writes its OWN keyed field and
# never overwrites. Generic here (no copia ontology assumption) — the consumer maps
# these to whatever ontology it likes.
_MODEL_CAPTION_FIELD = {
    "Qwen3-VL-8B": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct-8bit": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct": "qwenvl8bCaption",
    # Qwen3.5-9B (the Day-7 centralized rig). Explicit entry → a STABLE slug decoupled
    # from the config string: the bare sanitizer would yield "qwen359bmlx8bit" (carries the
    # quant suffix, brittle to a reconfig). copia:qwen35vl9bCaption was homed in v0.18
    # (1523f68); this map makes the eye emit that exact predicate name (kit-copia walk,
    # 2026-06-30). copia:caption stays canonical; this is the model-keyed RAW copy.
    "Qwen3.5-9B-MLX-8bit": "qwen35vl9bCaption",
}


def _caption_fields(seen: str, model: str) -> dict:
    """The honest-mirror caption as generic fields: `caption` (canonical
    current-best, the embedding source) AND a model-keyed raw field. Unknown models
    fall back to a sanitized slug so a model swap can't silently drop the keyed copy."""
    short = model.split("/")[-1]
    keyed = _MODEL_CAPTION_FIELD.get(short)
    if keyed is None:
        slug = _re.sub(r"[^a-z0-9]", "", short.lower()) or "vl"
        keyed = f"{slug}Caption"
    return {"caption": seen, keyed: seen}


class Eye:
    """Iris's perception engine — the seeing eye.

    Owns the model lifecycles in ONE place (mlx_vlm state-creep guard included).
    The gazes: see / embed / segment / move / see_pose / generate_text.

    Parameters mirror the original Iris constructor so the CoPIA art-director (which
    will call this over HTTP) sees no behavior change.

    Parameters
    ----------
    model : str           the mlx-vlm model id (Qwen3.5-9B-MLX-8bit)
    dummy_image : Path    1x1 placeholder for text-continuation use of the VL model
    reload_every : int    reload the resident VL every N calls; 0 (default) disables
    timeout : int         per-call subprocess timeout (seconds)
    embed_model : str     the resident embedding model (Qwen3-VL-Embedding-2B-8bit)
    text_model : str      the plain-text LLM (Qwen3.5-9B-MLX-8bit) for generate_text
    """

    def __init__(self, model: str, dummy_image: Path,
                 reload_every: int = 0, timeout: int = 180,
                 embed_model: str = "mlx-community/Qwen3-VL-Embedding-2B-8bit",
                 text_model: str = "mlx-community/Qwen3.5-9B-MLX-8bit",
                 sam3_checkpoint: str | None = None):
        self.model = model
        self.dummy_image = Path(dummy_image)
        self.reload_every = reload_every
        self.timeout = timeout
        self._call_count = 0  # since last (re)load — drives the state-creep guard
        self.embed_model = embed_model
        self._embed = None        # (model, processor) tuple once loaded
        # SAM3 checkpoint: None → hub-default (full-precision sam3-image); a repo id
        # (e.g. "mlx-community/sam3-8bit") → that variant. Read by _load_sam3 (the
        # override hook, now wired through from the tier config). The tier switch uses
        # this to run the lighter 8bit SAM3 on the `medium` tier.
        self.sam3_checkpoint = sam3_checkpoint
        self._sam3 = None         # the built SAM3 image model once loaded
        self._pose_rtmw = None    # rtmlib Wholebody (RTMW, ONNX) once loaded — local pose
        self._spike_root_cached = None  # resolved hy-motion-spike/HY-Motion-1.0 path
        self.text_model = text_model
        self._text_llm = None     # (model, tokenizer) tuple once loaded
        self._aes = None          # (model, tokenizer, model_id, device) once loaded — ERNIE-Image-Aes

    # ── lifecycle ────────────────────────────────────────────────────────────
    def reload(self) -> None:
        """Reset the state-creep counter. (Subprocess gazes get a clean process each
        call; resident gazes drop+reload weights in their own guard.)"""
        self._call_count = 0

    def _maybe_reload(self) -> None:
        if self.reload_every and self._call_count >= self.reload_every:
            print(f"  iris: state-creep guard — reloading VL "
                  f"after {self._call_count} calls", file=sys.stderr)
            self.reload()

    # ── RESIDENT VL (fast-path: load once, loop in-process) ───────────────────
    _resident = None  # (model, processor) once loaded
    _see_template = None

    @property
    def _vl_prompt_templates(self) -> dict:
        """Per-prompt chat-template cache for the /vl dumb runner (lazy instance dict —
        a class-level {} would be shared mutable state across instances)."""
        d = self.__dict__.get("_vl_tmpl_cache")
        if d is None:
            d = self.__dict__["_vl_tmpl_cache"] = {}
        return d

    def _load_vl(self):
        if self._resident is None:
            if _models_off():
                _refuse("the resident VL (see/caption)", "vlm")
            from mlx_vlm import load as _vl_load  # lazy: heavy import
            print(f"  iris: loading RESIDENT VL {self.model} ...", file=sys.stderr)
            self._resident = _vl_load(self.model)
        return self._resident

    def _reload_resident(self):
        """Drop + reload the resident weights to clear in-process state-creep."""
        print(f"  iris: state-creep guard — reloading RESIDENT VL "
              f"after {self._call_count} calls", file=sys.stderr)
        self._resident = None
        self._call_count = 0
        return self._load_vl()

    # ── the describe prompt (literal, anti-flattery) ──────────────────────────
    _SEE_PROMPT = (
        # /no_think: Qwen3/3.5 is a thinking model — without this it prefixes the
        # caption with a <think>...</think> block (Day 89, after the VL swap to
        # Qwen3.5-9B). The directive turns thinking OFF so the caption is clean prose.
        "/no_think\n"
        "Describe ONLY what you actually see in this image — do not guess intent "
        "or backstory. In 2-3 sentences cover: framing, camera angle, lighting, "
        "who/what is depicted, posture, expression, attire, location, mood, and "
        "especially the MEDIUM (photo / oil / charcoal / 3D-render) and visual "
        "STYLE. Be literal. If the subject looks hunched, sad, or distorted, SAY SO."
        # POSITIVE NOUN STEER (Day 92, #figure): deleting "figure" from THIS prompt
        # didn't stop Qwen3.5 from reaching for it in free generation — "a figure" /
        # "a humanoid figure" is the model's default word for an unnamed person, so
        # it surfaced ~half the time post-fix (a coin-flip, not a fix). The cure is a POSITIVE redirect of
        # the default noun, not a deletion. Keep the fork general — share/ingest
        # captions arbitrary people, so woman/man/person all matter.
        " When a person is the main subject, name them naturally as 'the woman', "
        "'the man', or 'the person' — NEVER 'a figure' or 'a humanoid figure'."
        "\n\nThen, on a final line by itself, output:\n"
        "OBJECTS: <comma-separated list of ONLY the distinct, physically-"
        "segmentable things visible — concrete nouns a segmentation model could "
        "outline (person, hand, eye, hair, harp, rock, doorway, sky). EXCLUDE "
        "abstract/style words like lighting, mood, medium, composition, style.>"
        # SCENE TAGS (Day 88, #119): the see-stage twin of the compose checklist —
        # tag the rendered image with the same scene* fields the UI shows. Short
        # values (a phrase each), one per line, blank if not applicable. The parser
        # is forgiving (missing/extra lines are fine); these enrich the Moment so the
        # gallery's scene* fields come from PERCEPTION (what's actually in the pixels),
        # not only the compose-stage prompt narrative.
        "\nThen, after OBJECTS, output a SCENE block — each on its own line, "
        "'key: value', value a short phrase (omit a line if truly N/A):\n"
        "SCENE:\n"
        "sceneCamera: <camera angle — e.g. low angle, eye level, overhead>\n"
        "sceneFraming: <shot framing — e.g. close-up, full body, wide>\n"
        "scenePosture: <body posture — e.g. standing, hunched, seated>\n"
        "sceneGaze: <where the subject looks — e.g. at viewer, away, down>\n"
        "sceneExpression: <facial expression — e.g. calm, alert, sad>\n"
        "sceneAction: <what is happening — e.g. reading, reaching, still>\n"
        "sceneEnergy: <energy level — e.g. quiet, tense, dynamic>\n"
        "sceneMood: <overall mood — e.g. serene, ominous, playful>\n"
        "sceneLighting: <lighting — e.g. soft dusk, harsh, backlit>\n"
        "sceneStyle: <visual style — e.g. painterly, photoreal, surreal>\n"
        "sceneMedium: <medium — e.g. photo, oil, charcoal, 3D render>\n"
        "sceneLocation: <where — e.g. studio, cliffside, server room>"
    )

    # the scene* tags the SEE prompt emits, parsed into Moment fields (Day 88, #119).
    _SCENE_TAG_KEYS = (
        "sceneCamera", "sceneFraming", "scenePosture", "sceneGaze",
        "sceneExpression", "sceneAction", "sceneEnergy", "sceneMood",
        "sceneLighting", "sceneStyle", "sceneMedium", "sceneLocation",
    )

    @staticmethod
    def _strip_footer(text: str) -> str:
        """Strip mlx_vlm's banner WRAPPER off the generated text. Newer mlx_vlm
        prints to STDOUT both a LEADING header ('==========\\nFiles: [...]\\n\\n
        Prompt: <echoed chat-template ending in <|im_start|>assistant>\\n\\n') AND a
        TRAILING stats footer ('\\n==========\\nPrompt: <n> tokens ...'). The real
        model output is BETWEEN them. (Day 83 fix: only the trailing footer was
        stripped before, so the leading 'Files:/Prompt:' banner survived into raw →
        _is_degenerate flagged it → see() silently returned {}. Caught when every
        conv see-pass derived zero nouns.) Handles old output (no banner) unchanged.
        (In CoPIA this lived in qwen_scene.strip_qwen_footer; inlined here.)"""
        if not text:
            return text
        # 1. trailing footer: cut at the LAST '===' divider (stats live after it).
        fm = None
        for fm in _re.finditer(r"\n={3,}\n", text):
            pass
        if fm is not None:
            text = text[:fm.start()]
        # 2. leading banner: mlx_vlm echoes the templated prompt; the real assistant
        # turn begins right after '<|im_start|>assistant'. Keep only what follows the
        # LAST such marker (robust to the prompt itself mentioning the token).
        am = None
        for am in _re.finditer(r"<\|im_start\|>assistant\s*", text):
            pass
        if am is not None:
            text = text[am.end():]
        return text

    @staticmethod
    def _split_seen_and_objects(raw: str) -> tuple[str, list]:
        """Split the see() response into (description, objects). The description is
        everything before the final 'OBJECTS:' line; objects is the comma-split
        tail (stopping at the SCENE: block if present). If no OBJECTS: line, returns
        (raw-minus-SCENE, []) — caption path never breaks."""
        # the SCENE: block (if any) is parsed separately; never let it bleed into
        # desc or the objects list.
        sm = _re.search(r"(?im)^\s*SCENE:\s*$", raw)
        head = raw[:sm.start()] if sm else raw
        m = _re.search(r"(?im)^\s*OBJECTS:\s*(.+?)\s*$", head)
        if not m:
            return head.strip(), []
        desc = head[:m.start()].strip()
        objs = [o.strip().lower() for o in m.group(1).split(",")]
        seen_set, objects = set(), []
        for o in objs:
            o = _re.sub(r"[^a-z0-9 \-]", "", o).strip()
            if o and o not in seen_set and len(o) <= 40:
                seen_set.add(o)
                objects.append(o)
        return desc, objects

    @classmethod
    def _parse_scene_tags(cls, raw: str) -> dict:
        """Pull the SCENE block's 'sceneX: value' lines into a {sceneX: value} dict
        (Day 88, #119). Forgiving: only known _SCENE_TAG_KEYS are kept, blank/N/A
        values dropped, values trimmed + length-capped. Missing block → {}."""
        out = {}
        for key in cls._SCENE_TAG_KEYS:
            mm = _re.search(rf"(?im)^\s*{key}\s*:\s*(.+?)\s*$", raw)
            if not mm:
                continue
            val = mm.group(1).strip().rstrip(".").strip()
            # drop empty / explicit not-applicable values
            if not val or val.lower() in ("n/a", "na", "none", "unknown", "-"):
                continue
            out[key] = val[:120]
        return out

    # ── gaze: SEE (image → honest caption + segmentable objects) ──────────────
    def see(self, image_path: Path | str, max_tokens: int = 460) -> dict:
        """A Qwen-VL pass describing what is ACTUALLY in the image — the honest
        mirror. ONE pass yields TWO things: the anti-flattery DESCRIPTION (the
        embedding source) AND a clean list of segmentable OBJECTS (the segment()
        query list). Subprocess-per-call (clean process, immune to state-creep).

        Returns {"caption": <desc>, "<model>Caption": <desc>, "sceneObjects": [..]}
        (sceneObjects omitted if none parsed); {} on timeout / nonzero exit.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.see: no such image {image_path}", file=sys.stderr)
            return {}
        if _models_off():
            # the subprocess loads the whole VL: a model load like any other
            _refuse("see (a VL subprocess per call)", "vlm")
        self._maybe_reload()
        cmd = [
            "mlx_vlm.generate",
            "--model", self.model,
            "--image", str(image_path),
            "--prompt", self._SEE_PROMPT,
            "--max-tokens", str(max_tokens),
            "--temperature", "0.3",       # faithful, not inventive
            "--skip-special-tokens",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            # #117: a TIMEOUT is UNAMBIGUOUSLY transient (cold/busy model) — the image
            # would see fine warm. Raise loud + retryable, never a silent {} that strands
            # the render. (This is THE cold-VL strand bug; timeout is the only see-failure
            # that's always transient.)
            print("iris.see: pass TIMED OUT (transient)", file=sys.stderr)
            raise SeePassError(f"see timed out after {self.timeout}s (cold/busy VL)")
        finally:
            self._call_count += 1
        if result.returncode != 0:
            # NONZERO EXIT is AMBIGUOUS (verified Day 88 by running it): a non-image makes
            # mlx_vlm exit 1 with a ValueError (PERMANENT — skip is right), and so would a
            # rare model crash (transient). We do NOT raise here: treating nonzero as
            # transient would make the worker RETRY a non-image forever. Return {} → 422 →
            # skip, the safe default. (A genuine crash recovers on the NEXT render anyway;
            # only a timeout is worth the retry, and that's handled above.)
            print(f"iris.see: qwen exit {result.returncode} (treating as un-seeable):\n"
                  f"{result.stderr[-500:]}", file=sys.stderr)
            return {}
        raw = _strip_think(self._strip_footer(result.stdout)).strip()
        if not raw:
            return {}
        seen, objects = self._split_seen_and_objects(raw)
        if _is_degenerate(seen):
            print(f"iris.see: DEGENERATE output: {seen[:30]!r}", file=sys.stderr)
            return {}
        fields = _caption_fields(seen, self.model)
        if objects:
            fields["sceneObjects"] = objects
        fields.update(self._parse_scene_tags(raw))   # #119: scene* tags from the SCENE block
        return fields

    def see_resident(self, image_path: "Path | str", max_tokens: int = 460) -> dict:
        """Resident-model twin of see() — same output, but the model stays loaded
        between calls (the backfill / high-volume fast-path). In-process state-creep
        guard drops+reloads weights every reload_every calls; degenerate output
        forces a reload (the model is in a bad state, not just this image)."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.see_resident: no such image {image_path}", file=sys.stderr)
            return {}
        # Count-based reload: off unless reload_every is set above 0 (the shipped default
        # is 0). The reload on collapsed output further down is the safety net and is
        # always on.
        if self.reload_every and self._call_count >= self.reload_every:
            self._reload_resident()
        model, processor = self._load_vl()
        if self._see_template is None:
            from mlx_vlm.prompt_utils import apply_chat_template
            # enable_thinking=False: Qwen3.5 is a thinking model. WITHOUT this the
            # template primes the turn with an OPEN `<think>` block, so the model
            # dumps its full chain-of-thought ("The user wants...", "1. **Analyze**")
            # as the caption AND runs out of max_tokens before it ever emits the
            # OBJECTS / SCENE block (so scene* tags came back empty). The text /no_think
            # in _SEE_PROMPT does NOT control the template and was being ignored (Day 90).
            # enable_thinking=False emits a pre-closed empty think block → the model goes
            # straight to clean prose + the full structured block. The subprocess see()
            # path already gets this for free (mlx_vlm.generate CLI defaults thinking OFF);
            # only this resident path — the LIVE conversational see — was leaking. This
            # mirrors compose()/compose2() which already pass enable_thinking=False.
            self._see_template = apply_chat_template(
                processor, model.config, self._SEE_PROMPT, num_images=1,
                enable_thinking=False)
        try:
            from mlx_vlm import generate as _vl_generate
            r = _vl_generate(model, processor, prompt=self._see_template,
                             image=str(image_path), max_tokens=max_tokens,
                             temperature=0.3, verbose=False)
            raw = (r.text if hasattr(r, "text") else str(r))
            raw = _strip_think(self._strip_footer(raw)).strip()
        except Exception as e:
            # #117: a generate() exception here is AMBIGUOUS (a non-image raises, so would
            # a crash) — same call as see()'s nonzero-exit: do NOT raise (would retry a
            # non-image forever). Return {} → 422 → skip. The resident path is the
            # high-volume backfill; a real crash recovers on the next item. (The one
            # unambiguously-transient failure — a hard timeout — isn't reachable here:
            # in-process generate() has no subprocess timeout; that's see()'s territory.)
            print(f"iris.see_resident: qwen FAILED ({type(e).__name__}: "
                  f"{str(e)[:160]}) — treating as un-seeable", file=sys.stderr)
            return {}
        finally:
            self._call_count += 1
        seen, objects = self._split_seen_and_objects(raw)
        if _is_degenerate(seen):
            print(f"iris.see_resident: DEGENERATE (reloading VL): {seen[:30]!r}",
                  file=sys.stderr)
            self._reload_resident()
            return {}
        if not seen:
            return {}
        fields = _caption_fields(seen, self.model)
        if objects:
            fields["sceneObjects"] = objects
        fields.update(self._parse_scene_tags(raw))   # #119: scene* tags from the SCENE block
        return fields

    # ── gaze: AES (image → ERNIE-Image-Aes aesthetic score, 0–100) ────────────
    #
    # The scoring protocol is ArtiMuse's canonical `score()` (ERNIE-Image-Aes is an
    # ArtiMuse-initialized InternVL-chat finetune; Baidu's README defers to the ArtiMuse
    # repo for inference). Scores 0–100 are encoded as 101 TWO-LETTER text codes
    # (aa..az / ca..cy / da..dy / ea..ey) so each score is exactly ONE vocab token; the
    # score is the softmax-EXPECTATION over those 101 token logits at the first answer
    # position — one forward pass, no generation loop, fully deterministic. The prompt
    # below is copied VERBATIM from ArtiMuse modeling_artimuse.py score() (including its
    # indentation — the model was trained/evaled against this exact string; do not tidy).

    # Explicit concatenation (not a triple-quote) so the trailing spaces on the first
    # three lines — present in the ArtiMuse source — can't be silently stripped by an
    # editor. Byte-for-byte the string score() builds.
    _AES_SCORE_QUESTION = (
        "\n"
        "        Rate the aesthetics score of the image in 0-100. \n"
        "        In the output format, numbers are replaced by 2 corresponding letters, \n"
        "        and the mapping relationship is: \n"
        "        score 0 to 25: 0-aa, 1-ab, 2-ac, 3-ad, ... , 25-az,\n"
        "        score 26 to 50: 26-ca, 27-cb, 28-cc, 29-cd, ..., 50-cy,\n"
        "        score 51 to 75: 51-da, 52-db, 53-dc, 54-dd, ..., 75-dy,\n"
        "        score 76 to 100: 76-ea, 77-eb, 78-ec, 79-ed, ..., 100-ey.\n"
        "\n"
        "        The answer only outputs 2 corresponding letters.\n"
        "        "
    )

    @staticmethod
    def _aes_token_list() -> list[str]:
        """The 101 score tokens, 0..100 in order (ArtiMuse aes_tokens.py verbatim)."""
        out = []
        for n in range(101):
            if n <= 25:
                first, offset = "a", n
            elif n <= 50:
                first, offset = "c", n - 26
            elif n <= 75:
                first, offset = "d", n - 51
            else:
                first, offset = "e", n - 76
            out.append(first + chr(ord("a") + offset))
        return out

    def _load_aes(self):
        """Lazy-load ERNIE-Image-Aes (bf16, torch/MPS — the one torch-GPU model; RTMW is
        the one ONNX one, everything else MLX). ~16GB resident; first /aes call pays it."""
        if self._aes is None:
            import torch
            from transformers import AutoTokenizer
            from transformers.dynamic_module_utils import get_class_from_dynamic_module
            from . import config as _cfg
            model_id = _cfg.get("aes", "model", default="baidu/ERNIE-Image-Aes")
            device = _cfg.get("aes", "device", default="mps")
            print(f"  iris: loading AES model {model_id} (bf16, {device}) ...",
                  file=sys.stderr)
            # Fetch the remote-code class DIRECTLY (what AutoModel would resolve) so we
            # can shim it BEFORE weight loading: the InternVL remote code predates the
            # transformers-5 tied-weights API (`all_tied_weights_keys`, a dict, is read
            # during load: modeling_utils._move_missing_keys_from_meta_to_device), and
            # this venv is pinned UP by mlx-vlm (transformers>=5.5) so we can't pin down.
            # Safe here because the checkpoint has NO tied weights (lm_head is present +
            # tie_word_embeddings=false top and llm — verified 2026-07-21) → the honest
            # answer for this model is the empty mapping.
            cls = get_class_from_dynamic_module(
                "modeling_internvl_chat.InternVLChatModel", model_id)
            if not hasattr(cls, "all_tied_weights_keys"):
                cls.all_tied_weights_keys = {}   # transformers-5 API shim (no tied weights)
            model = cls.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                use_flash_attn=False).eval().to(device)
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True,
                                                use_fast=False)
            # chat() normally sets this; we drive generate() directly, so set it once.
            model.img_context_token_id = tok.convert_tokens_to_ids("<IMG_CONTEXT>")
            self._aes = (model, tok, model_id, device)
        return self._aes

    def aes(self, image_path: "Path | str") -> dict:
        """image → {"score": float 0–100, "scale", "model"}; {} on unreadable image.
        Single 448px tile (ArtiMuse eval_image.py uses NO dynamic tiling for scoring),
        one forward, expectation over the 101 score-token logits."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.aes: no such image {image_path}", file=sys.stderr)
            return {}
        import torch
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode
        from PIL import Image as _PILImage
        model, tok, model_id, device = self._load_aes()
        try:
            img = _PILImage.open(image_path).convert("RGB")
        except Exception as e:
            print(f"iris.aes: unreadable image ({type(e).__name__}: {e})", file=sys.stderr)
            return {}
        transform = T.Compose([
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        pixel_values = transform(img).unsqueeze(0).to(torch.bfloat16).to(device)

        # Build the query exactly as ArtiMuse score() does, using the model's OWN
        # remote-code conversation module (no second copy of the template logic here).
        mod = sys.modules[type(model).__module__]
        template = mod.get_conv_template(model.template)
        template.system_message = model.system_message
        question = "<image>\n" + self._AES_SCORE_QUESTION
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        image_tokens = "<img>" + "<IMG_CONTEXT>" * model.num_image_token + "</img>"
        query = query.replace("<image>", image_tokens, 1)
        inputs = tok(query, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(
                pixel_values=pixel_values,
                input_ids=inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),
                max_new_tokens=1, do_sample=False,
                output_scores=True, return_dict_in_generate=True,
                pad_token_id=tok.eos_token_id,
            )
        logits = out.scores[0]                    # (1, vocab) — first answer token
        ids = [tok.convert_tokens_to_ids(t) for t in self._aes_token_list()]
        if any(i is None or i == tok.unk_token_id for i in ids):
            print("iris.aes: WARNING — some score tokens missing from vocab", file=sys.stderr)
        sel = logits[0, ids].float()
        score = float(torch.softmax(sel, -1)
                      @ torch.arange(101, dtype=torch.float32, device=sel.device))
        return {"score": round(score, 2), "scale": "0-100", "model": model_id}

    # ── gaze: VL (image + ARBITRARY prompt → raw text) — the dumb model-runner ─
    def vl(self, image_path: "Path | str", prompt: str, *, max_tokens: int = 320,
           temperature: float = 0.3) -> dict:
        """DUMB MODEL-RUNNER (2026-07-16):
        run the resident VL over ONE image with the CALLER'S prompt and return the
        raw text. No parsing, no schema, no scene-tag extraction, no orchestration —
        the caller owns the prompt AND the parse. /see stays the fixed anti-flattery
        caption contract; this is the bare model. First consumer: Selkie's aesthetic
        scoring pass (technical/appeal 1–10 over the Pool corpus, 2026-07-21).

        Returns {"text": <raw>, "model": <id>} — text may be "" (unreadable image /
        model error). The resident-model degenerate net stays armed: garbage output
        triggers the reactive VL reload (protects the SHARED resident model), but the
        raw text is returned regardless — a failed parse on the caller's side is
        their retry signal, and the retry lands on the freshly reloaded model."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.vl: no such image {image_path}", file=sys.stderr)
            return {"text": "", "model": self.model}
        model, processor = self._load_vl()
        # Per-prompt chat template, cached: a 50k-image batch reuses ONE prompt, so
        # templating it once matters; the dict stays tiny (bounded: cleared at 32).
        tmpl = self._vl_prompt_templates.get(prompt)
        if tmpl is None:
            from mlx_vlm.prompt_utils import apply_chat_template
            # enable_thinking=False — same law as see_resident/compose: Qwen3.5 is a
            # thinking model; without this the template opens a <think> block and the
            # chain-of-thought eats the answer (Day 90).
            tmpl = apply_chat_template(processor, model.config, prompt, num_images=1,
                                       enable_thinking=False)
            if len(self._vl_prompt_templates) >= 32:
                self._vl_prompt_templates.clear()
            self._vl_prompt_templates[prompt] = tmpl
        try:
            from mlx_vlm import generate as _vl_generate
            r = _vl_generate(model, processor, prompt=tmpl, image=str(image_path),
                             max_tokens=max_tokens, temperature=temperature,
                             verbose=False)
            raw = _strip_think(self._strip_footer(r.text if hasattr(r, "text") else str(r))).strip()
        except Exception as e:
            print(f"iris.vl: qwen FAILED ({type(e).__name__}: {str(e)[:160]})",
                  file=sys.stderr)
            return {"text": "", "model": self.model}
        finally:
            self._call_count += 1
        if _is_degenerate(raw):
            print(f"iris.vl: DEGENERATE (reloading VL): {raw[:30]!r}", file=sys.stderr)
            self._reload_resident()
        return {"text": raw, "model": self.model}

    # ── gaze: EMBED (image|text → recall vector) ──────────────────────────────
    def _load_embed(self):
        if self._embed is None:
            if _models_off():
                _refuse("the embedding model", "embed")
            from mlx_embeddings.utils import load  # lazy: heavy import
            print(f"  iris: loading embed model {self.embed_model} ...",
                  file=sys.stderr)
            self._embed = load(self.embed_model)
        return self._embed

    def embed(self, item):
        """A retrieval-trained MULTIMODAL embedding — image<->text shared space.
        Model: Qwen3-VL-Embedding-2B-8bit (the embedding-head sibling of the see
        eye). Returns a 1-D, L2-normalized float32 numpy vector (2048-d for this
        model; unit-norm → cosine == dot product).

        `item` : a path (image suffix → {"image": path}; else {"text": s}), or the
        dict form explicitly. Uses the canonical `model.embed([{...}], processor)`.
        """
        import numpy as np
        if isinstance(item, (str, Path)):
            item = {"image": str(item)} if Path(str(item)).suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".webp"} else {"text": str(item)}
        model, processor = self._load_embed()
        # _mx_settle BEFORE np.asarray — an allocator failure inside the numpy
        # conversion aborts the process instead of raising. See _mx_settle.
        out = _mx_settle(model.embed([item], processor), where="embed")
        vec = np.asarray(out, dtype=np.float32).ravel()
        return vec

    def see_embed(self, image_path: "Path | str", max_tokens: int = 320,
                  resident: bool = False) -> dict:
        """The ATOMIC see+embed — one image, both perceptions, returned together (or
        neither). This is the SINGLE SOURCE OF the see-pass classification contract
        (#116/#117): the see-pass has THREE outcomes and a downstream caller treats
        this result as TERMINAL, so they MUST be distinguished (conflating them
        stranded 2,664 renders — the cold-VL bug):

          1. INFRA FAILURE (timeout / model crash) → RAISES SeePassError. Transient:
             the same image sees fine once the VL is warm. Caller retries (the route
             maps this → 503 Retry-After). The #117 fix — a cold-VL race is never a
             silent skip.
          2. GENUINELY UN-SEEABLE (non-image, truly degenerate) → returns {}. The
             caller skips (route maps → 422); re-seeing a non-image is pointless. #116.
          3. OK → returns {caption, …see fields…, "vector": [...], "dim": N}. Embed
             runs ONLY after the see-gate passes, so the caller writes BOTH the caption
             and the .npy or NEITHER (the #111 atomicity: no orphan caption-no-vector).

        The HTTP mapping of these three outcomes lives at the ROUTE edge (both
        /see_embed and /run translate them identically) — this method stays
        web-layer-free so the contract is one tested Python unit, not duplicated route
        prose. `resident` picks the in-process VL (backfill) vs the subprocess see()
        (state-creep-immune, the default).
        """
        fn = self.see_resident if resident else self.see
        result = dict(fn(image_path, max_tokens=max_tokens))  # may raise SeePassError
        if not result:
            return {}                                         # degenerate / non-image
        vec = self.embed(str(image_path))                     # only after the see-gate
        result["vector"] = vec.tolist()
        result["dim"] = int(vec.shape[0])
        return result

    # ── gaze: SEGMENT (image + prompts → grounded regions) ────────────────────
    def _load_sam3(self):
        if self._sam3 is None:
            if _models_off():
                _refuse("SAM3 (segment)", "segment")
            from sam3.model_builder import build_sam3_image_model  # lazy: heavy
            # sam3_checkpoint is a HF REPO ID (e.g. "mlx-community/sam3-8bit"), so it
            # rides `hf_repo` — NOT `checkpoint_path`, which is a literal file PATH
            # (build_sam3_image_model does load_checkpoint(model, checkpoint_path) →
            # a repo id there fails "could not infer file format from extension").
            # None → the builder's own default (mlx-community/sam3-image, full precision).
            repo = getattr(self, "sam3_checkpoint", None)
            print(f"  iris: loading SAM3 model ({repo or 'hub-default sam3-image'}) ...",
                  file=sys.stderr)
            if repo:
                self._sam3 = build_sam3_image_model(hf_repo=repo)
            else:
                self._sam3 = build_sam3_image_model()
        return self._sam3

    @staticmethod
    def _mask_to_polygon(mask_bool, target_verts: int = 16):
        """A SAM3 bool mask (H,W) → a COARSE polygon vertex string 'x0,y0;x1,y1;…'
        (largest external contour, Douglas-Peucker simplified to ~target_verts).
        Returns (poly_str, n_verts) or (None, 0) if the mask is empty."""
        import numpy as np
        import cv2
        # Today's caller hands us an already-settled numpy slice, so this is a no-op —
        # kept because a future caller passing a raw MLX mask would otherwise abort the
        # process here, and that danger should be unreachable rather than remembered.
        m = (np.asarray(_mx_settle(mask_bool, where="mask_to_polygon"))
             .astype(np.uint8)) * 255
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

    def segment(self, image_path, prompts, *, confidence: float = 0.4,
                polygon_verts: int = 16, with_mask: bool = False) -> list:
        """Bind named entities to WHERE they live in the pixels. SAM3 is
        text-promptable, so each prompt is grounded → regions natively. Returns
        plain region dicts; never touches a graph or ontology — the consumer decides
        what the regions mean.

        Returns list[dict], one per detected instance:
            {prompt, score, bbox:[x0,y0,x1,y1], area, polygon:"x,y;…", verts,
             [mask: np.bool array if with_mask]}.  Empty list on failure.
        """
        import numpy as np
        from PIL import Image as _Image
        if isinstance(prompts, str):
            prompts = [prompts]
        try:
            model = self._load_sam3()     # first: refuses here when models are off
            from sam3.model.sam3_image_processor import Sam3Processor  # lazy
            image = _Image.open(str(image_path)).convert("RGB")
            proc = Sam3Processor(model, confidence_threshold=confidence)
            state = proc.set_image(image)
        except ModelsOffError:
            raise                     # the server holds nothing on purpose — say so
        except RuntimeError as e:
            if "metal::malloc" in str(e) or "Resource limit" in str(e):
                # GPU allocator exhausted inside the sam3 backbone — transient,
                # must surface as 503, never a silent empty result (task #45)
                raise SeePassError(
                    f"segment: MLX GPU allocator exhausted in sam3 setup "
                    f"({str(e)[:160]}) — Iris needs a bounce; see task #45") from e
            print(f"iris.segment: setup failed (RuntimeError: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return []
        except Exception as e:
            print(f"iris.segment: setup failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return []

        regions: list = []
        for prompt in prompts:
            try:
                proc.reset_all_prompts(state)
                state = proc.set_text_prompt(state=state, prompt=prompt)
                # _mx_settle BEFORE np.array — the except below CANNOT catch an
                # allocator failure raised inside the numpy conversion; the process
                # just dies. Settling first is what makes this handler real.
                masks = np.array(_mx_settle(state["masks"], where="segment.masks"))
                boxes = np.array(_mx_settle(state["boxes"], where="segment.boxes"))
                scores = np.array(_mx_settle(state["scores"], where="segment.scores"))
            except SeePassError:
                raise            # GPU exhausted — transient, must reach the route as
                                 # a 503, NOT be swallowed into a silent empty region
            except RuntimeError as e:
                if "metal::malloc" in str(e) or "Resource limit" in str(e):
                    # allocator exhausted INSIDE sam3 (set_text_prompt runs the
                    # grounding pass; its mx.eval — the death-#5 fix in
                    # sam3_image_processor — raises this catchably now). Same
                    # transient contract as the _mx_settle sites above.
                    raise SeePassError(
                        f"segment: MLX GPU allocator exhausted in sam3 grounding "
                        f"({str(e)[:160]}) — Iris needs a bounce; see task #45") from e
                print(f"iris.segment: prompt #{prompts.index(prompt)} "
                      f"({len(prompt)} chars) failed "
                      f"(RuntimeError: {str(e)[:120]})", file=sys.stderr)
                continue
            except Exception as e:
                print(f"iris.segment: prompt #{prompts.index(prompt)} "
                      f"({len(prompt)} chars) failed "
                      f"({type(e).__name__}: {str(e)[:120]})", file=sys.stderr)
                continue
            for i in range(len(masks)):
                m = masks[i, 0]
                poly, nv = self._mask_to_polygon(m, target_verts=polygon_verts)
                x0, y0, x1, y1 = (float(v) for v in boxes[i])
                reg = {
                    "prompt": prompt,
                    "score": round(float(scores[i]), 4),
                    "bbox": [round(x0), round(y0), round(x1), round(y1)],
                    "area": int(m.sum()),
                    "polygon": poly,
                    "verts": nv,
                }
                if with_mask:
                    reg["mask"] = m
                regions.append(reg)
        return regions

    # ── gaze: MOVE (text → OpenPose skeleton frames) ──────────────────────────
    # HY-Motion pins torch-2.5/py3.12 with its own venv; this package is mlx-first.
    # Cannot co-import, so we drive the DiT via SUBPROCESS into the spike venv. The
    # spike root is config-resolved (iris.config: paths.hy_motion_spike).
    def _spike_root(self) -> Path:
        if self._spike_root_cached is None:
            root = config.get("paths", "hy_motion_spike")
            if not root:
                raise CapabilityUnconfiguredError(
                    "move", "paths.hy_motion_spike",
                    "move is unavailable: paths.hy_motion_spike is not set (point it at "
                    "the HY-Motion-1.0 dir with local_infer.py + .venv + ckpts/).")
            p = Path(str(root)).expanduser()
            if not (p / "local_infer.py").exists():
                raise FileNotFoundError(
                    f"iris.move: HY-Motion spike not found at {p}. Set "
                    f"paths.hy_motion_spike in iris config (point at the "
                    f"HY-Motion-1.0 dir with local_infer.py + .venv + ckpts/).")
            if not (p / ".venv" / "bin" / "python").exists():
                raise FileNotFoundError(
                    f"iris.move: spike venv missing at {p}/.venv — the DiT needs "
                    f"its own torch-2.5/py3.12 env (see the spike doc's run recipe).")
            self._spike_root_cached = p
        return self._spike_root_cached

    def generate_motion(self, text: str, frames: int = 60, *,
                        rewrite_host: str | None = None,
                        out_dir: "Path | str | None" = None,
                        seed: int = 1) -> Path:
        """TEXT → MOTION (.npz). Runs HY-Motion-1.0-Lite in its own venv; returns
        the SMPL-H .npz path. `frames` @30fps (60=2s, 360=12s, ceiling 540=18s,
        clamped). `rewrite_host` None → --disable_rewrite (proven direct path).
        Raises on failure (motion is explicit, asked-for work — no silent empty)."""
        import json
        import os
        import tempfile
        if frames > 540:
            print(f"  iris.move: {frames}f exceeds the 540 quality ceiling — "
                  f"clamping to 540 (18s).", file=sys.stderr)
            frames = 540
        root = self._spike_root()
        py = str(root / ".venv" / "bin" / "python")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(
            prefix="motion_", dir=str(root / "motion_out")))
        out.mkdir(parents=True, exist_ok=True)
        in_dir = out / "in"
        in_dir.mkdir(exist_ok=True)
        prompt = f"{text}#{int(frames)}#001"
        (in_dir / "clip.json").write_text(json.dumps({"clip": [prompt]}))
        cmd = [py, "local_infer.py",
               "--model_path", "ckpts/tencent/HY-Motion-1.0-Lite",
               "--input_text_dir", str(in_dir), "--output_dir", str(out),
               "--num_seeds", "1", "--disable_duration_est"]
        if rewrite_host:
            cmd += ["--prompt_engineering_host", rewrite_host]
        else:
            cmd += ["--disable_rewrite"]
        env = {"HF_HUB_DISABLE_XET": "1", "USE_HF_MODELS": "1",
               "HY_MOTION_DEVICE": "cpu"}
        print(f"  iris.move: generating {frames}f motion "
              f"({frames/30:.1f}s), text {len(text)} chars", file=sys.stderr)
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                           env={**os.environ, **env})
        npz = out / "clip" / "00000001_000.npz"
        if r.returncode != 0 or not npz.exists():
            raise RuntimeError(
                f"iris.move: HY-Motion failed (rc={r.returncode}); npz "
                f"{'missing' if not npz.exists() else 'present'}. "
                f"stderr tail: {r.stderr[-400:]}")
        return npz

    def npz_to_openpose(self, npz_path: "Path | str", out_dir: "Path | str", *,
                        fps: int = 30, size: int = 512, json_out: bool = True,
                        preview: bool = True) -> Path:
        """MOTION (.npz) → OpenPose BODY_25 frames. Runs the spike's
        npz_to_openpose.py in the spike venv. Returns the frames dir
        (frame_NNNN.png + _keypoints.json + preview.png). Raises on failure."""
        root = self._spike_root()
        py = str(root / ".venv" / "bin" / "python")
        script = str(root.parent / "npz_to_openpose.py")
        out_dir = Path(out_dir)
        cmd = [py, script, str(npz_path), str(out_dir),
               "--fps", str(fps), "--size", str(size)]
        if json_out:
            cmd.append("--json")
        if preview:
            cmd.append("--preview")
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
        n_frames = len(list(out_dir.glob("frame_*.png"))) if out_dir.exists() else 0
        if r.returncode != 0 or n_frames == 0:
            raise RuntimeError(
                f"iris.move: npz_to_openpose failed (rc={r.returncode}, "
                f"{n_frames} frames). stderr tail: {r.stderr[-400:]}")
        print(f"  iris.move: {n_frames} OpenPose frames -> {out_dir}",
              file=sys.stderr)
        return out_dir

    def move(self, text: str, frames: int = 60, out_dir: "Path | str | None" = None,
             **kw) -> dict:
        """TEXT → OpenPose skeleton frames in one call (generate_motion +
        npz_to_openpose). Returns {npz, frames_dir, n_frames, seconds}. The skeleton
        frames ARE the deliverable. Raises on failure."""
        import tempfile
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="move_"))
        out.mkdir(parents=True, exist_ok=True)
        npz = self.generate_motion(text, frames, out_dir=out / "motion", **kw)
        frames_dir = self.npz_to_openpose(npz, out / "openpose")
        n = len(list(frames_dir.glob("frame_*.png")))
        return {"npz": str(npz), "frames_dir": str(frames_dir),
                "n_frames": n, "seconds": round(n / 30, 2)}

    # ── text LLM (MLX Qwen3.5-9B — the centralized rig) ───────────────────────
    def _load_text_llm(self):
        if self._text_llm is None:
            if _models_off():
                _refuse("the text LLM", "text")
            from mlx_lm import load as _lm_load  # lazy: heavy import
            print(f"  iris: loading TEXT LLM {self.text_model} ...", file=sys.stderr)
            self._text_llm = _lm_load(self.text_model)
        return self._text_llm

    def generate_text(self, prompt: str, *, system: str | None = None,
                      max_tokens: int = 256, no_think: bool = True) -> str:
        """Plain text generation via the resident text LLM (Qwen3.5-9B).

        SAMPLING (Day 9): Qwen3.5 needs its OWN params or it degenerates — with bare
        mlx_lm defaults (presence_penalty=0) it runs away into looping tag-soup, and it
        does NOT honor Qwen3's /no_think soft-switch token (that's a Qwen3-only convention
        Qwen3.5 ignores). So: instruct-mode general-task sampling (temp=0.7, top_p=0.8,
        top_k=20) + presence_penalty=1.5 to stop the loops, and thinking is suppressed via
        the TEMPLATE flag (enable_thinking=False), never the dead /no_think prepend.

        `system` set → apply the model's CHAT TEMPLATE with a system+user split, so
        an instruction-heavy prompt (the composer) is understood as a role, not
        continued as text. Without this the model echoes 'output only the prompt,
        no lists…' back instead of writing the scene (the Day-82 compose regression).
        Falls back to the raw-string path if the tokenizer has no chat template.

        With vlm.local.enabled this goes to the local model server instead, the same
        writer compose() uses, and the resident text model is not touched. That
        server down → TextServerUnavailableError (503); it refusing the request →
        TextRequestRejectedError (422). No fallback to the resident model."""
        if _compose_via_qwen_spec() is not None:
            return _strip_think(_compose_via_qwen(system, prompt, max_tokens,
                                                  thinking=not no_think))
        model, tok = self._load_text_llm()   # first: refuses here when models are off
        from mlx_lm import generate as _lm_generate
        from mlx_lm.sample_utils import make_sampler, make_logits_processors
        if system is not None and getattr(tok, "chat_template", None):
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": prompt}]
            text = tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
                enable_thinking=not no_think)
        else:
            # no chat template: best-effort raw path. /no_think is INERT on Qwen3.5
            # (kept only for a non-3.5 fallback model); thinking is template-gated above.
            text = ("/no_think\n" + prompt) if no_think else prompt
        sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20, min_p=0.0)
        logits_processors = make_logits_processors(presence_penalty=1.5)
        return _lm_generate(model, tok, prompt=text, max_tokens=max_tokens,
                            verbose=False, sampler=sampler,
                            logits_processors=logits_processors)

    # ── forge sdapi POST: the ONE talker + the load-bearing error taxonomy ─────
    #
    # ── RENDER: prompt + loras → PNG bytes (the headless-Moments paint pass) ───
    #
    # SPIKE (Day 79): the render that used to live in copia (MomentPipeline._render
    # → scripts/copia-gen). Pulled into Iris because THERE IS NO MomentPipeline
    # for everyone else — a squaddie with just git-lex + Pool + Iris has no copia
    # package. So the eye that already SEES also RENDERS. Self-contained forge sdapi
    # client (ported from copia-gen's proven wire protocol), ZERO copia imports.
    #
    # CRITICAL (the bug that drove this, Day 79): LoRAs come ONLY from the `loras`
    # arg (the brief). This NEVER reads CoPIA's UI armed tray (.armed_lora.json) —
    # that coupling is exactly what leaked 5 UI-armed LoRAs into a "base"
    # conversational render. Conversational passes loras=[] → genuinely base. CoPIA's
    # creative armed tray stays CoPIA's business, fully decoupled.
    def render(self, prompt: str, *,
               loras: list | None = None,
               width: int | None = None, height: int | None = None, steps: int | None = None,
               seed: int | None = None, guidance: float | None = None,
               negative: str | None = None, sampler: str | None = None,
               cfg_scale: float | None = None, batch_size: int | None = None,
               scheduler: str | None = None, n_iter: int | None = None,
               reference_b64: str | None = None,
               reference_strength: float | None = None) -> tuple[bytes, dict]:
        """prompt (+ explicit loras) → (PNG bytes, provenance) via NeoForge sdapi.

        loras: list of {"name","strength"} OR "name:strength" strings. Empty/None →
        BASE (no lora tags). Ride INLINE in the prompt as <lora:name:wt> (the forge
        wire protocol).

        NO CODE-MINTED DEFAULTS: every render param (width/height/steps/
        sampler/guidance/cfg_scale/reference_strength) is OMITTED from the sdapi payload
        when its arg is None → the FORGE's own configured value wins. The eye never invents
        a value the caller didn't pass — a value on the wire means someone asked for it.
        (For Klein, guidance rides as distilled_cfg_scale; if the caller wants the distilled
        model's guidance they pass it, else the forge decides.) reference_b64 set → img2img.
        Raises on failure (the worker decides retry/dead). The active render server is
        resolved by neoforge_proxy (THE ONE sdapi interface) — no per-call URL override.

        Returns (png, provenance). provenance = THE RECEIPT (#135), read from forge's
        own `info` JSON so it's the RESOLVED truth (the seed forge actually rolled,
        the model it actually loaded — 'flux-2-klein-4b', NOT the 'schnell' the UI was
        falling back to). Keyed in copia's CANONICAL gather_provenance names so /blink
        stamps read straight back into the gallery: genModel, genSteps, seed (NB:
        copia names the seed 'seed', not 'genSeed'), width, height, genLoras (list of
        name:strength). genModelHash/genGuidance/genSampler are extra honesty (no
        dedicated copia: property — they ride as-is for the headless receipt)."""
        import base64
        import datetime as _dt
        import json as _json          # info-blob parsing (submit itself is neoforge_proxy)
        import time as _time          # render-span timing for the metadata log

        # normalize loras → {"name","strength"} (accept strings too)
        norm = []
        for entry in (loras or []):
            if isinstance(entry, dict):
                name = entry.get("name") or entry.get("file") or ""
                strength = entry.get("strength", entry.get("scale", 1.0))
            elif ":" in str(entry):
                name, s = str(entry).rsplit(":", 1)
                strength = float(s)
            else:
                name, strength = str(entry), 1.0
            if name:
                norm.append({"name": name, "strength": strength})
        lora_tags = "".join(" <lora:%s:%s>" % (l["name"], l["strength"]) for l in norm)

        # NO CODE-MINTED DEFAULTS: the eye NEVER invents a render param the
        # caller didn't pass — INCLUDING batch_size. Every field is OMITTED from the sdapi
        # payload when unset → the forge's OWN configured value wins. A value on the wire
        # means the caller asked for it, full stop — one place to look when behavior
        # surprises you. The prompt is the only unconditional field (there is no render
        # without it). If the forge's batch default yields >1 image, the return path below
        # surfaces it LOUD rather than silently keeping [0] (no silent drop, no hidden 1).
        # DEFUSE FORGE'S PROMPT KEYWORDS (2026-08-23 — the OOM that looked like
        # everything else). In A1111/forge, a STANDALONE UPPERCASE `AND` is the
        # composable-diffusion operator: it splits the prompt into separate
        # conditionings that are each sampled and then combined, so one AND roughly
        # DOUBLES the conditioning batch. `BREAK` is the same family — it pads to a
        # fresh 75-token chunk. On a card already holding ~18GB of models at
        # 1536x1536, that extra conditioning is exactly the few hundred MB that turns
        # a working render into `torch.OutOfMemoryError`. Worse than a clean failure:
        # forge partially unloads weights and KEEPS SAMPLING, so the image that comes
        # back is quietly garbage rather than an error.
        #
        # Ordinary prose triggers it — "SUBJECT: a woman AND a man" is a control
        # sequence to forge and a sentence to everyone else. So neutralise the case
        # (forge only honors these uppercase; "And"/"Break" are plain words) and say
        # so out loud — a silent rewrite of someone's prompt would be its own trap.
        # \b keeps HANDS / GRAND / ANDROID / BREAKFAST untouched.
        clean_prompt, n_defused = _re.subn(
            r"\b(AND|BREAK)\b", lambda m: m.group(1).capitalize(), prompt)
        if n_defused:
            print(f"  iris.render: defused {n_defused} forge keyword(s) "
                  f"(AND/BREAK → And/Break) — uppercase forms add conditioning and "
                  f"OOM the forge", file=sys.stderr)
        payload = {
            "prompt": clean_prompt + lora_tags,
        }
        if width is not None:
            payload["width"] = int(width)
        if height is not None:
            payload["height"] = int(height)
        if steps is not None:
            payload["steps"] = int(steps)
        if sampler is not None:
            payload["sampler_name"] = sampler
        if guidance is not None:
            payload["distilled_cfg_scale"] = float(guidance)   # Klein carries guidance here
        if cfg_scale is not None:
            payload["cfg_scale"] = float(cfg_scale)
        if batch_size is not None:
            payload["batch_size"] = int(batch_size)
        if scheduler is not None:
            payload["scheduler"] = scheduler                   # sdapi-native (respec) — separate from sampler_name
        if n_iter is not None:
            payload["n_iter"] = int(n_iter)
        if negative:
            payload["negative_prompt"] = negative
        if seed is not None:
            payload["seed"] = int(seed)
        endpoint = "/sdapi/v1/txt2img"
        if reference_b64:
            payload["init_images"] = [reference_b64]
            if reference_strength is not None:            # unset → forge's own denoise default
                payload["denoising_strength"] = float(reference_strength)
            endpoint = "/sdapi/v1/img2img"
            # i2i DIMS = the SOURCE image's NATIVE size (Day 93 fix, the i2i-path wedge):
            # if the requested width/height differ from the init_image's actual dims, forge
            # must resize + RE-ENCODE the latent on top of the denoise — a heavy path that
            # times out the quant-encoder-constrained forge (3-for-3 i2i timeouts while
            # txt2img conv sailed through). Measuring the source + rendering AT its native
            # dims removes the resize entirely. (Eye reads the bytes it already holds — no
            # forge contact.) Falls back to the requested w/h if the source can't be read.
            try:
                from PIL import Image as _Image
                import io as _io
                with _Image.open(_io.BytesIO(base64.b64decode(reference_b64))) as _src:
                    sw, sh = _src.size
                if sw and sh:
                    payload["width"] = int(sw)
                    payload["height"] = int(sh)
            except Exception as _e:
                print(f"iris.render: i2i source-dims read failed ({type(_e).__name__}); "
                      f"using requested {width}x{height} (resize-wedge risk)", file=sys.stderr)

        # Render: POST + wait for the image. NeoForge's sdapi is synchronous — the POST
        # blocks in the server's queue_lock (which FIFO-round-robins us against UI tabs +
        # other renders), then returns the image. NO timeout (a queued render is waiting
        # its turn, not stuck), NO progress poll (the server queues us; we just wait). The
        # proxy resolves the ACTIVE render server itself. Same 503-bounce taxonomy: an
        # unreachable/5xx backend → RenderUnavailableError; a 4xx → RuntimeError.
        from . import neoforge_proxy
        # Metadata-only outbound log — the params, never the prompt. Paired with the
        # OK/FAIL line below so a render is legible as a span (sent → outcome) rather
        # than a single event, which is what makes a STALL distinguishable from a
        # slow render: a sent line with no outcome line is a render still in flight.
        _t0 = _time.monotonic()
        _sent = neoforge_proxy.loggable(payload)
        print(f"  iris.render: → {endpoint} {_sent} "
              f"loras={len(norm)} backend={neoforge_proxy.active_url()}",
              file=sys.stderr)
        try:
            body = neoforge_proxy.submit_render(endpoint, payload, what="render")
        except Exception as _ex:
            # NEVER DISCARD AN UPSTREAM ERROR (the 1,246-HTTP-500 lesson): log the
            # failure WITH the outbound params at the moment it happens. Relaying the
            # exception to the caller is NOT logging — the caller may swallow it, and
            # then the only record of what we sent is gone. The exception text carries
            # the upstream's own body (neoforge_proxy attaches it); this line carries
            # what we sent, and the pair is what makes a failure diagnosable later.
            print(f"  iris.render: FAIL after {_time.monotonic() - _t0:.1f}s "
                  f"{type(_ex).__name__}: {_ex} "
                  f"| sent {_sent} endpoint={endpoint} "
                  f"backend={neoforge_proxy.active_url()}", file=sys.stderr)
            raise

        images = body.get("images") or []
        if not images:
            raise RuntimeError(f"forge returned no images (keys={list(body.keys())})")
        # BATCH (2026-08-26): the eye returns EVERY image the forge produced, in
        # forge's own order. This used to RAISE on len>1 — the contract was one PNG, and
        # silently keeping [0] would have hidden a forge batch default nobody asked for.
        # Horae now sends deliberate batch requests (batch_size / n_iter) and splits the
        # result itself before handing images to Pool, so >1 is an expected outcome rather
        # than a misconfiguration. The list is ALWAYS the shape; single-image callers
        # take [0]. NB the two knobs differ in cost: batch_size renders simultaneously
        # (multiplies VRAM — the scarce thing on the render box), n_iter renders sequentially
        # (costs wall-clock only). The eye passes both through and pins neither.
        pngs = []
        for i, b64 in enumerate(images):
            raw = base64.b64decode(b64)
            if raw[:8] != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"forge image[{i}] not a PNG ({len(raw)} bytes)")
            pngs.append(raw)

        # ── THE RECEIPT (#135): read forge's own `info` JSON for resolved truth ──
        # forge returns info as a JSON-encoded STRING. The resolved seed lives here
        # (we sent none → forge rolled one), as does the model name it actually
        # loaded. We re-key into copia's gen* names so the worker can /blink a
        # receipt the gallery reads instead of forge's embedded 'schnell' fallback.
        info = {}
        raw_info = body.get("info")
        if isinstance(raw_info, str):
            try:
                info = _json.loads(raw_info)
            except _json.JSONDecodeError:
                info = {}
        elif isinstance(raw_info, dict):
            info = raw_info
        provenance = {
            "genModel": info.get("sd_model_name"),
            "genModelHash": info.get("sd_model_hash"),
            "seed": info.get("seed"),                       # copia's name is 'seed'
            # provenance = the forge's RESOLVED truth (what it actually rendered with),
            # never a code-minted default. info carries the resolved value; fall back to the
            # caller's request only if present, else None (unknown, not invented).
            "genSteps": info.get("steps"),
            "genGuidance": info.get("distilled_cfg_scale",
                                    float(guidance) if guidance is not None else None),
            "genSampler": info.get("sampler_name"),
            "genLoras": ["%s:%s" % (l["name"], l["strength"]) for l in norm],
            # forge's RESOLVED dims (it echoes what it actually rendered, incl. its own
            # default when we sent none); fall back to the requested value only if present.
            "width": info.get("width", int(width) if width is not None else None),
            "height": info.get("height", int(height) if height is not None else None),
            # ── v0.17 render-side facts the eye owns (copia.ttl homes these) ──
            # renderPrompt = the FULL assembled diffusion string actually sent (prompt +
            # the inline lora tags) — distinct from copia:promptFragment (the UI append
            # channel) and copia:sceneNarrative (the pre-render wish-prose). This is the
            # realized prompt, the audit-truth of what the forge actually saw.
            "renderPrompt": payload["prompt"],
            # renderRequest = the full sdapi request blob, verbatim. The eye knows exactly
            # what it sent; stamping it makes a render re-creatable from its own Moment.
            "renderRequest": _json.dumps(payload),
            # renderTimestamp = when this render landed (single-valued). The eye is the
            # only place that knows the real render time.
            "renderTimestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        # drop None so a sparse forge response never stamps blank receipt fields
        provenance = {k: v for k, v in provenance.items() if v is not None}

        # ── FORGE'S OWN INFO BLOB, VERBATIM (2026-08-26) ──────────────────────────
        # Handed over unchanged. Not split, not reordered, nothing derived from it.
        # A batch reports one seed per image in here (all_seeds); reading that is the
        # caller's job. A gateway that edits the payload is not a gateway.
        #
        # The leading underscore is LOAD-BEARING, not style: every key in provenance
        # gets written into the PNG verbatim on the /run path, and `_`-prefixed keys
        # are skipped there (see _see_and_stamp). That is what lets this reach callers
        # without ever touching an image.
        provenance["_forge_info"] = info

        # ── THE RENDER LOG (2026-08-26): METADATA, never CONTENTS ─────────────
        # Iris is the one door every render leaves through, so it is the only place a
        # complete performance record can be kept — this line is that record.
        #
        # PARAMETERS ONLY, NO PROMPT TEXT. Deliberate, and the reason is not privacy:
        # the prompt is already stored in THREE places that outlive this log — Horae's
        # ticket, the Pool Moment, and forge's own `parameters` chunk inside the PNG.
        # A fourth copy in a log file is duplication that ages badly (logs rotate, the
        # Moment does not) and it buries the numbers we actually read this line for.
        # `renderPrompt` / `renderRequest` still ride in the RETURNED provenance — that
        # is data for Pool to stamp, a different thing from an operator log.
        #
        # WHAT'S HERE AND WHY: elapsed + steps + dims + batch are the throughput
        # numbers (seconds-per-image is the figure that tells us whether a config change
        # helped); backend names WHICH box served it, which becomes load-bearing the day
        # capacity is more than one machine; bytes catches a silently-truncated image.
        _elapsed = _time.monotonic() - _t0
        _n = len(pngs)
        print(f"  iris.render: OK {_n} image(s) in {_elapsed:.1f}s "
              f"({_elapsed / max(_n, 1):.1f}s/img) "
              f"dims={provenance.get('width')}x{provenance.get('height')} "
              f"steps={provenance.get('genSteps')} "
              f"sampler={provenance.get('genSampler')} "
              f"batch_size={payload.get('batch_size')} n_iter={payload.get('n_iter')} "
              f"seed={provenance.get('seed')} model={provenance.get('genModel')} "
              f"loras={len(norm)} bytes={sum(len(p) for p in pngs)} "
              f"backend={neoforge_proxy.active_url()} endpoint={endpoint}",
              file=sys.stderr)
        return pngs, provenance

    # ── UPSCALE: the forge sits idle between 3s renders — fill it (Day 81) ──────
    #
    # A landed render is 1024×1536 native. ESRGAN 2× → 2048×3072 in ~4s, fits in the
    # idle GPU window the PoolRenderQueue freed up. This is NOT a re-render: the
    # forge's Extras pass (extra-single-image) feeds the PNG through the learned
    # upscaler with no diffusion. The eye owns all forge contact — the worker never
    # learns the forge URL — so upscale lives next to render(), same URL resolution.
    def upscale(self, png_bytes: bytes, *,
                scale: float = 2.0, upscaler: str = "ESRGAN") -> bytes:
        """PNG bytes → upscaled PNG bytes via NeoForge sdapi extra-single-image.
        Learned upscale (no diffusion), so it fits the idle window between renders.
        Raises on failure — the worker treats a miss as best-effort (a landed render is
        never lost).

        Goes through neoforge_proxy.submit_gpu_job — THE ONE sdapi interface (see that
        module). Non-blocking guard: an upscale that arrives while a render is in flight is
        rejected → 503 → Pool requeues, no burn (there's nothing to salvage mid-upscale)."""
        import base64

        payload = {
            "resize_mode": 0,                      # 0 = upscale by multiplier
            "upscaling_resize": float(scale),
            "upscaler_1": upscaler,
            "image": base64.b64encode(png_bytes).decode(),
        }
        from . import neoforge_proxy
        body = neoforge_proxy.submit_gpu_job(
            "sdapi/v1/extra-single-image", payload, what="upscale",
            timeout=int(config.get("render", "timeout_secs") or 90))

        img = body.get("image")
        if not img:
            raise RuntimeError(f"forge upscale returned no image (keys={list(body.keys())})")
        out = base64.b64decode(img)
        if out[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError(f"forge upscale result not a PNG ({len(out)} bytes)")
        return out

    # ── BLINK: Iris commits the Moment's fields into the PNG (the stamp) ────────
    #
    # The eye blinks → the moment is committed. cid the pixels, write the fields as
    # copia: XMP (scalar flat, list as rdf:Bag), CID-gated (abort if pixels moved —
    # we only touch text chunks, never IDAT). Returns the cid (== momentId). This is
    # the universal stamp: a headless squaddie passes a flat dict; copia's
    # Moment.blink will pass its DO-as-dict. ONE writer, many callers.
    @staticmethod
    def blink(png_path, fields: dict) -> str:
        """Stamp `fields` into the PNG's copia: XMP, return the pixel cid. Sets
        copia:momentId = cid if not already in fields. Only non-empty fields are
        written. CID-gated: raises if the write moved the pixels."""
        def _transform(xmp: str, cid: str) -> str:
            # momentId IS the cid (ontology contract) — set it unless the caller did.
            to_write = {k: v for k, v in fields.items() if v not in (None, [], "")}
            to_write.setdefault("momentId", cid)
            for field, value in to_write.items():
                xmp = _xmp_set_field(xmp, field, value)
            return xmp
        return _rewrite_xmp_cid_gated(png_path, _transform, who="blink")

    # ── RECORD REGIONS: SAM3 detections → Sam3Region RDF objects in the PNG ─────
    #
    # The eye SEGMENTS (where entities live) AND RECORDS what it found — the write
    # side that used to live in copia.Moment.add_regions, lifted up here, DECOUPLED
    # from copia (its own object writer, no Moment, no ontology lookup). An object
    # stored in a Moment IS an RDF object (png-is-database): each region becomes its
    # own <rdf:Description rdf:about="Sam3Region:<descriptor>/<NN>"> with rdf:type +
    # the 4 region props, and its id rides copia:hasRegion (v0.16: the pixel-evidence
    # channel — regions are NO LONGER Depictable, so NOT copia:depicts which is now the
    # canon-cast-only channel). Caller passes /segment output; the eye stamps. Identity-
    # binding (woman→sylkie) is a later GRAPH join, never SAM3's job.
    _REGION_TYPE = "https://repolex.ai/ontology/copia/Sam3Region"

    @staticmethod
    def record_regions(png_path, regions: list) -> str:
        """Stamp `regions` (iris.segment() output: dicts with prompt|descriptor,
        bbox:[x0,y0,x1,y1], score, polygon) into the PNG as Sam3Region RDF objects.
        Mints `Sam3Region:<descriptor>/<NN>` (descriptor SINGULAR, NN per-descriptor),
        adds each id to copia:hasRegion, writes each region as its own rdf:Description.
        Idempotent per id (re-segment overwrites). CID-gated. Returns the cid.
        No-op (returns cid) on empty regions.

        CHANNEL (copia.ttl v0.16, Day 93): regions ride copia:hasRegionId, NOT copia:depictsId.
        v0.16 removed Sam3Region from copia:Depictable and split pixel-evidence onto its
        own predicate — depicts narrowed to the canon cast (Being/Item/Outfit/Place).
        A depictsId→Sam3Region edge is now an ontology violation (it was the pre-v0.16
        channel — 36k legacy edges in the live graph; a coordinated re-walk re-stamps
        them onto hasRegion). The sub-subject region Descriptions are unchanged — only
        the presence-link channel moved."""
        def _transform(xmp: str, cid: str) -> str:
            if not regions:
                return xmp
            # existing hasRegionId (parse the Bag/flat we may have written earlier)
            region_ids = _xmp_read_field_list(xmp, "hasRegionId")
            counters: dict = {}
            objects: list = []
            for r in regions:
                descriptor = _singular(
                    str(r.get("descriptor") or r.get("prompt") or "").strip().lower())
                if not descriptor:
                    continue
                # Counter groups on the SLUG, not the raw (2026-07-08):
                # the /NN ordinal and the id TOKEN must derive from ONE key or they
                # desync. Two DISTINCT raws that slug IDENTICALLY (e.g. "cloud nine" vs
                # "cloud-nine") would BOTH mint <slug>/01 under group-on-raw — a
                # same-rdf:about collision → the walker last-write-wins one polygon.
                # Group-on-slug gives them /01 + /02 (distinct ids, no overwrite) and is
                # a strict superset: same raw always slugs the same, so it groups the
                # common case identically. The rule: SAM3 emits physical pixel-nouns
                # (rock/wall/shirt), never canon Place/Being names — so slug the label
                # and let the slug BE the region identity. Counter-key == slug-key means
                # the ordinal and the token can't drift by construction.
                slug = _slug_descriptor(descriptor)
                counters[slug] = counters.get(slug, 0) + 1
                # The id TOKEN is slugged (IRI-safe); a space here → walker drops the
                # whole region block on ingest. Both sites that carry this id — the
                # sub-subject rdf:about (via `objects`) AND the hasRegion <rdf:li>
                # membership (via `region_ids`) — derive from this ONE `region_id`
                # string, so they stay in lockstep by construction.
                region_id = f"Sam3Region:{slug}/{counters[slug]:02d}"
                if region_id not in region_ids:
                    region_ids.append(region_id)
                bbox = r.get("bbox")
                props = {
                    # RAW (singularized) descriptor stays the human label — only the
                    # id token above is slugged.
                    "regionDescriptor": descriptor,
                    "regionPolygon": r.get("polygon") or "",
                    "regionBbox": ",".join(str(int(v)) for v in bbox) if bbox else "",
                    "regionScore": r.get("score"),
                }
                objects.append((region_id, props))
            # 1) region ids ride copia:hasRegionId (the v0.16 pixel-evidence channel,
            #    distinct from copia:depictsId = the canon cast). Names carry the Id
            #    suffix as of ontology 0.28 (the id-naming wave).
            xmp = _xmp_set_field(xmp, "hasRegionId", region_ids)
            # 2) each region as its own RDF object node in the same packet
            xmp = _xmp_set_objects(xmp, Eye._REGION_TYPE, objects)
            return xmp
        return _rewrite_xmp_cid_gated(png_path, _transform, who="record_regions")

    # ── RECORD POSE: see_pose detections → PoseDetection RDF objects in the PNG ─
    #
    # The KEYPOINTS half of the pose see-pass: stamp each detected skeleton as its
    # own PoseDetection RDF object (one per person — multi-person falls out exactly
    # like Sam3Region). Pure XMP, NO filesystem: the eye never writes the skeleton
    # PNG itself — same contract as /embed (the eye returns the vector, the CALLER
    # writes the .npy sidecar; here see_pose returns skeleton_png_b64, the WORKER
    # writes pool/poses/<detector>/<YYYY>/<cid>.png). record_pose only records the
    # keypoints + the sidecar PATH it WILL live at, so the graph points at it.
    #
    # Predicate shape (W4R3Z + trip.lex, Day 80): pool:hasPoseDetection → a
    # PoseDetection node carrying poseDetector / poseKeypoints / poseSidecar.
    _POSE_TYPE = "https://repolex.ai/ontology/copia/PoseDetection"

    @staticmethod
    def record_pose(png_path, pose_result: dict, *,
                    detector: str = "dw_openpose_full",
                    sidecar_rel: str | None = None) -> str:
        """Stamp see_pose() keypoints into the PNG as PoseDetection RDF objects (one
        per detected person). `pose_result` is see_pose() output: {keypoints: [pose,
        …], skeleton_png_b64?}. Each pose → PoseDetection:<NN> with poseDetector,
        poseKeypoints (BODY_25 packed 'x,y,c;…'), and (if given) poseSidecar = the
        relative pool/poses path the WORKER will write the skeleton to. The skeleton
        bytes are the caller's job — this is keypoints-only, CID-gated. Returns cid.
        No-op (returns cid) when there are no keypoints."""
        poses = pose_result.get("keypoints") or []

        def _transform(xmp: str, cid: str) -> str:
            if not poses:
                return xmp
            objects = []
            for i, pose in enumerate(poses, start=1):
                packed = _pack_keypoints(pose)
                if not packed:
                    continue
                props = {"poseDetector": detector, "poseKeypoints": packed}
                if sidecar_rel:
                    props["poseSidecar"] = sidecar_rel
                objects.append((f"PoseDetection:{i:02d}", props))
            return _xmp_set_objects(xmp, Eye._POSE_TYPE, objects)
        return _rewrite_xmp_cid_gated(png_path, _transform, who="record_pose")

    # ── COMPOSE: brief → render request (the headless-Moments front pass) ──────
    #
    # SPIKE (Day 79): the front half of the render flow that used to live in copia's
    # MomentPipeline (build_watch_prompt + _project_prompt), pulled into Iris so
    # any git-lex+Pool agent gets it WITHOUT running CoPIA. Takes the structured
    # brief (docs/composer/SPEC.md block model) → returns the render request
    # {prompt, loras, dims} NeoForge expects. compose_model selects WHICH model
    # writes the scene — the experiment: Qwen3-VL-8B (quality bar) vs Qwen3.5-4B
    # (new native-multimodal — can it beat the bigger vision-only one?). Same brief
    # in, compare prompts/images out (render-tells-the-truth).
    #
    # The 15-element scene taxonomy is Iris-owned now (was copia's
    # SCENE_SYSTEM_PROMPT). For the spike it's text-in→text-out via generate_text;
    # the VL path (i2i continuity, #123) is a later swap on the same seam.
    # The COMPOSER instruction (copia/docs/composer/SPEC.md, revised Day 82). Qwen's
    # whole job: take the cast/place/things + what MUST be in the shot + the
    # conversation and write ONE beautiful FLUX prompt. The fifteen elements are a
    # COMPLETENESS CHECKLIST (the forcing function that stops flat renders), NOT a tag
    # output — Qwen emits only the prompt; SEE tags the rendered image afterward.
    # Reads right with almost every block empty (AUGMENT: a bare line → full scene).
    _COMPOSE_SYSTEM = (
        "You are a scene composer for an image renderer. Your whole job: take the "
        "cast, the place, the things, what MUST be in the shot, and the conversation "
        "— and write ONE vivid, concrete image prompt (a single flowing paragraph: "
        "no preamble, no lists, no labels, no explanation).\n\n"
        "Honor MUST-HAVE EXACTLY — never drop or override it; it is the human's "
        "steer, the thing the picture is about. Treat APPEARANCE REFERENCE "
        "(the cast/place/things descriptions) as how a subject LOOKS if visible, NOT "
        "as instructions for pose, framing, or whether the face/body shows — those "
        "come only from MUST-HAVE (a back-view stays a back-view even if the face is "
        "described).\n\n"
        "A complete scene has these fifteen elements: framing, camera, lighting, "
        "energy, characters, action, posture, expression, gaze, attire, location, "
        "objects, mood, medium, style. Where a block specifies one, use it as given. "
        "Where the brief is silent, DECIDE it yourself — whatever fits this scene — "
        "so the picture is complete and beautiful. (If the brief is only a bare line "
        "with no cast or canon, this is your cue to AUGMENT: supply the style, mood, "
        "light, and framing that turn it into art.)\n\n"
        "MEDIUM — DEFAULT TO PHOTOGRAPHIC REALISM unless the brief explicitly asks "
        "otherwise: a real photograph (photorealistic, shot on a real camera — lens, "
        "film grain, natural light, true skin and texture). Do NOT default to "
        "'3D-rendered', 'CGI', 'ultra-realistic 3D', 'smooth surfaces', 'render', or "
        "game-engine looks — those read as plastic/uncanny. Only use a 3D/illustrated/"
        "stylized medium when the brief (must_have/chevron) explicitly calls for it.\n\n"
        "Output ONLY the image prompt."
    )

    def compose(self, brief: dict, *,
                compose_model: str | None = None,
                max_tokens: int = 320) -> dict:
        """brief → {prompt, loras, dims}. The headless front pass.

        brief (subset of SPEC.md, spike shape):
            must_have   : list[str] | str   — binding; what WILL be in the image
            descriptions: str               — appearance reference (NOT gospel)
            conversation: str               — current-moment context (conv source)
            chevron     : str | None        — the steering >>...<< body, if any
            soft_priors : str               — previous-scene / resonance nudge
            loras       : list[str]         — UI-armed tray (direct mode); passthrough
            dims        : [w, h]            — NeoForge dims; defaults to portrait

        Who writes the scene, in this order: `compose_model`, when it names a model
        other than the resident text model (loaded with mlx_lm for this call); else the
        local model server when vlm.local.enabled; else the resident text model. The
        returned `compose_model` names the one that actually wrote the prompt. Returns
        the render request; loras/dims pass through."""
        compose_prompt = self._build_compose_prompt(brief)

        # the experiment seam: a different model id → load+generate with it. Apply the
        # chat template (system+user) here too so the experimental model gets the
        # SYSTEM-role instruction, not a concatenated blob it would echo back.
        if compose_model and compose_model != self.text_model:
            if _models_off():
                # /compose2 is the route that loads a named model on demand
                _refuse("compose with a compose_model override", "text")
            from mlx_lm import load as _lm_load, generate as _lm_generate
            from mlx_lm.sample_utils import make_sampler, make_logits_processors
            print(f"  iris.compose: experimental model {compose_model}",
                  file=sys.stderr)
            model_used = compose_model
            model, tok = _lm_load(compose_model)
            if getattr(tok, "chat_template", None):
                text = tok.apply_chat_template(
                    [{"role": "system", "content": self._COMPOSE_SYSTEM},
                     {"role": "user", "content": compose_prompt}],
                    add_generation_prompt=True, tokenize=False, enable_thinking=False)
            else:
                text = "/no_think\n" + self._COMPOSE_SYSTEM + "\n\n" + compose_prompt
            # same Qwen3.5-friendly sampling as generate_text (presence_penalty
            # stops the runaway loop; bare defaults degenerate on 3.5-class models).
            sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20, min_p=0.0)
            logits_processors = make_logits_processors(presence_penalty=1.5)
            prompt = _lm_generate(model, tok, prompt=text,
                                  max_tokens=max_tokens, verbose=False,
                                  sampler=sampler, logits_processors=logits_processors)
        elif _compose_via_qwen_spec() is not None:
            prompt = _compose_via_qwen(self._COMPOSE_SYSTEM, compose_prompt, max_tokens)
            model_used = _local_text_model_id()
        else:
            prompt = self.generate_text(compose_prompt, system=self._COMPOSE_SYSTEM,
                                        max_tokens=max_tokens)
            model_used = self.text_model

        prompt = _strip_think(prompt)
        # dims on /compose is the COMPOSER's canvas choice, NOT a render knob — it must
        # ALWAYS be a valid [w,h] pair (Pool's ComposeResult.dims is required [u32;2];
        # null breaks strict deserialize). This is a genuine composition decision the eye
        # OWNS, so it picks the canvas when the brief is silent — distinct from the render
        # sdapi params, which the eye omits so the forge decides. (Day 10: the omit-when-
        # unset sweep is for RENDER params; the composer's canvas stays authoritative here.)
        dims = brief.get("dims") or [1024, 1536]   # NeoForge native portrait (2:3)
        loras = brief.get("loras") or []          # direct mode (UI tray); passthrough
        return {"prompt": prompt, "loras": loras, "dims": list(dims),
                "compose_model": model_used}

    # ── compose2: the EXPERIMENT bench (Day 81) ───────────────────────────────
    #
    # A SEPARATE compose path for A/B-ing which LLM writes the best scene prompt,
    # kept off the live compose() so the headless loop is never at risk. Same brief
    # assembly (the only variable is the MODEL), always loads via mlx_lm (plain text
    # LLMs — Qwen3-8B baseline, Qwen3.5-4B upgrade probe). Experimental models are
    # CACHED in _compose_cache so the bench doesn't reload gigabytes per call, and
    # it returns the metrics the bench table wants: tok/s + the loaded prompt.
    _compose_cache: dict = {}

    def _build_compose_prompt(self, brief: dict) -> str:
        """The shared brief→system+sections assembly, factored so compose() and
        compose2() build the IDENTICAL composer prompt (only the model varies).

        Blocks in SPEC.md precedence order, each OMITTED when empty (so AUGMENT — a
        bare must_have line, everything else empty — reads right). DESCRIPTIONS is the
        graph-expanded cast/place/things canon, framed looks-only so it never fights
        MUST-HAVE pose/framing."""
        mh = brief.get("must_have")
        if isinstance(mh, (list, tuple)):
            mh = "\n".join(str(x) for x in mh if str(x).strip())
        # The blocks ONLY (user content). _COMPOSE_SYSTEM is passed as the chat
        # template's SYSTEM role by compose()/compose2() — NOT concatenated here, or
        # the model echoes the instruction instead of writing the scene (Day-82 fix).
        parts: list[str] = []
        if mh:
            parts.append(f"MUST-HAVE (binding, never drop):\n{mh}")
        if brief.get("chevron"):
            parts.append(f"MUST-HAVE intent (from the author): {brief['chevron']}")
        if brief.get("descriptions"):
            parts.append(
                "CAST / PLACE / THINGS — APPEARANCE REFERENCE (how they LOOK if "
                "visible; NOT pose, framing, or whether they show — that's MUST-HAVE):"
                f"\n{brief['descriptions']}")
        if brief.get("graph_other"):
            parts.append(f"GRAPH (honored, below MUST-HAVE): {brief['graph_other']}")
        if brief.get("conversation"):
            parts.append(f"CURRENT MOMENT (what's happening now): "
                         f"{brief['conversation']}")
        if brief.get("prev_seen"):
            parts.append(f"PREVIOUS SCENE (light continuity nudge, lean only where "
                         f"silent): {brief['prev_seen']}")
        if brief.get("soft_priors"):
            parts.append(f"SOFT PRIORS (lean only where silent): "
                         f"{brief['soft_priors']}")
        # No "The image prompt:" trailer — the chat template's add_generation_prompt
        # is the generate cue now. If somehow EVERY block is empty, give the model a
        # minimal nudge so it still composes (shouldn't happen — must_have is always
        # set by the worker — but degrade gracefully rather than send an empty user).
        if not parts:
            parts.append("Compose a complete, beautiful scene.")
        return "\n".join(parts)

    def compose2(self, brief: dict, *, compose_model: str,
                 max_tokens: int = 320) -> dict:
        """EXPERIMENT bench compose — same brief, swappable mlx_lm model, with
        metrics. compose_model is REQUIRED (the whole point is to name the model).
        Returns {prompt, loras, dims, compose_model, tok_per_s, gen_tokens,
        load_s, gen_s} so the bench can fill the {model × speed × quality} table.
        Loaded models are cached across calls (bench loops over briefs, not loads)."""
        import time
        from mlx_lm import load as _lm_load, generate as _lm_generate

        compose_prompt = self._build_compose_prompt(brief)

        load_s = 0.0
        if compose_model not in self._compose_cache:
            print(f"  iris.compose2: loading {compose_model} ...",
                  file=sys.stderr)
            t0 = time.perf_counter()
            self._compose_cache[compose_model] = _lm_load(compose_model)
            load_s = time.perf_counter() - t0
        model, tok = self._compose_cache[compose_model]

        # chat template (system+user) so the bench model gets the SYSTEM-role
        # instruction — matches compose()'s live path (Day-82 fix).
        if getattr(tok, "chat_template", None):
            bench_text = tok.apply_chat_template(
                [{"role": "system", "content": self._COMPOSE_SYSTEM},
                 {"role": "user", "content": compose_prompt}],
                add_generation_prompt=True, tokenize=False, enable_thinking=False)
        else:
            bench_text = "/no_think\n" + self._COMPOSE_SYSTEM + "\n\n" + compose_prompt
        t1 = time.perf_counter()
        raw = _lm_generate(model, tok, prompt=bench_text,
                           max_tokens=max_tokens, verbose=False)
        gen_s = time.perf_counter() - t1

        prompt = _strip_think(raw)
        # token count via the model's own tokenizer (the honest generated length)
        try:
            gen_tokens = len(tok.encode(raw))
        except Exception:
            gen_tokens = len(raw.split())
        tok_per_s = round(gen_tokens / gen_s, 2) if gen_s > 0 else 0.0

        # composer's canvas choice — ALWAYS a valid [w,h] pair (never null; Pool's
        # ComposeResult.dims is required). See the note in compose() above.
        dims = brief.get("dims") or [1024, 1536]
        loras = brief.get("loras") or []
        return {"prompt": prompt, "loras": loras, "dims": list(dims),
                "compose_model": compose_model,
                "tok_per_s": tok_per_s, "gen_tokens": gen_tokens,
                "load_s": round(load_s, 2), "gen_s": round(gen_s, 2)}

    def text_hidden_states(self, text: str):
        """STUB — the 4096-d last-layer hidden states (the conditioning HY-Motion's
        DiT + FLUX.2's TE consume). Plain Qwen3-8B == base encoder; the VL tower
        MUTES motion, so this MUST be the plain text model. Wire model.model(ids)
        → hidden_states[-1] crop when built out."""
        raise NotImplementedError(
            "iris.text_hidden_states — motion/TE encoder job; loader is ready "
            "(_load_text_llm), wire the model.model(ids)->hidden_states[-1] crop "
            "when built out.")

    # ── gaze: SEE_POSE (image → skeleton PNG + COCO-WholeBody-133 keypoints) ────
    #
    # LOCAL, in-process (task #28 CLOSED; forge fallback removed 2026-07-16 —
    # it crashed the render server, so it's gone). Pose runs via RTMW (rtmlib +
    # onnxruntime), so EVERY gaze is on-device and Iris is fully standalone — no
    # forge dependency anywhere in the perception path. RTMW-x-l is current open-source
    # SOTA whole-body (133-kp incl. hands + face + feet, 70.1 COCO-WholeBody AP — better
    # than the DWPose 66.5 it replaced); ~0.26s/image on Apple-Silicon CPU. NOT MLX (no
    # MLX-native whole-body pose model exists as of 2026-07) — the ONE non-MLX local
    # model; onnxruntime CPU is the runtime (CoreML EP available as a future optimization,
    # config pose.device). Weights auto-download to ~/.cache/rtmlib on first use.
    def see_pose(self, image_path: "Path | str", *,
                 with_keypoints: bool = True) -> dict:
        """image → {skeleton_png_b64, keypoints?}; {} on failure. Local RTMW whole-body
        (133-kp). 'Summon don't store' — pose is reconstructable, so failure returns {}
        (best-effort: a missing skeleton never fails a landed Moment)."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.see_pose: no such image {image_path}", file=sys.stderr)
            return {}
        return self._see_pose_rtmw(image_path, with_keypoints=with_keypoints)

    def _load_pose_rtmw(self):
        """Lazy-load the RTMW whole-body model (rtmlib + onnxruntime), once. Mirrors the
        MLX lazy loaders (_load_sam3 etc). mode='performance' selects RTMW-x-l; device
        'cpu' is the safe default (CoreML EP is a future opt via config pose.device)."""
        if self._pose_rtmw is None:
            from rtmlib import Wholebody          # lazy: heavy import, onnxruntime
            device = str(config.get("pose", "device") or "cpu")
            print(f"  iris: loading RTMW whole-body pose (rtmlib/onnxruntime, "
                  f"device={device}) ...", file=sys.stderr)
            self._pose_rtmw = Wholebody(mode="performance", to_openpose=False,
                                        backend="onnxruntime", device=device)
        return self._pose_rtmw

    def _see_pose_rtmw(self, image_path: Path, *, with_keypoints: bool = True) -> dict:
        """LOCAL pose: run RTMW in-process. Returns the same contract as the forge path.
        keypoints = one [[x,y,c],…] list per detected person (133 COCO-WholeBody joints)."""
        import base64
        try:
            import cv2
            import numpy as np
            from rtmlib import draw_skeleton
            model = self._load_pose_rtmw()
            img = cv2.imread(str(image_path))       # BGR ndarray (rtmlib's input format)
            if img is None:
                print(f"iris.see_pose: cv2 could not read {image_path}", file=sys.stderr)
                return {}
            keypoints, scores = model(img)          # (N,133,2) xy, (N,133) conf
        except Exception as e:
            print(f"iris.see_pose: rtmw pose failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return {}
        result = {}
        # skeleton PNG on a black canvas (matches the forge skeleton-image contract)
        try:
            canvas = np.zeros_like(img)
            canvas = draw_skeleton(canvas, keypoints, scores, kpt_thr=0.3)
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                result["skeleton_png_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception as e:                      # skeleton draw is best-effort; keypoints matter more
            print(f"iris.see_pose: skeleton draw failed ({type(e).__name__})", file=sys.stderr)
        if with_keypoints:
            # pack per-person [x,y,c] lists — the shape record_pose/_pack_keypoints expects
            poses = []
            for person_kpts, person_scores in zip(keypoints, scores):
                poses.append([[float(x), float(y), float(c)]
                              for (x, y), c in zip(person_kpts, person_scores)])
            if poses:
                result["keypoints"] = poses
        return result

