"""Eye: Iris's perception engine, as a standalone class.

This is the ENGINE layer: the model lifecycles and the raw gazes that take bytes,
paths or text and return generic, application-agnostic data (captions, vectors,
regions, skeleton frames, poses). It answers "what is in this image", "move this
text", "where is this pose"; the caller decides what to do with the answer. It
contains no web code: server.py maps its results and exceptions to HTTP.

Config-driven (no env vars) through iris.config.

BACKEND POLICY: MLX first, on-device, for Apple Silicon. One vision-language model
(mlx-vlm, chosen by `tier`) writes captions; the text model (mlx-lm, the same model id
on both tiers) serves generate_text and compose; the embed model is
Qwen3-VL-Embedding-2B; SAM3 (mlx) grounds segment; RTMW (onnxruntime, CPU) finds
poses; HY-Motion (its own venv, a subprocess) drives move; ERNIE-Image-Aes (torch)
scores aesthetics. One exception to on-device MLX for text: with vlm.local.enabled,
compose and generate_text write through the local model server (vlm.local.url)
instead of the resident text model. There is no fallback between the two: with
vlm.local enabled and its server down, both answer 503.
"""
from __future__ import annotations

import re as _re
import subprocess
import sys
from pathlib import Path

from . import config


class RenderUnavailableError(RuntimeError):
    """The render server is UNAVAILABLE: transient, not a bad request.

      - unreachable (connection refused, DNS, timeout) or answering 5xx → raise THIS
        → /render answers 503 Retry-After → a caller retries without counting it
        against the job; the same request renders once the server is back.
      - the REQUEST is wrong (the render server answers 4xx) → a plain RuntimeError.

    The one rule: down is not bad. The backend is the problem → 503; the request is
    the problem → not a 503.

    `admission`: when the refusal is admission control rather than a dead backend, the
    raiser attaches {"max_in_flight": N, "current_in_flight": M} and the 503 handler
    copies it into the body, so a caller that finds the concurrency ceiling by probing
    learns the whole number from one refusal. It is a fact stated in an answer Iris
    already sends, never a setting pushed to anyone."""

    #: Set ONLY on an admission refusal — {max_in_flight, current_in_flight}.
    admission: dict | None = None

    #: The DISCRIMINATOR, always emitted as an explicit value in the 503 body, never
    #: inferred from which keys are present (an absent key cannot be told apart from
    #: one a serializer dropped or an older version never sent):
    #:   "admission"    Iris is full. The render servers are fine; come back in seconds.
    #:   "busy"         a server exists that could do this, none is free right now.
    #:   "backend_down" no reachable server, or the chosen one failed.
    #: Default is the conservative reading, so a path that forgets to set it never
    #: quietly downgrades a real outage into "just busy".
    reason: str = "backend_down"
    scope: str = "fleet"                # "fleet" = retry shortly; "request" = this job cannot run as-is


class UnseeableError(ValueError):
    """The image itself cannot be used: no such file, or bytes that do not decode as
    an image. Final for that image → 422; asking again changes nothing."""


class PoseFailedError(RuntimeError):
    """The pose model failed on an image that opens: a failed load, a crash. The
    image is not the problem → 503, and a caller may ask again."""


def _opens_as_image(path) -> bool:
    """Whether the file decodes as an image. Used to tell a bad image from a model
    that crashed on a good one."""
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:                                 # noqa: BLE001 — any failure means no
        return False


class SeePassError(RuntimeError):
    """A see-pass FAILED for an infrastructure reason (a timeout, a cold or busy model,
    an exhausted GPU allocator), NOT because the image could not be seen. The two
    must stay distinct:

      - infrastructure failure → raise THIS → 503 Retry-After → a caller RETRIES (the
        same image will see fine once the model is warm).
      - nothing to see (not an image, collapsed output) → return {} → /see_embed 422
        → a caller SKIPS (seeing a non-image again is pointless).

    A timeout answered as {} would be indistinguishable from a real empty result, and
    a caller that treats empty as final would drop an image that only arrived while
    the model was cold. A timeout is a failure, not a result."""


# ── THE ABORT GUARD: always mx.eval() BEFORE numpy touches an MLX array ──────────
def _mx_settle(x, *, where: str):
    """Force MLX evaluation before handing `x` to numpy. Returns `x` unchanged.

    WHY THIS EXISTS:

    MLX is LAZY. `np.asarray(mlx_array)` is what actually runs the GPU work, and it
    runs it from inside CPython's buffer-protocol slot, a C boundary with no C++
    handler above it. When MLX's allocator throws in there (Metal resource limit,
    oversize buffer, ...) the exception finds NO CATCH, hits std::terminate, and
    SIGABRTs the entire process, mid-request. Calling mx.eval() first moves the
    identical throw into a nanobind-wrapped call, which translates it into a normal
    Python RuntimeError. Same failure; survivable instead of fatal.

    Measured both ways on the same over-limit allocation:
        mx.eval(a)     -> RuntimeError("[metal::malloc] ...")   process lives
        np.array(a)    -> libc++abi: terminating due to uncaught exception  ABORT

    READ THIS BEFORE DELETING A `_mx_settle` CALL: wrapping the numpy conversion in
    `try/except Exception` does NOT protect it. It cannot: the process dies at the
    C++ level and no Python exception is ever raised. The guard has to be the eval,
    not the except. Eval first, always.

    This does not fix whatever exhausted the allocator. It turns a dead process into
    one failed request that a caller can retry.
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
            # The buffer ceiling (or an oversize request). A restart clears it, so
            # this is transient: 503, and the caller retries.
            raise SeePassError(
                f"{where}: MLX GPU allocator exhausted ({msg[:160]}); irisd needs a "
                f"restart"
            ) from e
        raise          # any other compute error surfaces as it is
    return x


def normalize_loras(loras) -> list[dict]:
    """[{"name", "strength"}] from either that shape or "name:strength" strings (a bare
    "name" means strength 1.0). Raises ValueError on an entry it cannot read."""
    if loras is None:
        return []
    if not isinstance(loras, (list, tuple)):
        raise ValueError("loras must be a list")
    norm = []
    for entry in loras:
        if isinstance(entry, dict):
            name = entry.get("name") or entry.get("file") or ""
            strength = entry.get("strength", entry.get("scale", 1.0))
        elif isinstance(entry, str) and ":" in entry:
            name, s = entry.rsplit(":", 1)
            strength = s
        elif isinstance(entry, str):
            name, strength = entry, 1.0
        else:
            raise ValueError(f"lora entry must be an object or a string, not "
                             f"{type(entry).__name__}")
        if isinstance(strength, bool) or not isinstance(strength, (int, float, str)):
            raise ValueError("lora strength must be a number")
        if isinstance(strength, str):
            try:
                strength = float(strength)
            except ValueError:
                raise ValueError("lora strength must be a number") from None
        if name:
            norm.append({"name": str(name), "strength": strength})
    return norm


def _upscale_timeout_secs() -> float:
    """How long /upscale waits for the render server: render.upscale_timeout_secs.
    render.timeout_secs is the key's old name and is still read when the new one is
    absent."""
    for key in ("upscale_timeout_secs", "timeout_secs"):
        v = config.get("render", key)
        if v:
            return float(v)
    return 90.0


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
    """A model was asked for while local_models_load_at_boot is false.

    The switch means the machine's memory belongs to something else, so loading the MLX
    roster beside it on the first request is the failure the switch exists to prevent.
    Refusing is the point."""


def _models_off() -> bool:
    from . import config
    return config.get("local_models_load_at_boot", default=True) is False


def _refuse(kind: str, capability: str):
    raise ModelsOffError(
        capability, "local_models_load_at_boot",
        f"{kind} is unavailable: local_models_load_at_boot is false, so this server loads no "
        f"MLX model for it. Set local_models_load_at_boot: true and restart irisd.")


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
    url = str(s.get("url") or "http://127.0.0.1:7508").rstrip("/")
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
    """Drop any thinking-model scaffolding from generated text. Qwen3 is a thinking
    model; even with thinking off it sometimes emits a stray `<think>...` block or a
    bare closing `</think>` before the real answer. Strip a leading think block, any
    orphan tags, and surrounding whitespace, so what comes back is clean prose."""
    s = (text or "").strip()
    # a full <think>...</think> block: keep only what's after it
    if "</think>" in s:
        s = s.split("</think>", 1)[1]
    # any orphan tags
    s = s.replace("<think>", "").replace("</think>", "")
    return s.strip()


# Map a model name → its model-keyed caption field. The model is encoded IN the field
# name, so a caption written later by a different model lands in its own field and
# never overwrites this one. What the fields mean downstream is the consumer's
# business.
_MODEL_CAPTION_FIELD = {
    "Qwen3-VL-8B": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct-8bit": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct": "qwenvl8bCaption",
    # An explicit entry gives a stable name that does not depend on the config
    # string: the sanitizer below would yield "qwen359bmlx8bit", which carries the
    # quantization suffix and changes with it. `caption` stays the canonical field;
    # this is the model-keyed raw copy.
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


# The SAM3 weights loaded when config names none: the full-precision image model.
SAM3_DEFAULT_REPO = "mlx-community/sam3-image"


class Eye:
    """Iris's perception engine.

    Owns the model lifecycles in one place. The gazes: see / vl / embed / segment /
    see_pose / aes / move, plus generate_text, compose, render and upscale.

    Parameters
    ----------
    model : str           the mlx-vlm model id that writes captions
    dummy_image : Path    1x1 placeholder for text-only use of the VL model
    reload_every : int    reload the resident VL every N calls; 0 (default) disables
    timeout : int         per-call subprocess timeout for see() (seconds)
    embed_model : str     the resident embedding model
    text_model : str      the plain-text LLM for generate_text and compose
    sam3_checkpoint : str | None   a hub repo id for SAM3; None = the builder's default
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
        self._call_count = 0  # calls since the last (re)load; drives the count-based reload
        self.embed_model = embed_model
        self._embed = None        # (model, processor) tuple once loaded
        # SAM3 checkpoint: None → the builder's default (full-precision sam3-image); a
        # hub repo id → that variant. Read by _load_sam3; set from the tier config.
        self.sam3_checkpoint = sam3_checkpoint
        self._sam3 = None         # the built SAM3 image model once loaded
        self._pose_rtmw = None    # rtmlib Wholebody (RTMW, ONNX) once loaded — local pose
        self._spike_root_cached = None  # the resolved paths.hy_motion_spike
        self.text_model = text_model
        self._text_llm = None     # (model, tokenizer) tuple once loaded
        self._aes = None          # (model, tokenizer, model_id, device) once loaded — ERNIE-Image-Aes

    # ── lifecycle ────────────────────────────────────────────────────────────
    def reload(self) -> None:
        """Reset the call counter. (A subprocess gaze gets a clean process each call;
        the resident gazes drop and reload weights in _reload_resident.)"""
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
        """Drop and reload the resident weights, to clear a bad in-process state."""
        print(f"  iris: state-creep guard — reloading RESIDENT VL "
              f"after {self._call_count} calls", file=sys.stderr)
        self._resident = None
        self._call_count = 0
        return self._load_vl()

    # ── the describe prompt (literal, anti-flattery) ──────────────────────────
    _SEE_PROMPT = (
        # /no_think: Qwen3/3.5 is a thinking model; without this it prefixes the
        # caption with a <think>...</think> block. (Qwen3 honours the directive; for
        # Qwen3.5 the chat template's enable_thinking flag does the work.)
        "/no_think\n"
        "Describe ONLY what you actually see in this image — do not guess intent "
        "or backstory. In 2-3 sentences cover: framing, camera angle, lighting, "
        "who/what is depicted, posture, expression, attire, location, mood, and "
        "especially the MEDIUM (photo / oil / charcoal / 3D-render) and visual "
        "STYLE. Be literal. If the subject looks hunched, sad, or distorted, SAY SO."
        # A positive steer for the default noun: left alone, the model calls an
        # unnamed person "a figure" about half the time, and deleting the word from
        # this prompt does not stop it. Naming the word to use instead does.
        " When a person is the main subject, name them naturally as 'the woman', "
        "'the man', or 'the person' — NEVER 'a figure' or 'a humanoid figure'."
        "\n\nThen, on a final line by itself, output:\n"
        "OBJECTS: <comma-separated list of ONLY the distinct, physically-"
        "segmentable things visible — concrete nouns a segmentation model could "
        "outline (person, hand, eye, hair, harp, rock, doorway, sky). EXCLUDE "
        "abstract/style words like lighting, mood, medium, composition, style.>"
        # SCENE tags: short values (a phrase each), one per line, omitted if not
        # applicable. The parser is forgiving (missing or extra lines are fine).
        # They describe what is in the pixels, as perceived.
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

    # the scene* tags the see prompt asks for, parsed into fields of the result
    _SCENE_TAG_KEYS = (
        "sceneCamera", "sceneFraming", "scenePosture", "sceneGaze",
        "sceneExpression", "sceneAction", "sceneEnergy", "sceneMood",
        "sceneLighting", "sceneStyle", "sceneMedium", "sceneLocation",
    )

    @staticmethod
    def _strip_footer(text: str) -> str:
        """Strip mlx_vlm's banner wrapper off the generated text. Newer mlx_vlm
        prints to STDOUT both a LEADING header ('==========\\nFiles: [...]\\n\\n
        Prompt: <echoed chat-template ending in <|im_start|>assistant>\\n\\n') AND a
        TRAILING stats footer ('\\n==========\\nPrompt: <n> tokens ...'). The real
        model output is BETWEEN them, and both must go: a surviving 'Files:/Prompt:'
        banner looks like collapsed output and the caption is thrown away. Output
        with no banner passes through unchanged."""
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
        """Pull the SCENE block's 'sceneX: value' lines into a {sceneX: value} dict.
        Forgiving: only known _SCENE_TAG_KEYS are kept, blank/N/A values dropped,
        values trimmed and length-capped. Missing block → {}."""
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
        """A VL pass describing what is actually in the image. ONE pass yields the
        literal DESCRIPTION, a list of segmentable OBJECTS (a query list for
        segment()) and the scene tags. Subprocess per call: a clean process that loads
        the model, runs once and exits, so no bad state carries over.

        Returns {"caption": <desc>, "<model>Caption": <desc>, "sceneObjects": [..],
        scene*...} (sceneObjects omitted if none parsed); {} when the image cannot be
        seen (missing file, nonzero exit, collapsed output). Raises SeePassError on a
        timeout and ModelsOffError when local_models_load_at_boot is false.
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
            # this interpreter, not a script found on PATH: irisd may be started
            # without its venv's bin directory on PATH
            sys.executable, "-m", "mlx_vlm.generate",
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
            # A timeout is unambiguously transient (a cold or busy model): the image
            # would see fine warm. Raise, retryable; never a silent {}.
            print("iris.see: pass TIMED OUT (transient)", file=sys.stderr)
            raise SeePassError(f"see timed out after {self.timeout}s (cold/busy VL)")
        finally:
            self._call_count += 1
        if result.returncode != 0:
            # A nonzero exit has two causes. A file that is not an image makes mlx_vlm
            # exit 1: final for that file, so {} → 422 → the caller skips it. A crash or
            # an exhausted allocator on an image that opens is the model's trouble, so
            # it is raised as transient → 503 → the caller may ask again.
            print(f"iris.see: qwen exit {result.returncode}:\n{result.stderr[-500:]}",
                  file=sys.stderr)
            if _opens_as_image(image_path):
                raise SeePassError(f"the caption process exited {result.returncode} on an "
                                   "image that opens (a crash or out of memory)")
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
        fields.update(self._parse_scene_tags(raw))   # scene* tags from the SCENE block
        return fields

    def see_resident(self, image_path: "Path | str", max_tokens: int = 460) -> dict:
        """Resident-model twin of see(): same output, but the model stays loaded
        between calls (the fast path for volume). Collapsed output forces a reload of
        the weights (the model is in a bad state, not just this image); reload_every
        above 0 also reloads every that many calls."""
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
            # enable_thinking=False: Qwen3.5 is a thinking model. Without this the
            # template primes the turn with an OPEN `<think>` block, so the model
            # writes its chain of thought as the caption and runs out of max_tokens
            # before the OBJECTS / SCENE block. The /no_think text in _SEE_PROMPT does
            # not control the template. With the flag the template emits a pre-closed
            # empty think block and the model goes straight to the answer. (The
            # subprocess see() gets this from the mlx_vlm.generate CLI's default.)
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
            # A generate() exception here is ambiguous (a non-image raises, and so
            # would a crash): the same call as see()'s nonzero exit. Return {} → 422 →
            # skip rather than have a caller retry a non-image forever.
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
        fields.update(self._parse_scene_tags(raw))   # scene* tags from the SCENE block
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
            # Safe here because the checkpoint has NO tied weights (lm_head is present
            # and tie_word_embeddings is false at the top level and in the llm config),
            # so the empty mapping is the true answer for this model.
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
        """Run the resident VL over ONE image with the CALLER'S prompt and return the
        raw text. No parsing, no schema, no scene tags: the caller owns the prompt and
        the parse. see() is the fixed caption contract; this is the bare model.

        Returns {"text": <raw>, "model": <id>}; text may be "" (unreadable image or
        model error). Collapsed output triggers a reload of the resident VL, which
        every caller shares, but the raw text is returned all the same: a failed parse
        on the caller's side is its signal to retry, and the retry lands on the
        reloaded model."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.vl: no such image {image_path}", file=sys.stderr)
            return {"text": "", "model": self.model}
        model, processor = self._load_vl()
        # Per-prompt chat template, cached: a large batch reuses ONE prompt, so
        # templating it once matters; the dict stays tiny (cleared at 32 entries).
        tmpl = self._vl_prompt_templates.get(prompt)
        if tmpl is None:
            from mlx_vlm.prompt_utils import apply_chat_template
            # enable_thinking=False, as in see_resident and compose: without it the
            # template opens a <think> block and the chain of thought eats the answer.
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
        """A retrieval-trained MULTIMODAL embedding: images and text in one space.
        Returns a 1-D, L2-normalized float32 numpy vector (2048-d for the default
        Qwen3-VL-Embedding-2B; unit-norm, so cosine == dot product).

        `item` : a path (image suffix → {"image": path}; else {"text": s}), or the
        dict form explicitly. Uses the canonical `model.embed([{...}], processor)`.
        """
        if isinstance(item, (str, Path)):
            item = {"image": str(item)} if Path(str(item)).suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".webp"} else {"text": str(item)}
        model, processor = self._load_embed()
        import numpy as np
        # _mx_settle BEFORE np.asarray — an allocator failure inside the numpy
        # conversion aborts the process instead of raising. See _mx_settle.
        out = _mx_settle(model.embed([item], processor), where="embed")
        vec = np.asarray(out, dtype=np.float32).ravel()
        return vec

    def see_embed(self, image_path: "Path | str", max_tokens: int = 320,
                  resident: bool = False) -> dict:
        """See and embed one image, and return both or neither. The see-pass has THREE
        outcomes, and a caller treats this result as final, so they must be told
        apart:

          1. INFRASTRUCTURE FAILURE (a timeout, an exhausted allocator) → RAISES
             SeePassError. Transient: the same image sees fine once the VL is warm.
             The route answers 503 Retry-After and the caller retries.
          2. NOTHING TO SEE (not an image, collapsed output) → returns {}. The route
             answers 422 and the caller skips; seeing a non-image again is pointless.
          3. OK → returns {caption, ...see fields..., "vector": [...], "dim": N}.
             Embed runs only after the see-pass succeeds, so there is never a caption
             without its vector.

        The HTTP mapping lives at the route (/see_embed); this method has no web
        code. `resident` picks the in-process VL or the subprocess see() (the
        default).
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
            # sam3_checkpoint is a hub REPO ID (e.g. "mlx-community/sam3-8bit"), so it
            # rides `hf_repo` — NOT `checkpoint_path`, which is a literal file PATH
            # (build_sam3_image_model does load_checkpoint(model, checkpoint_path) →
            # a repo id there fails "could not infer file format from extension").
            # None → SAM3_DEFAULT_REPO, named here so health can say what was loaded.
            repo = getattr(self, "sam3_checkpoint", None) or SAM3_DEFAULT_REPO
            print(f"  iris: loading SAM3 model ({repo}) ...", file=sys.stderr)
            self._sam3 = build_sam3_image_model(hf_repo=repo)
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
        from PIL import Image as _Image
        if isinstance(prompts, str):
            prompts = [prompts]
        try:
            model = self._load_sam3()     # first: refuses here when models are off
            import numpy as np
            from sam3.model.sam3_image_processor import Sam3Processor  # lazy
            image = _Image.open(str(image_path)).convert("RGB")
            proc = Sam3Processor(model, confidence_threshold=confidence)
            state = proc.set_image(image)
        except ModelsOffError:
            raise                     # the server holds nothing on purpose — say so
        except RuntimeError as e:
            if "metal::malloc" in str(e) or "Resource limit" in str(e):
                # GPU allocator exhausted inside the sam3 backbone: transient, must
                # surface as 503, never a silent empty result
                raise SeePassError(
                    f"segment: MLX GPU allocator exhausted in sam3 setup "
                    f"({str(e)[:160]}); irisd needs a restart") from e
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
                    # grounding pass and evaluates there, so it raises catchably).
                    # Same transient contract as the _mx_settle sites above.
                    raise SeePassError(
                        f"segment: MLX GPU allocator exhausted in sam3 grounding "
                        f"({str(e)[:160]}); irisd needs a restart") from e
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
    # HY-Motion pins torch-2.5/py3.12 in its own venv and cannot be imported beside
    # MLX, so it is driven by SUBPROCESS in that venv. Its directory comes from config
    # (paths.hy_motion_spike).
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

    @staticmethod
    def _move_timeout() -> float:
        """Seconds each move subprocess may run: paths.hy_motion_timeout_secs, default
        900. subprocess.run kills the child and raises TimeoutExpired past it."""
        v = config.get("paths", "hy_motion_timeout_secs")
        try:
            v = float(v) if v else 900.0
        except (TypeError, ValueError):
            v = 900.0
        return v if v > 0 else 900.0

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
                           env={**os.environ, **env}, timeout=self._move_timeout())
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
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                           timeout=self._move_timeout())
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

    # ── text LLM (mlx-lm; the model id comes from the tier) ───────────────────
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
        """Plain text generation via the resident text LLM.

        SAMPLING: Qwen3.5 needs its own parameters or it degenerates. With bare mlx_lm
        defaults (presence_penalty=0) it runs away into looping output, and it does
        not honour Qwen3's /no_think directive. So: instruct-mode sampling (temp=0.7,
        top_p=0.8, top_k=20) with presence_penalty=1.5 to stop the loops, and thinking
        is switched off through the chat template (enable_thinking=False).

        `system` set → apply the model's CHAT TEMPLATE with a system+user split, so
        an instruction-heavy prompt is understood as a role, not continued as text.
        Without this the model echoes the instructions back instead of following
        them. Falls back to the raw-string path if the tokenizer has no chat template.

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
            # no chat template: best-effort raw path. /no_think does nothing on
            # Qwen3.5 (it is here for other models); the template flag above is what
            # switches thinking off.
            text = ("/no_think\n" + prompt) if no_think else prompt
        sampler = make_sampler(temp=0.7, top_p=0.8, top_k=20, min_p=0.0)
        logits_processors = make_logits_processors(presence_penalty=1.5)
        return _lm_generate(model, tok, prompt=text, max_tokens=max_tokens,
                            verbose=False, sampler=sampler,
                            logits_processors=logits_processors)

    # ── RENDER: prompt + loras → PNG bytes ────────────────────────────────────
    #
    # A self-contained sdapi client, so a caller needs nothing but Iris to render.
    # LoRAs come ONLY from the `loras` argument: nothing is read from any other
    # state, so a request with no loras renders with none.
    def render(self, prompt: str, *,
               loras: list | None = None,
               width: int | None = None, height: int | None = None, steps: int | None = None,
               seed: int | None = None, guidance: float | None = None,
               negative: str | None = None, sampler: str | None = None,
               cfg_scale: float | None = None, batch_size: int | None = None,
               scheduler: str | None = None, n_iter: int | None = None,
               reference_b64: str | None = None,
               reference_strength: float | None = None,
               extra: dict | None = None) -> tuple[list[bytes], dict]:
        """prompt (+ explicit loras) → ([PNG bytes, ...], provenance) via sdapi.

        loras: list of {"name","strength"} or "name:strength" strings. Empty/None →
        none. They ride INLINE in the prompt as <lora:name:strength>, which is how
        the render server takes them.

        NO DEFAULTS INVENTED HERE: every render parameter (width/height/steps/
        sampler/guidance/cfg_scale/reference_strength) is OMITTED from the sdapi
        payload when its argument is None, so the render server's own value (or its
        recipe, see neoforge_proxy.apply_family_defaults) wins. A value on the wire
        means someone asked for it. `guidance` is sent as distilled_cfg_scale.
        reference_b64 set → img2img. `extra` carries any other sdapi fields, sent
        as given. Raises on failure. The render server is resolved by neoforge_proxy.

        Returns (pngs, provenance). provenance is the receipt, read from the render
        server's own `info` JSON so it holds what was actually used (the seed it
        rolled, the model it had loaded): genModel, genModelHash, seed, genSteps,
        genGuidance, genSampler, genLoras (name:strength), width, height, plus
        renderPrompt, renderRequest and renderTimestamp, and `_forge_info` (the info
        blob itself)."""
        import base64
        import datetime as _dt
        import json as _json          # info-blob parsing (submit itself is neoforge_proxy)
        import time as _time          # render-span timing for the metadata log

        norm = normalize_loras(loras)
        lora_tags = "".join(" <lora:%s:%s>" % (l["name"], l["strength"]) for l in norm)

        # No parameter is invented here, batch_size included: every field is omitted
        # from the payload when unset, so a value on the wire means the caller asked
        # for it. The prompt is the only unconditional field.
        #
        # DEFUSE THE RENDER SERVER'S PROMPT KEYWORDS. In A1111/forge, a STANDALONE
        # UPPERCASE `AND` is the composable-diffusion operator: it splits the prompt
        # into separate conditionings that are each sampled and then combined, so one
        # AND roughly DOUBLES the conditioning batch. `BREAK` is the same family: it
        # pads to a fresh 75-token chunk. On a card that is nearly full, that extra
        # conditioning turns a working render into an out-of-memory error; and the
        # server may then partially unload weights and keep sampling, so the image
        # that comes back is quietly garbage rather than an error.
        #
        # Ordinary prose triggers it: "a woman AND a man" is a control sequence to the
        # server and a sentence to everyone else. So change the case (only the
        # uppercase forms are operators; "And"/"Break" are plain words) and say so in
        # the log. \b keeps HANDS / GRAND / ANDROID / BREAKFAST untouched.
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
            payload["distilled_cfg_scale"] = float(guidance)   # where distilled models take guidance
        if cfg_scale is not None:
            payload["cfg_scale"] = float(cfg_scale)
        if batch_size is not None:
            payload["batch_size"] = int(batch_size)
        if scheduler is not None:
            payload["scheduler"] = scheduler                   # separate from sampler_name
        if n_iter is not None:
            payload["n_iter"] = int(n_iter)
        if negative:
            payload["negative_prompt"] = negative
        if seed is not None:
            payload["seed"] = int(seed)
        # `extra`: sdapi fields this method has no argument for (subseed, enable_hr,
        # override_settings, ...), sent under the caller's names with the caller's
        # values. An argument above wins over the same key in `extra`; None is left out.
        for k, v in (extra or {}).items():
            if v is not None and k not in payload:
                payload[k] = v
        # a caller may send sdapi's own init_images instead of reference_b64
        endpoint = "/sdapi/v1/img2img" if payload.get("init_images") else "/sdapi/v1/txt2img"
        if reference_b64:
            payload["init_images"] = [reference_b64]
            if reference_strength is not None:            # unset → forge's own denoise default
                payload["denoising_strength"] = float(reference_strength)
            endpoint = "/sdapi/v1/img2img"
            # img2img renders at the SOURCE image's own size. If the requested size
            # differs, the render server must resize and re-encode the latent on top
            # of the denoise, a much heavier path that can time out. Measuring the
            # bytes already in hand removes the resize. Falls back to the requested
            # size if the source cannot be read.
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

        # Render: POST and wait for the image. sdapi is synchronous: the POST waits in
        # the render server's own queue with its other callers, then returns the
        # image. No progress poll; the wait is bounded by render.read_timeout_secs.
        # An unreachable or 5xx backend → RenderUnavailableError; a 4xx → RuntimeError.
        from . import neoforge_proxy
        # The outbound log line: settings, never the prompt. Paired with the OK/FAIL
        # line below, so a render reads as a span (sent → outcome): a sent line with
        # no outcome line is a render still in flight.
        _t0 = _time.monotonic()
        _sent = neoforge_proxy.loggable(payload)
        print(f"  iris.render: → {endpoint} {_sent} "
              f"loras={len(norm)} backend={neoforge_proxy.active_url()}",
              file=sys.stderr)
        try:
            body = neoforge_proxy.submit_render(endpoint, payload, what="render")
        except Exception as _ex:
            # Never discard an upstream error: log the failure with the outbound
            # settings when it happens. Raising it to the caller is not logging; the
            # caller may swallow it. The exception text carries the upstream's own
            # body, this line carries what was sent.
            print(f"  iris.render: FAIL after {_time.monotonic() - _t0:.1f}s "
                  f"{type(_ex).__name__}: {_ex} "
                  f"| sent {_sent} endpoint={endpoint} "
                  f"backend={neoforge_proxy.active_url()}", file=sys.stderr)
            raise

        images = body.get("images") or []
        if not images:
            raise RuntimeError(f"forge returned no images (keys={list(body.keys())})")
        # Every image the render server produced is returned, in its order. A batch
        # request (batch_size / n_iter) yields more than one; a caller that wants one
        # takes [0]. The two knobs differ in cost: batch_size renders simultaneously
        # (it multiplies VRAM), n_iter renders one after another (it costs time only).
        # Both pass through as sent.
        pngs = []
        for i, b64 in enumerate(images):
            raw = base64.b64decode(b64)
            if raw[:8] != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"forge image[{i}] not a PNG ({len(raw)} bytes)")
            pngs.append(raw)

        # ── the receipt: the render server's own `info` JSON ──
        # It returns info as a JSON-encoded STRING. The seed it rolled (when none was
        # sent) and the model it had loaded are in there.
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
            "seed": info.get("seed"),
            # what the render server reports it used, never a value made up here;
            # the caller's request is the fallback only where noted, else None
            "genSteps": info.get("steps"),
            "genGuidance": info.get("distilled_cfg_scale",
                                    float(guidance) if guidance is not None else None),
            "genSampler": info.get("sampler_name"),
            "genLoras": ["%s:%s" % (l["name"], l["strength"]) for l in norm],
            # the size it reports (its own default included, when none was sent)
            "width": info.get("width", int(width) if width is not None else None),
            "height": info.get("height", int(height) if height is not None else None),
            # renderPrompt: the full prompt string actually sent (the prompt plus the
            # inline lora tags).
            "renderPrompt": payload["prompt"],
            # renderRequest: the full sdapi request, verbatim, so a render can be
            # made again from its own receipt.
            "renderRequest": _json.dumps(payload),
            # renderTimestamp: when this render came back.
            "renderTimestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        # drop None so a sparse answer leaves no blank receipt fields
        provenance = {k: v for k, v in provenance.items() if v is not None}

        # The render server's own info blob, unchanged: not split, not reordered,
        # nothing derived from it. A batch reports one seed per image in it
        # (all_seeds); reading that is the caller's job. The leading underscore marks
        # it as not one of the receipt's own fields.
        provenance["_forge_info"] = info

        # ── the render log line: settings and timings, never contents ──
        # Every render leaves through here, so this line is the performance record.
        # No prompt text: the caller has the prompt and the render server writes it
        # into the PNG's own `parameters` chunk; `renderPrompt` and `renderRequest`
        # are returned to the caller, which is a different thing from a log.
        #
        # Elapsed, steps, size and batch are the throughput numbers (seconds per
        # image says whether a config change helped); backend says which server
        # answered; bytes catches a truncated image.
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

    # ── UPSCALE: a learned upscale on the render server, no diffusion ───────────
    #
    # The render server's Extras pass (extra-single-image) feeds the PNG through a
    # learned upscaler such as ESRGAN: seconds, not a re-render.
    def upscale(self, png_bytes: bytes, *,
                scale: float = 2.0, upscaler: str = "ESRGAN") -> bytes:
        """PNG bytes → upscaled PNG bytes via sdapi extra-single-image. Raises on
        failure.

        Goes through neoforge_proxy.submit_gpu_job, so it takes an admission slot
        like a render: one that arrives with every slot claimed is refused with a 503.
        Waits at most render.upscale_timeout_secs."""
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
            timeout=_upscale_timeout_secs())

        img = body.get("image")
        if not img:
            raise RuntimeError(f"forge upscale returned no image (keys={list(body.keys())})")
        out = base64.b64decode(img)
        if out[:8] != b"\x89PNG\r\n\x1a\n":
            raise RuntimeError(f"forge upscale result not a PNG ({len(out)} bytes)")
        return out

    # ── COMPOSE: brief → render request ────────────────────────────────────────
    #
    # Takes a structured brief and returns the render request {prompt, loras, dims}.
    # Text in, text out, through the text model or the local model server.
    #
    # The composer instruction below: the model's whole job is to take the cast, the
    # place, the things, what MUST be in the shot and the conversation, and write ONE
    # image prompt. The fifteen elements are a COMPLETENESS CHECKLIST (what stops a
    # flat picture), not a tag output: the model emits only the prompt. It reads right
    # with almost every block empty (a bare line → a full scene).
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
        """brief → {prompt, loras, dims, compose_model}.

        brief:
            must_have   : list[str] | str   binding; what WILL be in the image
            descriptions: str               appearance reference (how things look)
            conversation: str               the current moment
            chevron     : str | None        the author's stated intent, if any
            graph_other, prev_seen, soft_priors : str   lower-priority context
            loras       : list[str]         passed through to the result
            dims        : [w, h]            passed through; defaults to portrait

        Who writes the scene, in this order: `compose_model`, when it names a model
        other than the resident text model (loaded with mlx_lm for this call); else the
        local model server when vlm.local.enabled; else the resident text model. The
        returned `compose_model` names the one that actually wrote the prompt. Returns
        the render request; loras/dims pass through."""
        compose_prompt = self._build_compose_prompt(brief)

        # A caller-named model: load it and generate with it. The chat template
        # (system+user) applies here too, so the model gets the instruction as its
        # system role and not as a blob it would echo back.
        if compose_model and compose_model != self.text_model:
            if _models_off():
                # /compose2 is the route that loads a named model on demand
                _refuse("compose with a compose_model override", "text")
            from mlx_lm import generate as _lm_generate
            from mlx_lm.sample_utils import make_sampler, make_logits_processors
            print(f"  iris.compose: experimental model {compose_model}",
                  file=sys.stderr)
            model_used = compose_model
            (model, tok), _ = self._load_compose_model(compose_model)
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
        # `dims` in the answer is always a [w, h] pair: the composer picks the canvas
        # when the brief is silent. That differs on purpose from the render
        # parameters, which are omitted when unset so the render server decides.
        dims = brief.get("dims") or [1024, 1536]   # portrait, 2:3
        loras = brief.get("loras") or []          # passed through
        return {"prompt": prompt, "loras": loras, "dims": list(dims),
                "compose_model": model_used}

    # ── compose2: the experiment bench ────────────────────────────────────────
    #
    # A separate compose path for comparing which LLM writes the best scene prompt,
    # kept off compose() so that path is never at risk. Same brief assembly (the only
    # variable is the model), always loaded with mlx_lm, and it returns the metrics a
    # comparison table wants.
    #
    # The model a caller names is kept loaded so a run over many briefs loads it once.
    # ONE is kept: naming another drops the first before the new one loads, so the
    # memory held here is one model, however many ids callers try.
    _compose_model: tuple | None = None       # (model id, (model, tokenizer))

    def _load_compose_model(self, model_id: str):
        """((model, tokenizer), load_seconds) for a caller-named mlx_lm model, shared
        by compose(compose_model=...) and compose2(). load_seconds is 0.0 when it was
        already the one loaded."""
        import gc
        import time
        held = self._compose_model
        if held is not None and held[0] == model_id:
            return held[1], 0.0
        from mlx_lm import load as _lm_load
        if held is not None:
            print(f"  iris.compose: dropping {held[0]} for {model_id}", file=sys.stderr)
            self._compose_model = held = None
            gc.collect()
        print(f"  iris.compose: loading {model_id} ...", file=sys.stderr)
        t0 = time.perf_counter()
        loaded = _lm_load(model_id)
        load_s = time.perf_counter() - t0
        self._compose_model = (model_id, loaded)
        return loaded, load_s

    def _build_compose_prompt(self, brief: dict) -> str:
        """The brief → user-turn text, shared so compose() and compose2() build the
        IDENTICAL composer prompt (only the model varies).

        Blocks in precedence order, each OMITTED when empty (so a bare must_have
        line with everything else empty reads right). DESCRIPTIONS is framed as
        looks only, so it never fights MUST-HAVE over pose or framing."""
        mh = brief.get("must_have")
        if isinstance(mh, (list, tuple)):
            mh = "\n".join(str(x) for x in mh if str(x).strip())
        # The blocks ONLY (user content). _COMPOSE_SYSTEM is passed as the chat
        # template's SYSTEM role by compose()/compose2(), not concatenated here, or
        # the model echoes the instruction instead of writing the scene.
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
        # No "The image prompt:" trailer: the chat template's add_generation_prompt
        # is the cue. If every block is empty, give the model a minimal nudge rather
        # than send an empty user turn.
        if not parts:
            parts.append("Compose a complete, beautiful scene.")
        return "\n".join(parts)

    def compose2(self, brief: dict, *, compose_model: str,
                 max_tokens: int = 320) -> dict:
        """The bench compose: same brief, a caller-named mlx_lm model, with metrics.
        compose_model is REQUIRED (naming the model is the point). Returns {prompt,
        loras, dims, compose_model, tok_per_s, gen_tokens, load_s, gen_s}.
        The named model stays loaded for the next call; one model at a time."""
        import time
        from mlx_lm import generate as _lm_generate

        compose_prompt = self._build_compose_prompt(brief)
        (model, tok), load_s = self._load_compose_model(compose_model)

        # chat template (system+user) so the model gets the instruction as its
        # system role, as in compose()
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

        # always a [w, h] pair; see the note in compose() above
        dims = brief.get("dims") or [1024, 1536]
        loras = brief.get("loras") or []
        return {"prompt": prompt, "loras": loras, "dims": list(dims),
                "compose_model": compose_model,
                "tok_per_s": tok_per_s, "gen_tokens": gen_tokens,
                "load_s": round(load_s, 2), "gen_s": round(gen_s, 2)}

    # ── gaze: SEE_POSE (image → skeleton PNG + COCO-WholeBody-133 keypoints) ────
    #
    # In-process RTMW (rtmlib + onnxruntime), so pose needs no other machine.
    # RTMW-x-l is whole-body: 133 keypoints including hands, face and feet, about
    # 0.3 s per image on an Apple Silicon CPU. It is the one ONNX model here (there is
    # no MLX whole-body pose model); onnxruntime on CPU is the runtime, config
    # pose.device. Weights download to ~/.cache/rtmlib on first use.
    def see_pose(self, image_path: "Path | str", *,
                 with_keypoints: bool = True) -> dict:
        """image → {skeleton_png_b64, keypoints?}. RTMW whole-body (133 keypoints).
        An image with nobody in it is a result: `keypoints` is an empty list. Raises
        UnseeableError when the image cannot be read and PoseFailedError when the
        model fails, so neither can be taken for "no people"."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"iris.see_pose: no such image {image_path}", file=sys.stderr)
            raise UnseeableError(f"no such image: {image_path.name}")
        return self._see_pose_rtmw(image_path, with_keypoints=with_keypoints)

    def _load_pose_rtmw(self):
        """Lazy-load the RTMW whole-body model (rtmlib + onnxruntime), once. It loads
        on first use whatever local_models_load_at_boot says: it is small and runs on the
        CPU. mode='performance' selects RTMW-x-l; the device is config pose.device
        (default cpu)."""
        if self._pose_rtmw is None:
            from rtmlib import Wholebody          # lazy: heavy import, onnxruntime
            device = str(config.get("pose", "device") or "cpu")
            print(f"  iris: loading RTMW whole-body pose (rtmlib/onnxruntime, "
                  f"device={device}) ...", file=sys.stderr)
            self._pose_rtmw = Wholebody(mode="performance", to_openpose=False,
                                        backend="onnxruntime", device=device)
        return self._pose_rtmw

    def _see_pose_rtmw(self, image_path: Path, *, with_keypoints: bool = True) -> dict:
        """Run RTMW in-process. keypoints = one [[x,y,c],…] list per detected person
        (133 COCO-WholeBody joints)."""
        import base64
        try:
            import cv2
            import numpy as np
            from rtmlib import draw_skeleton
            model = self._load_pose_rtmw()
            img = cv2.imread(str(image_path))       # BGR ndarray (rtmlib's input format)
            if img is None:
                print(f"iris.see_pose: cv2 could not read {image_path}", file=sys.stderr)
                raise UnseeableError("the file does not decode as an image")
            # The detector runs here, not inside the library's own call: with no person
            # found, that call estimates a pose over the whole frame and returns one
            # made-up skeleton. No box means nobody, and nobody is an empty result.
            boxes = model.det_model(img)
            if len(boxes):
                keypoints, scores = model.pose_model(img, bboxes=boxes)   # (N,133,2), (N,133)
            else:
                keypoints, scores = np.zeros((0, 133, 2)), np.zeros((0, 133))
        except UnseeableError:
            raise
        except Exception as e:
            print(f"iris.see_pose: rtmw pose failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            raise PoseFailedError(f"the pose model failed: {type(e).__name__}: "
                                  f"{str(e)[:160]}") from e
        result = {}
        # skeleton PNG on a black canvas, the size of the input
        try:
            canvas = np.zeros_like(img)
            canvas = draw_skeleton(canvas, keypoints, scores, kpt_thr=0.3)
            ok, buf = cv2.imencode(".png", canvas)
            if ok:
                result["skeleton_png_b64"] = base64.b64encode(buf.tobytes()).decode("ascii")
        except Exception as e:                      # skeleton draw is best-effort; keypoints matter more
            print(f"iris.see_pose: skeleton draw failed ({type(e).__name__})", file=sys.stderr)
        if with_keypoints:
            # one [x,y,c] list per joint, per person
            poses = []
            for person_kpts, person_scores in zip(keypoints, scores):
                poses.append([[float(x), float(y), float(c)]
                              for (x, y), c in zip(person_kpts, person_scores)])
            result["keypoints"] = poses           # [] when nobody was found
        return result

