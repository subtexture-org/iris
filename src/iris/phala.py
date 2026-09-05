"""phala — Iris's caption and VL gazes on Phala's confidential inference, for callers
that must not touch the Mac's models.

Rob, 2026-09-05: "make a passthrough for this … for the captioning on Pan, same
router setup." One route on the door, /percept/ask — Pan brings its own prompt —
next to the Salad gazes under the same prefix; never a fallback to irisd, never
used by the local routes. Phala speaks the OpenAI chat-completions API; the model is Qwen 3.8 27B
running in an attested enclave, asked for with `provider: {"aci_verified": true}`
in the body (their extra_body) so an unverified host is refused, not silently used.

Config (iris.yml):
    phala:
      enabled: true
      base_url: https://inference.phala.com/v1
      api_key_file: ~/.config/arke/phala-api-key
      model: qwen/qwen3.8-27b
      aci_verified: true
      thinking: false       # Qwen 3.8 reasons for minutes unless told not to
      max_side: 0           # images go as JPEG at their own size; a cap only if someone asks
      jpeg_quality: 90
      timeout_s: 180
"""
from __future__ import annotations

import base64
import os
import sys

import httpx

from . import config


def spec() -> dict | None:
    s = config.get("phala", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


def _api_key(s: dict) -> str | None:
    path = s.get("api_key_file") or "~/.config/arke/phala-api-key"
    try:
        return open(os.path.expanduser(str(path))).read().strip() or None
    except OSError:
        return None


class PhalaError(RuntimeError):
    """Phala did not answer with a completion. `status` is the upstream HTTP status
    when there was one (0 for a transport failure); the route maps it to a 503."""

    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


def _prepare_image(image: bytes, s: dict) -> tuple[bytes, str]:
    """Re-encode for the wire as an RGB JPEG at the image's OWN size. A 1.8 MB PNG
    (2.4 MB as base64) timed out at Phala after 200 s; the same picture as a 300 KB
    JPEG came back in 37 s (2026-09-05). Nothing is resized: Rob, same day, "I didn't
    ask you to resize the image" — `max_side` exists only for the day someone asks,
    and is off (0) by default."""
    import io
    from PIL import Image
    max_side = int(s.get("max_side", 0) or 0)
    quality = int(s.get("jpeg_quality", 90) or 90)
    try:
        im = Image.open(io.BytesIO(image)).convert("RGB")
    except Exception as e:                                  # noqa: BLE001
        raise PhalaError(f"unreadable image: {type(e).__name__}") from e
    if max_side and max(im.size) > max_side:
        im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue(), "image/jpeg"


def _data_url(image: bytes, filename: str, s: dict | None = None) -> str:
    data, mime = _prepare_image(image, s or {})
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def complete(prompt: str, *, image: bytes | None = None, filename: str = "image.png",
             max_tokens: int = 460, temperature: float | None = None,
             thinking: bool | None = None) -> dict:
    """One chat completion. Returns {"text": <assistant text>, "model": <model>,
    "id": <phala completion id>}. Raises PhalaError on anything but a 200 with a
    choice in it."""
    s = spec()
    if s is None:
        raise PhalaError("phala is disabled in iris.yml (phala.enabled)")
    key = _api_key(s)
    if not key:
        raise PhalaError(f"no Phala API key at {s.get('api_key_file') or '~/.config/arke/phala-api-key'}")
    content: list[dict] = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": _data_url(image, filename, s)}})
    content.append({"type": "text", "text": prompt})
    body: dict = {
        "model": str(s.get("model") or "qwen/qwen3.8-27b"),
        "messages": [{"role": "user", "content": content}],
        "max_tokens": int(max_tokens),
    }
    think = bool(s.get("thinking", False)) if thinking is None else bool(thinking)
    # Qwen3.8's card: thinking → temperature 1.0 / top_p 0.95; non-thinking → 0.7 / 0.80.
    body["temperature"] = float(temperature) if temperature is not None else (1.0 if think else 0.7)
    body["top_p"] = 0.95 if think else 0.8
    if s.get("aci_verified", True):
        body["provider"] = {"aci_verified": True}          # the snippet's extra_body, inline
    if not think:
        # Qwen 3.8 thinks by default and Phala's template ignores a /no_think line in the
        # prompt: 160 s for one caption, most of it reasoning tokens (2026-09-05). The
        # template kwarg turns it off: ~35 s, 0 reasoning tokens.
        body["chat_template_kwargs"] = {"enable_thinking": False}
    url = str(s.get("base_url") or "https://inference.phala.com/v1").rstrip("/") + "/chat/completions"
    timeout = float(s.get("timeout_s", 180) or 180)
    try:
        r = httpx.post(url, json=body, headers={"Authorization": f"Bearer {key}"},
                       timeout=httpx.Timeout(connect=10.0, read=timeout, write=60.0, pool=10.0))
    except httpx.HTTPError as e:
        raise PhalaError(f"phala unreachable: {type(e).__name__}: {e}") from e
    if r.status_code != 200:
        raise PhalaError(f"phala HTTP {r.status_code}: {r.text[:300]}", status=r.status_code)
    try:
        doc = r.json()
        text = doc["choices"][0]["message"]["content"] or ""
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise PhalaError(f"phala answered without a completion: {r.text[:300]}") from e
    return {"text": text, "model": str(doc.get("model") or body["model"]), "id": doc.get("id")}


def vl(image: bytes, prompt: str, filename: str = "image.png", *, max_tokens: int = 320,
       temperature: float | None = None, thinking: bool | None = None) -> dict:
    """Image + the caller's prompt → {"text", "model", "provider"}. No parsing; the caller
    owns the prompt. `thinking` per request overrides the config default."""
    from .eye import _strip_think
    out = complete(prompt, image=image, filename=filename, max_tokens=max_tokens,
                   temperature=temperature, thinking=thinking)
    return {"text": _strip_think(out["text"]).strip(), "model": out["model"], "provider": "phala"}


def health() -> dict:
    """Config present, key present, and (one GET /models) whether Phala answers."""
    s = spec()
    if s is None:
        return {"enabled": False}
    key = _api_key(s)
    out = {"enabled": True, "model": s.get("model"), "base_url": s.get("base_url"),
           "key_present": bool(key), "aci_verified": bool(s.get("aci_verified", True))}
    if key:
        try:
            r = httpx.get(str(s.get("base_url")).rstrip("/") + "/models",
                          headers={"Authorization": f"Bearer {key}"}, timeout=10.0)
            out["reachable"] = r.status_code == 200
            if r.status_code == 200:
                ids = [m.get("id") for m in (r.json().get("data") or [])]
                out["model_listed"] = s.get("model") in ids
        except httpx.HTTPError as e:
            out["reachable"] = False
            out["error"] = f"{type(e).__name__}"
            print(f"  iris.phala: /models probe failed ({type(e).__name__})", file=sys.stderr)
    return out
