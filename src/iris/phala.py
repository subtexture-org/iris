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


def _data_url(image: bytes, filename: str, s: dict | None = None) -> str:
    """The caller's bytes, untouched. PASSTHROUGH MEANS PASSTHROUGH (Rob, 2026-09-05):
    no re-encoding, no resizing — the mime type is read from the bytes, nothing else
    is inferred or changed. If Phala refuses a payload, the caller sees Phala's error."""
    head = image[:12]
    if head.startswith(b"\x89PNG"):
        mime = "image/png"
    elif head.startswith(b"\xff\xd8"):
        mime = "image/jpeg"
    elif head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        mime = "image/webp"
    elif head.startswith(b"GIF8"):
        mime = "image/gif"
    else:
        ext = (filename.rsplit(".", 1)[-1] if "." in filename else "png").lower()
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "gif": "image/gif"}.get(ext, "image/png")
    return f"data:{mime};base64," + base64.b64encode(image).decode("ascii")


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
    if temperature is not None:                            # only what the caller passed
        body["temperature"] = float(temperature)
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
