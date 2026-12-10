"""phala — a straight forward to Phala's chat-completions API, for callers that must
not touch the Mac's models.

One route on the door, /percept/vlm, next to the Salad gazes under the same prefix;
never a fallback to irisd, never used by the local routes. The caller sends the exact
OpenAI-style chat-completions body Phala should see — model, messages (image as a
data: URL), provider.aci_verified, sampling, chat_template_kwargs, anything — and the
door forwards those bytes with the API key added, then returns Phala's answer with
Phala's status. Nothing is parsed, defaulted, reshaped or filtered in between.

Config (iris.yml):
    phala:
      enabled: true
      base_url: https://inference.phala.com/v1
      api_key_file: phala-api-key    # a name inside <config>/secrets/, or a full path
      model: qwen/qwen3.8-27b        # advertised in /percept/health only; the body names the model
      aci_verified: true             # advertised in /percept/health only
      timeout_s: 180
"""
from __future__ import annotations

import sys

import httpx

from . import config, secrets


def spec() -> dict | None:
    s = config.get("phala", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return None
    return s


_KEY_NAME = "phala-api-key"
_KEY_ENV = "PHALA_API_KEY"
# Where the key lived before the stack had one secrets directory.
_KEY_LEGACY = ("~/.config/arke/phala-api-key", "~/.config/iris/phala-api-key")


def _api_key(s: dict) -> str | None:
    """The Phala key: the file phala.api_key_file (default <config>/secrets/phala-api-key),
    then $PHALA_API_KEY, then the older locations with a one-line notice."""
    return secrets.read(s.get("api_key_file"), default_name=_KEY_NAME, env=_KEY_ENV,
                        legacy=_KEY_LEGACY, what="the Phala API key")


class PhalaError(RuntimeError):
    """Phala could not be reached at all (transport failure). Anything Phala itself
    answered — any status — is forwarded to the caller as-is, never raised."""


def forward(body: bytes) -> tuple[int, bytes, str]:
    """POST the caller's bytes to Phala's /chat/completions and return
    (status, response bytes, content-type) exactly as Phala answered. The door adds
    the Authorization header and nothing else: the body is not parsed, defaulted,
    reshaped or filtered here. Raises PhalaError only when Phala cannot be reached."""
    s = spec()
    if s is None:
        raise PhalaError("phala is disabled in iris.yml (phala.enabled)")
    key = _api_key(s)
    if not key:
        raise PhalaError("no Phala API key at "
                         + secrets.where(s.get("api_key_file"), default_name=_KEY_NAME, env=_KEY_ENV))
    url = str(s.get("base_url") or "https://inference.phala.com/v1").rstrip("/") + "/chat/completions"
    timeout = float(s.get("timeout_s", 180) or 180)
    try:
        r = httpx.post(url, content=body,
                       headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                       timeout=httpx.Timeout(connect=10.0, read=timeout, write=60.0, pool=10.0))
    except httpx.HTTPError as e:
        raise PhalaError(f"phala unreachable: {type(e).__name__}: {e}") from e
    return r.status_code, r.content, r.headers.get("content-type", "application/json")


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
