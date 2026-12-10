"""vlm_local — the Mac's own caption server: PrismML's llama-server on Metal serving
Bonsai 2 27B, the same model, window and sampling defaults as the Salad caption nodes
(deploy/salad-vlm-bonsai), answering to the same model name
(`prism-ml/ternary-bonsai-2-27b`).

    .venv/bin/python -m iris.vlm_local          # foreground; config: vlm.local in iris.yml

Why llama.cpp and Q6_K here (goodlux, 2026-09-18): one engine and one GGUF on the Mac
and on Salad, so a caption is the same caption wherever it is answered. The 8-bit MLX
copy is retired with this. llama-server takes the alias itself (--alias), honours
`chat_template_kwargs` in the request (--jinja), splits thinking into
reasoning_content, and its 8-bit KV cache costs ~34 KB/token on this model, so a
32k window over a few slots is about 1 GB.

`iris start` raises this process when vlm.local.enabled is true and `iris stop` takes
it down (since 2026-09-22; before that it was hand-started and survived every stop,
holding ~34 GB while the rest of the rig was gone). Nothing restarts it on a crash:
the relay finds the port silent and moves on to the next backend.

Bonsai 2 27B replaces the Q6_K here (goodlux, 2026-10-08: as good or better captions,
much faster on the Mac). It needs PrismML's llama.cpp fork (stock llama.cpp cannot read
its ternary packing), so `bin`, the model files, `alias` and `reasoning_effort` all come
from vlm.local in iris.yml. `reasoning_effort: medium` matters: the Bonsai template
defaults to xhigh and spends a whole answer thinking.
"""
from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

from . import config

DEFAULT_URL = "http://127.0.0.1:1219"
DEFAULT_MODEL_FILE = "Ternary-Bonsai-2-27B-PQ2_0.gguf"      # PrismML's packing for Apple Silicon
DEFAULT_MMPROJ_FILE = "Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf"
ALIAS = "prism-ml/ternary-bonsai-2-27b"


def settings() -> dict:
    s = dict(config.get("vlm", "local", default=None) or {})
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    # bin and model_dir have no default: where a llama-server build and the weights live
    # is different on every machine. Unset stays "", and config_error() names the key.
    b = str(s.get("bin") or "").strip()
    d = str(s.get("model_dir") or "").strip()
    d = os.path.expanduser(d) if d else ""
    return {
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or 1219),
        "bin": os.path.expanduser(b) if b else "",
        "model": os.path.join(d, str(s.get("model_file") or DEFAULT_MODEL_FILE)) if d else "",
        "mmproj": os.path.join(d, str(s.get("mmproj_file") or DEFAULT_MMPROJ_FILE)) if d else "",
        "ctx_size": int(s.get("ctx_size") or 32768),
        "parallel": int(s.get("parallel") or 2),
        "kv_type": str(s.get("kv_type") or "q8_0"),
        "image_max_tokens": int(s.get("image_max_tokens") or 1024),
        "temp": float(s.get("temp", 0.6)),
        "min_p": float(s.get("min_p", 0.05)),
        "repeat_penalty": float(s.get("repeat_penalty", 1.05)),
        "alias": str(s.get("alias") or ALIAS),
        "reasoning_effort": str(s.get("reasoning_effort") or "medium"),
    }


def argv(s: dict) -> list[str]:
    """The llama-server command line: identical in shape to the Salad entrypoint."""
    return [
        s["bin"],
        "-m", s["model"], "--mmproj", s["mmproj"],
        "--alias", s.get("alias") or ALIAS,
        "--host", s["host"], "--port", str(s["port"]),
        "-ngl", "99", "-fa", "on",
        "-c", str(s["ctx_size"]), "-np", str(s["parallel"]),
        "-ctk", s["kv_type"], "-ctv", s["kv_type"],
        "--image-max-tokens", str(s["image_max_tokens"]),
        "--jinja",
        "--temp", f'{s["temp"]:g}', "--min-p", f'{s["min_p"]:g}', "--repeat-penalty", f'{s["repeat_penalty"]:g}',
        "--metrics",
    ] + (["--reasoning-effort", s["reasoning_effort"]] if s.get("reasoning_effort") else [])


def config_error(s: dict | None = None) -> str | None:
    """Why the server cannot start from this config, naming the key to set; None when
    every required key is set. Whether the files exist is checked by main()."""
    s = settings() if s is None else s
    if not s["bin"]:
        return ("vlm.local.bin is not set: point it at a llama-server binary built from the "
                "PrismML llama.cpp fork")
    if not s["model"]:
        return ("vlm.local.model_dir is not set: point it at the folder holding "
                f"{DEFAULT_MODEL_FILE} and {DEFAULT_MMPROJ_FILE}")
    return None


def main() -> None:
    s = settings()
    err = config_error(s)
    if err:
        print(f"iris.vlm_local: FATAL: {err}", file=sys.stderr)
        raise SystemExit(1)
    for k in ("bin", "model", "mmproj"):
        if not os.path.exists(s[k]):
            print(f"iris.vlm_local: FATAL: {k} not found at {s[k]}", file=sys.stderr)
            raise SystemExit(1)
    cmd = argv(s)
    print(f"iris.vlm_local: llama-server {os.path.basename(s['model'])} as {s['alias']} on "
          f"http://{s['host']}:{s['port']} (ctx {s['ctx_size']} over {s['parallel']} slots, KV {s['kv_type']})",
          file=sys.stderr)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
