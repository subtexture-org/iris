"""vlm_local — the Mac's own caption server: llama.cpp's llama-server on Metal with the
SAME weights, window and sampling defaults as the Salad caption nodes
(deploy/salad-vlm-llama), answering to the model name every backend of /percept/vlm
advertises (`qwen/qwen3.8-27b`) whatever file it is served from.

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
"""
from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

from . import config

DEFAULT_URL = "http://127.0.0.1:1219"
DEFAULT_BIN = "/opt/homebrew/bin/llama-server"
DEFAULT_MODEL_DIR = "~/models/qwen3.8-27b-gguf"
DEFAULT_MODEL_FILE = "Qwen3.8-27B-UD-Q6_K.gguf"
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"
ALIAS = "qwen/qwen3.8-27b"


def settings() -> dict:
    s = dict(config.get("vlm", "local", default=None) or {})
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    d = os.path.expanduser(str(s.get("model_dir") or DEFAULT_MODEL_DIR))
    return {
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or 1219),
        "bin": os.path.expanduser(str(s.get("bin") or DEFAULT_BIN)),
        "model": os.path.join(d, str(s.get("model_file") or DEFAULT_MODEL_FILE)),
        "mmproj": os.path.join(d, str(s.get("mmproj_file") or DEFAULT_MMPROJ_FILE)),
        "ctx_size": int(s.get("ctx_size") or 32768),
        "parallel": int(s.get("parallel") or 2),
        "kv_type": str(s.get("kv_type") or "q8_0"),
        "image_max_tokens": int(s.get("image_max_tokens") or 1024),
        "temp": float(s.get("temp", 0.6)),
        "min_p": float(s.get("min_p", 0.05)),
        "repeat_penalty": float(s.get("repeat_penalty", 1.05)),
    }


def argv(s: dict) -> list[str]:
    """The llama-server command line: identical in shape to the Salad entrypoint."""
    return [
        s["bin"],
        "-m", s["model"], "--mmproj", s["mmproj"],
        "--alias", ALIAS,
        "--host", s["host"], "--port", str(s["port"]),
        "-ngl", "99", "-fa", "on",
        "-c", str(s["ctx_size"]), "-np", str(s["parallel"]),
        "-ctk", s["kv_type"], "-ctv", s["kv_type"],
        "--image-max-tokens", str(s["image_max_tokens"]),
        "--jinja",
        "--temp", f'{s["temp"]:g}', "--min-p", f'{s["min_p"]:g}', "--repeat-penalty", f'{s["repeat_penalty"]:g}',
        "--metrics",
    ]


def main() -> None:
    s = settings()
    for k in ("bin", "model", "mmproj"):
        if not os.path.exists(s[k]):
            print(f"iris.vlm_local: FATAL: {k} not found at {s[k]}", file=sys.stderr)
            raise SystemExit(1)
    cmd = argv(s)
    print(f"iris.vlm_local: llama-server {os.path.basename(s['model'])} as {ALIAS} on "
          f"http://{s['host']}:{s['port']} (ctx {s['ctx_size']} over {s['parallel']} slots, KV {s['kv_type']})",
          file=sys.stderr)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
