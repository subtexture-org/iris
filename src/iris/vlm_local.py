"""vlm_local — the Mac's own caption server: mlx-vlm's OpenAI-compatible HTTP server
with ONE fixed model, answering to whatever model name the caller sends.

    .venv/bin/python -m iris.vlm_local          # foreground; config: vlm.local in iris.yml

Why a launcher and not `python -m mlx_vlm.server`: mlx-vlm loads the model NAMED IN
THE REQUEST, and callers of /percept/vlm name the model the way every backend of that
route advertises it (`qwen/qwen3.8-27b`), not the MLX repo it is served from here. The
relay forwards bytes untouched, so the alias lives on this server's side, the same way
vLLM does it on the Salad nodes (--served-model-name). mlx-vlm resolves its loader by
name on the `mlx_vlm.server` package at call time; this pins that loader to the one
configured model and changes nothing else.

Nothing starts or restarts this process: it is started by hand when the Mac should
caption, and the relay simply finds the port silent when it is not running. It holds
about 28 GB for Qwen3.8-27B-8bit plus vision working memory; the buffer-cache cap is
the same mlx.cache_limit_gb the model server uses.

Known gap: mlx-vlm 0.6.1 reads `enable_thinking` as a top-level request field and
ignores `chat_template_kwargs.enable_thinking` (the vLLM/Phala spelling). Thinking is
off unless the server is started with thinking on, so a caller's "thinking on" is not
honoured here.
"""
from __future__ import annotations

import os
import sys
from urllib.parse import urlparse

from . import config

DEFAULT_URL = "http://127.0.0.1:1219"
DEFAULT_MODEL = "mlx-community/Qwen3.8-27B-8bit"


def settings() -> tuple[str, int, str]:
    s = config.get("vlm", "local", default=None) or {}
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    return u.hostname or "127.0.0.1", int(u.port or 1219), str(s.get("model") or DEFAULT_MODEL)


def pin_model(server_pkg, model: str) -> None:
    """Every model lookup on the mlx-vlm server package resolves to `model`."""
    real = server_pkg.get_cached_model

    def fixed(_requested, *args, **kwargs):
        return real(model, *args, **kwargs)

    server_pkg.get_cached_model = fixed


def main() -> None:
    import uvicorn
    import mlx.core as mx
    import mlx_vlm.server as server_pkg

    host, port, model = settings()
    gb = config.get("mlx", "cache_limit_gb")
    gb = 2.0 if gb is None else float(gb)
    if gb > 0:
        mx.set_cache_limit(int(gb * 1024 ** 3))
    pin_model(server_pkg, model)
    os.environ["MLX_VLM_PRELOAD_MODEL"] = model          # load at startup, not on the first caption
    print(f"iris.vlm_local: {model} on http://{host}:{port} (MLX cache cap {gb:g} GB)", file=sys.stderr)
    uvicorn.run(server_pkg.app, host=host, port=port)


if __name__ == "__main__":
    main()
