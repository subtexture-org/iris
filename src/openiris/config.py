"""OpenIris config — its OWN, never copia.config.json.

No env vars (the house style): a single YAML file, looked up in order:
  1. $OPENIRIS_CONFIG (an explicit path, if set)
  2. ./openiris.yml in the cwd
  3. ~/.config/openiris/openiris.yml
  4. the packaged default (openiris.default.yml next to this file)

Access is `config.get(section, key)` → value | None, and `config.section(name)` →
dict. Missing file / missing key returns None (callers default sensibly) — EXCEPT
that the engine raises loudly when a REQUIRED path (e.g. the HY-Motion spike) is
both unconfigured AND not at its default location. That's the engine's call, not
config's: config stays a quiet reader; the gaze decides what's fatal.

Shape (openiris.yml):
    model:   "mlx-community/Qwen3.5-9B-MLX-8bit"          # the see/caption VL
    embed_model: "mlx-community/Qwen3-VL-Embedding-2B-8bit"
    text_model:  "mlx-community/Qwen3.5-9B-MLX-8bit"      # compose/generate_text (centralized rig)
    dummy_image: "~/.config/openiris/dummy.png"           # 1x1 for text-continuation
    reload_every: 40
    timeout: 180
    paths:
      hy_motion_spike: "~/repos/repolex-ai/hy-motion-spike/HY-Motion-1.0"
    render:
      url: "http://127.0.0.1:7860"                         # forge, for see_pose
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_DEFAULT_NAME = "openiris.default.yml"


@lru_cache(maxsize=1)
def _load() -> dict:
    import yaml
    candidates = []
    env = os.environ.get("OPENIRIS_CONFIG")
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(Path.cwd() / "openiris.yml")
    candidates.append(Path("~/.config/openiris/openiris.yml").expanduser())
    candidates.append(Path(__file__).resolve().parent / _DEFAULT_NAME)
    for p in candidates:
        if p.is_file():
            data = yaml.safe_load(p.read_text()) or {}
            data["__source__"] = str(p)
            return data
    return {}


def source() -> str | None:
    """Which file the active config came from (for diagnostics)."""
    return _load().get("__source__")


def section(name: str) -> dict:
    v = _load().get(name)
    return v if isinstance(v, dict) else {}


def get(*keys, default=None):
    """Nested get: config.get('paths', 'hy_motion_spike'). Returns `default` (None)
    if any level is missing."""
    node = _load()
    for k in keys:
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def reload() -> None:
    """Drop the cached config (after editing the file in a long-lived process)."""
    _load.cache_clear()
