"""Iris config.

The packaged default (iris.default.yml next to this file) is always the base layer.
The FIRST of these that exists is deep-merged on top of it:
  1. $IRIS_CONFIG (an explicit path, .toml or .yml)
  2. ./iris.yml in the cwd
  3. $SUBTEXTURE_CONFIG_DIR/iris/config.toml
  4. ~/.config/subtexture/iris/config.toml   (the Subtexture install)
  5. ~/.config/iris/config.toml              (a standalone install)
  6. ~/.config/iris/iris.yml                 (the older YAML form, still read)
TOML and YAML carry the same keys in the same shape; a .toml file is read with
tomllib, anything else as YAML.

Access is `config.get(section, key)` → value | None, and `config.section(name)` →
dict. Missing file / missing key returns None (callers default sensibly) — EXCEPT
that the engine raises loudly when a REQUIRED path (e.g. the HY-Motion spike) is
both unconfigured AND not at its default location. That's the engine's call, not
config's: config stays a quiet reader; the gaze decides what's fatal.

Shape (iris.yml):
    model:   "mlx-community/Qwen3.5-9B-MLX-8bit"          # the see/caption VL
    embed_model: "mlx-community/Qwen3-VL-Embedding-2B-8bit"
    text_model:  "mlx-community/Qwen3.5-9B-MLX-8bit"      # compose/generate_text (centralized rig)
    dummy_image: "~/.config/iris/dummy.png"           # 1x1 for text-continuation
    reload_every: 40
    timeout: 180
    paths:
      hy_motion_spike: "~/models/HY-Motion-1.0"
    render:
      url: "http://127.0.0.1:7860"                         # forge, for see_pose
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_DEFAULT_NAME = "iris.default.yml"


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursively layer `over` onto `base` (base is the packaged default; over is the
    user's file). Nested dicts merge key-by-key; scalars/lists in `over` replace base.
    So a partial override only changes the keys it NAMES — it can never silently drop a
    key it didn't repeat (the footgun that pointed the eye at 127.0.0.1 when a `tier:`-only
    override shadowed the default's render.url, 2026-07-06)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


@lru_cache(maxsize=1)
def _load() -> dict:
    """The packaged default is ALWAYS the base layer; the FIRST user override found is
    deep-merged ON TOP. One clear path: default provides every key, an override only
    states what it changes. (Was: first-file-wins WHOLE — an override REPLACED the
    default, silently losing every unrepeated key. That footgun is gone.)"""
    import yaml

    def read(p: Path) -> dict:
        if p.suffix == ".toml":
            import tomllib
            return tomllib.loads(p.read_text())
        return yaml.safe_load(p.read_text()) or {}

    # base layer: the packaged default (guaranteed to carry every key the eye needs).
    default_path = Path(__file__).resolve().parent / _DEFAULT_NAME
    base: dict = {}
    if default_path.is_file():
        base = yaml.safe_load(default_path.read_text()) or {}

    # override layer: the FIRST of these that exists, deep-merged onto the default.
    overrides = []
    env = os.environ.get("IRIS_CONFIG")
    if env:
        overrides.append(Path(env).expanduser())
    overrides.append(Path.cwd() / "iris.yml")
    sub = os.environ.get("SUBTEXTURE_CONFIG_DIR")
    if sub:
        overrides.append(Path(sub).expanduser() / "iris" / "config.toml")
    overrides.append(Path("~/.config/subtexture/iris/config.toml").expanduser())
    overrides.append(Path("~/.config/iris/config.toml").expanduser())
    overrides.append(Path("~/.config/iris/iris.yml").expanduser())

    for p in overrides:
        if p.is_file() and p.resolve() != default_path.resolve():
            over = read(p)
            merged = _deep_merge(base, over)
            # __source__ names BOTH layers so diagnostics show the override + the base.
            merged["__source__"] = f"{p} (over {default_path.name})"
            return _fill_paths(merged)

    base["__source__"] = str(default_path)
    return _fill_paths(base)


def _fill_paths(cfg: dict) -> dict:
    """Give the three state-file keys their default when they are empty: logs under
    <state>/logs and the memory CSV under <state>/iris (see paths.py). They are filled
    in here, not written in the default file, because the state directory depends on
    the environment. A value set in a config file is used as written."""
    from . import paths
    for section, key, value in (("server", "log_file", paths.log_file("iris")),
                                ("mlx", "log_file", paths.log_file("irisd")),
                                ("memlog", "path", paths.app_state_dir("iris") / "memlog.csv")):
        s = cfg.get(section)
        if not isinstance(s, dict):
            s = cfg[section] = {}
        if not s.get(key):
            s[key] = str(value)
    return cfg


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


# ── capacity tiers (Mac-focused, manual switch) ─────────────────────────────────
# A named roster you flip with `tier: max|medium` in iris.yml, then bounce. NOT
# an adaptive auto-detect (deliberate — measure-first: try one alternate roster + feel
# what a smaller rig costs before engineering machine-size detection we can't test).
#
# max     = the current production rig, MEASURED at 24.3GB resident (memlog /meminfo,
#           2026-07-05): Qwen3.5-9B does see+text (one model), 2B embed, full SAM3.
# medium  = swap the two BIG pieces down — 9B→4B (see+text) + full SAM3→8bit — to roughly
#           HALVE the footprint (~11GB est.) so it fits a 32GB Mac + is workable on 16GB.
#           The 2B embed stays (already tiny). PROVISIONAL quality: the 4B see-model's
#           caption/compose honesty is the thing to A/B (tag a memlog row: note=medium-4b).
# An explicit `model:`/`embed_model:`/`text_model:` in iris.yml OVERRIDES the tier
# roster field-by-field (so you can pin one model without leaving the tier).
_TIERS = {
    "max": {
        "model":       "mlx-community/Qwen3.5-9B-MLX-8bit",
        "text_model":  "mlx-community/Qwen3.5-9B-MLX-8bit",
        "embed_model": "mlx-community/Qwen3-VL-Embedding-2B-8bit",
        "sam3_checkpoint": None,                       # hub-default full-precision sam3-image
        "_note": "current rig, ~24.3GB measured",
    },
    "medium": {
        "model":       "mlx-community/Qwen3.5-4B-MLX-8bit",
        "text_model":  "mlx-community/Qwen3.5-4B-MLX-8bit",
        "embed_model": "mlx-community/Qwen3-VL-Embedding-2B-8bit",
        # SAM3 stays FULL: mlx-community/sam3-8bit loads but its quantized conv weights
        # don't wire into the MLX builder — every segment prompt errors "(0,256,7,7)"
        # conv shape-mismatch (empty weight), silently → 0 regions (smoke test 2026-07-05).
        # So the segment win from 8bit is deferred until a working quant/builder fix; the
        # 4B see+text swap alone still takes medium to ~18GB (from 24.3). See task #29.
        "sam3_checkpoint": None,                        # full sam3-image (8bit is broken)
        "_note": "~18GB measured, PROVISIONAL — A/B the 4B caption/compose (SAM3 full; 8bit broken)",
    },
}

_DEFAULT_TIER = "max"


def resolve_tier() -> dict:
    """Resolve the active model roster: the `tier:` roster, with any explicit
    model/embed_model/text_model/sam3_checkpoint keys in iris.yml overriding it
    field-by-field. Returns {tier, model, text_model, embed_model, sam3_checkpoint}.
    Unknown tier → falls back to max + a loud note (never a silent wrong roster)."""
    name = str(get("tier") or _DEFAULT_TIER)
    roster = dict(_TIERS.get(name) or {})
    if not roster:
        roster = dict(_TIERS[_DEFAULT_TIER])
        roster["_unknown_tier"] = name        # surfaced by the boot log
        name = _DEFAULT_TIER
    out = {"tier": name}
    for key in ("model", "text_model", "embed_model", "sam3_checkpoint"):
        # explicit top-level config key wins over the tier roster (pin-one-model)
        out[key] = get(key) if get(key) is not None else roster.get(key)
    out["_note"] = roster.get("_note", "")
    out["_unknown_tier"] = roster.get("_unknown_tier")
    return out
