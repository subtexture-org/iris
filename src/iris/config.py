"""Iris config.

The packaged default (iris.default.yml next to this file) is always the base layer.
The FIRST of these that exists is deep-merged on top of it:
  1. $IRIS_CONFIG (an explicit path, .toml or .yml)
  2. ./iris.yml in the cwd
  3. $SUBTEXTURE_CONFIG_DIR/iris/config.toml
  4. ~/.config/subtexture/iris/config.toml   (the Subtexture install)
  5. ~/.config/iris/config.toml              (a standalone install)
  6. ~/.config/iris/iris.yml                 (the older YAML form, still read)
A value a control set (see CONTROL_KEYS) is layered over all of these.
The door's port and Arke's address also follow `[ports]` in the stack-wide
<config>/config.toml when the override does not set them (see _fill_stack_ports).
TOML and YAML carry the same keys in the same shape; a .toml file is read with
tomllib, anything else as YAML.

Access is `config.get(section, key)` → value | None, and `config.section(name)` →
dict. Missing file / missing key returns None (callers default sensibly) — EXCEPT
that the engine raises loudly when a REQUIRED path (e.g. the HY-Motion spike) is
both unconfigured AND not at its default location. That's the engine's call, not
config's: config stays a quiet reader; the gaze decides what's fatal.

See iris.default.yml (and config.example.toml at the repository root) for every key
and its default.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

_DEFAULT_NAME = "iris.default.yml"


def _deep_merge(base: dict, over: dict) -> dict:
    """Recursively layer `over` onto `base` (base is the packaged default; over is the
    user's file). Nested dicts merge key-by-key; scalars/lists in `over` replace base.
    So a partial override only changes the keys it names and never silently drops a
    key it did not repeat."""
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
            # The earlier name of local_models_load_at_boot. Without this an override
            # written for it would be ignored and the models would load.
            old = (over.get("models") or {}).get("load_at_boot")
            if old is not None and "local_models_load_at_boot" not in over:
                over["local_models_load_at_boot"] = old
            merged = _deep_merge(base, over)
            # __source__ names BOTH layers so diagnostics show the override + the base.
            merged["__source__"] = f"{p} (over {default_path.name})"
            merged["__own_file__"], merged["__over__"] = str(p), over
            return _apply_controls(_fill_paths(_fill_stack_ports(merged, over)), over)

    base["__source__"] = str(default_path)
    base["__own_file__"], base["__over__"] = None, {}
    return _apply_controls(_fill_paths(_fill_stack_ports(base, {})), {})


# ── values set by a control ──────────────────────────────────────────────────────
# A control (see controls.py) keeps the value it set in <state>/iris/controls.json,
# and that value is layered over the config files when a process starts. Only the
# keys named here are read from that file, so it cannot set anything else.
CONTROL_KEYS = ("local_models_load_at_boot",)
# Controls whose value is read each time it is needed, so a change takes effect at
# once. They are kept in the same file and are not layered into the loaded config.
LIVE_CONTROL_KEYS = ("percept.prefer.segment", "percept.prefer.embed", "percept.prefer.pose")


def _controls_file() -> Path:
    from . import paths
    return paths.app_state_dir("iris") / "controls.json"


def control_values() -> dict:
    """What controls have set, read from the file now: {key: {"value", "changedAt"}}."""
    import json
    try:
        doc = json.loads(_controls_file().read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict):
        return {}
    return {k: v for k, v in doc.items()
            if k in CONTROL_KEYS + LIVE_CONTROL_KEYS and isinstance(v, dict) and "value" in v}


def set_control_value(key: str, value) -> None:
    """Record a control's value. Processes read it when they start; `value` None
    removes it, so the config files decide again."""
    import json
    import time
    if key not in CONTROL_KEYS + LIVE_CONTROL_KEYS:
        raise KeyError(key)
    doc = control_values()
    if value is None:
        doc.pop(key, None)
    else:
        doc[key] = {"value": value,
                    "changedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = _controls_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)


def _apply_controls(cfg: dict, over: dict) -> dict:
    """Layer the controls' values over the files, and keep what the files said."""
    cfg["__files__"] = {k: (cfg.get(k), "own file" if k in over else "default")
                        for k in CONTROL_KEYS}
    for key, entry in control_values().items():
        if key in CONTROL_KEYS:
            cfg[key] = entry["value"]
    return cfg


def file_value(key: str) -> tuple[object, str]:
    """(value, source) the config files give a control's key, before any control:
    source is "own file" or "default"."""
    return _load()["__files__"][key]


def _stack_ports() -> dict:
    """`[ports]` from the stack-wide <config>/config.toml, or {} when there is none."""
    import sys
    import tomllib
    from . import paths
    g = paths.global_config_file()
    if not g.is_file():
        return {}
    try:
        ports = tomllib.loads(g.read_text()).get("ports", {})
        return ports if isinstance(ports, dict) else {}
    except (OSError, ValueError) as e:
        print(f"iris: WARNING, cannot read [ports] from {g} ({type(e).__name__}: {e}); "
              "using Iris's own ports", file=sys.stderr)
        return {}


def _fill_stack_ports(cfg: dict, over: dict) -> dict:
    """The door's port and Arke's address follow the stack-wide `[ports] iris` and
    `[ports] arke`, so every service on a machine agrees on them. A value the Iris
    override sets itself (server.port, render.url) is used as written."""
    ports = _stack_ports()
    iris_port, arke_port = ports.get("iris"), ports.get("arke")
    if iris_port and "port" not in (over.get("server") or {}):
        cfg.setdefault("server", {})["port"] = int(iris_port)
    if arke_port and "url" not in (over.get("render") or {}):
        cfg.setdefault("render", {})["url"] = f"http://127.0.0.1:{int(arke_port)}/forge-neo"
    return cfg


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


def default_path() -> Path:
    return Path(__file__).resolve().parent / _DEFAULT_NAME


def own_file() -> tuple[str | None, dict]:
    """(path, contents) of the override file in use; (None, {}) when there is none."""
    cfg = _load()
    return cfg.get("__own_file__"), cfg.get("__over__") or {}


def effective() -> dict:
    """The whole config in effect, without the loader's own bookkeeping keys."""
    return {k: v for k, v in _load().items() if not k.startswith("__")}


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
# A named roster selected with `tier: max|medium` in config, applied on restart.
#
# max     = ~24.3 GB resident: Qwen3.5-9B for see and text, 2B embed, full SAM3.
# medium  = ~18 GB resident: swaps see and text down to 4B while keeping 2B embed and
#           full SAM3, sized for a 32 GB Mac (workable on 16 GB).
# An explicit `model:`/`embed_model:`/`text_model:`/`sam3_checkpoint:` in config
# overrides the tier roster field-by-field.
_TIERS = {
    "max": {
        "model":       "mlx-community/Qwen3.5-9B-MLX-8bit",
        "text_model":  "mlx-community/Qwen3.5-9B-MLX-8bit",
        "embed_model": "mlx-community/Qwen3-VL-Embedding-2B-8bit",
        "sam3_checkpoint": None,                       # eye.SAM3_DEFAULT_REPO, full precision
        "_note": "full rig, ~24.3GB resident",
    },
    "medium": {
        "model":       "mlx-community/Qwen3.5-4B-MLX-8bit",
        "text_model":  "mlx-community/Qwen3.5-4B-MLX-8bit",
        "embed_model": "mlx-community/Qwen3-VL-Embedding-2B-8bit",
        # SAM3 stays full: mlx-community/sam3-8bit loads with a quantized conv weight
        # shape mismatch in the MLX builder and returns 0 regions on every prompt.
        # Swapping see and text to 4B reduces the footprint from ~24.3 GB to ~18 GB.
        "sam3_checkpoint": None,                        # full sam3-image (8bit is broken)
        "_note": "~18GB resident (4B see/text, full SAM3)",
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
