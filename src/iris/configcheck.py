"""iris.configcheck — what the config in effect is, where each part comes from, and
whether anything in it is wrong.

    iris config show [--json]     the values in effect and which file set them
    iris config check [--json]    problems, one per line; exit 1 when any is an error

Both read files only. Neither needs the door to be running, and neither changes
anything.

A problem is an `error` when Iris cannot do what the file asks (a value of the
wrong kind, an enabled backend with no address) and a `warning` when the file
probably does not say what its author meant (a key the defaults do not list, a
credential file that is not there).
"""
from __future__ import annotations

import json

from . import config, paths, secrets

# Keys that are read but have no default, so the packaged file does not list them.
_ALSO_KNOWN = {"percept.salad", "vlm.salad", "models"}
# Sections whose keys are names the user chooses.
_FREE_FORM = {"percept.salad", "vlm.salad"}
# section → (the key that names a credential file, the file's default name, its env var)
# Perception nodes are looked for on every install, with or without a credential, so
# a missing one there is not reported.
_CREDENTIALS = {"vlm": ("api_auth_file", "vlm-api-auth", "VLM_API_AUTH"),
                "phala": ("api_key_file", "phala-api-key", "PHALA_API_KEY")}
# Sections that relay to one address and need it when enabled.
_NEED_URL = ("face", "dino", "gliner", "video_embed", "apple_vision", "embed8b", "siglip2", "iqa", "rerank")


def _defaults() -> dict:
    import yaml
    return yaml.safe_load(config.default_path().read_text()) or {}


def _flat(node: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in node.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v and key not in _FREE_FORM:
            out |= _flat(v, key)
        else:
            out[key] = v
    return out


def show() -> dict:
    """{"files": where each layer is, "values": every key in effect, "setBy": the
    keys that do not come from the packaged defaults and which layer set them}."""
    own_path, own = config.own_file()
    stack = config._stack_ports()
    controls = config.control_values()
    set_by = {k: "own file" for k in _flat(own)}
    if "models.load_at_boot" in set_by:
        set_by.setdefault("local_models_load_at_boot", "own file")
    if stack.get("iris") and "port" not in (own.get("server") or {}):
        set_by["server.port"] = "stack file"
    if stack.get("arke") and "url" not in (own.get("render") or {}):
        set_by["render.url"] = "stack file"
    for key in controls:
        set_by[key] = "control"
    values = _flat(config.effective())
    for key in config.LIVE_CONTROL_KEYS:
        if key in controls:
            values[key] = controls[key]["value"]
    return {"files": {"default": str(config.default_path()), "own": own_path,
                      "stack": str(paths.global_config_file()) if stack else None,
                      "controls": str(config._controls_file()) if controls else None},
            "values": values, "setBy": dict(sorted(set_by.items()))}


def _kind(v) -> str:
    return "number" if isinstance(v, (int, float)) and not isinstance(v, bool) else type(v).__name__


def check() -> list[dict]:
    """Every problem found, errors first. An empty list means none."""
    found: list[dict] = []

    def add(level: str, key: str, text: str) -> None:
        found.append({"level": level, "key": key, "text": text})

    try:
        own_path, own = config.own_file()
    except Exception as e:                            # noqa: BLE001 — the file does not parse
        return [{"level": "error", "key": "", "text": f"the config file cannot be read: "
                                                       f"{type(e).__name__}: {str(e)[:200]}"}]
    defaults = _flat(_defaults())
    sections = {k.rsplit(".", 1)[0] for k in defaults if "." in k}
    for key, value in _flat(own).items():
        if key == "models.load_at_boot":
            add("warning", key, "renamed to local_models_load_at_boot (top level); still read")
            continue
        if any(key == k or key.startswith(k + ".") for k in _ALSO_KNOWN):
            continue
        if key not in defaults:
            if key in sections:
                add("error", key, f"is a section in the defaults, but the file gives it a "
                                  f"{_kind(value)}")
            else:
                add("warning", key, "is not a key the packaged defaults list, so it is "
                                    "probably ignored; check the spelling")
            continue
        want = defaults[key]
        if want is not None and value is not None and _kind(want) != _kind(value):
            add("error", key, f"should be a {_kind(want)} like the default {want!r}; "
                              f"the file has the {_kind(value)} {value!r}")
    cfg = config.effective()
    for name in _NEED_URL:
        sec = cfg.get(name) if isinstance(cfg.get(name), dict) else {}
        if sec.get("enabled") and not str(sec.get("url") or "").strip():
            add("error", f"{name}.url", f"{name} is enabled but has no url")
    from . import phala, vlm
    using = {"vlm": vlm.spec() is not None, "phala": phala.spec() is not None}
    for name, (key, default_name, env) in _CREDENTIALS.items():
        if not using[name]:
            continue
        sec = cfg.get(name) if isinstance(cfg.get(name), dict) else {}
        if secrets.read(sec.get(key), default_name=default_name, env=env,
                        what=f"the {name} credential") is None:
            add("warning", f"{name}.{key}",
                f"{name} is in use but no credential was found: "
                f"{secrets.where(sec.get(key), default_name=default_name, env=env)}")
    return sorted(found, key=lambda p: (p["level"] != "error", p["key"]))


# ── the commands ─────────────────────────────────────────────────────────────────

def show_command(as_json: bool) -> int:
    doc = show()
    if as_json:
        print(json.dumps(doc, indent=2, default=str))
        return 0
    for name, path in doc["files"].items():
        print(f"{name + ':':<10} {path or '(none)'}")
    print()
    width = max(len(k) for k in doc["values"])
    for key, value in sorted(doc["values"].items()):
        by = doc["setBy"].get(key)
        print(f"{key:<{width}}  {json.dumps(value, default=str):<40} {by or ''}".rstrip())
    return 0


def check_command(as_json: bool) -> int:
    problems = check()
    errors = sum(p["level"] == "error" for p in problems)
    if as_json:
        print(json.dumps({"ok": not errors, "problems": problems}, indent=2))
    elif not problems:
        print(f"iris: the config is fine ({config.source()})")
    else:
        for p in problems:
            print(f"{p['level'] + ':':<9} {(p['key'] + ' ' if p['key'] else '')}{p['text']}")
        print(f"iris: {errors} error(s), {len(problems) - errors} warning(s) in {config.source()}")
    return 1 if errors else 0
