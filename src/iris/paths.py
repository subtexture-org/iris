"""Where Iris keeps config, secrets, identity records, pid files, logs and state.

The same rules as the rest of the Subtexture stack (tessera's SubtexturePaths), so
every daemon on a machine agrees on one layout:

    config    $SUBTEXTURE_CONFIG_DIR, else $XDG_CONFIG_HOME/subtexture, else ~/.config/subtexture
    state     $SUBTEXTURE_STATE_DIR,  else $XDG_STATE_HOME/subtexture,  else ~/.local/state/subtexture
    identity  $SUBTEXTURE_IDENTITY_DIR, else <config>/identity, else ~/.lex/identity when
              only that exists

    <config>/config.toml          stack-wide settings (auth_mode)
    <config>/secrets/<name>       credential files (directory 0700, files 0600)
    <state>/run/<daemon>.pid      one pid file per daemon
    <state>/logs/<daemon>.log     one log per daemon
    <state>/iris/                 Iris's own runtime state (the memory CSV)

An empty environment variable counts as unset. Nothing here creates a directory;
callers create what they write to.
"""
from __future__ import annotations

import os
from pathlib import Path


def _env(name: str) -> Path | None:
    v = os.environ.get(name)
    return Path(v).expanduser() if v else None


def _home() -> Path:
    return Path(os.path.expanduser("~"))


def config_dir() -> Path:
    return (_env("SUBTEXTURE_CONFIG_DIR")
            or (_env("XDG_CONFIG_HOME") or _home() / ".config") / "subtexture")


def state_dir() -> Path:
    return (_env("SUBTEXTURE_STATE_DIR")
            or (_env("XDG_STATE_HOME") or _home() / ".local" / "state") / "subtexture")


def global_config_file() -> Path:
    return config_dir() / "config.toml"


def secrets_dir() -> Path:
    return config_dir() / "secrets"


def secret_file(name: str) -> Path:
    return secrets_dir() / name


def identity_dir() -> Path:
    override = _env("SUBTEXTURE_IDENTITY_DIR")
    if override:
        return override
    sub = config_dir() / "identity"
    if sub.exists():
        return sub
    legacy = _home() / ".lex" / "identity"
    return legacy if legacy.exists() else sub


def jwks_file() -> Path:
    return identity_dir() / "jwks.json"


def run_dir() -> Path:
    return state_dir() / "run"


def pid_file(daemon: str) -> Path:
    return run_dir() / f"{daemon}.pid"


def logs_dir() -> Path:
    return state_dir() / "logs"


def log_file(daemon: str) -> Path:
    return logs_dir() / f"{daemon}.log"


def app_state_dir(app: str = "iris") -> Path:
    return state_dir() / app


PERMISSIVE, ENFORCED = "permissive", "enforced"


def auth_mode() -> str:
    """The stack's auth mode, "permissive" or "enforced".

    $SUBTEXTURE_AUTH_MODE when it is set and not blank, else the top-level `auth_mode`
    key of <config>/config.toml, else permissive (no file, or no key). Anything present
    but not understood (an unknown value, an unquoted value, an unreadable file) is
    enforced: a typo must never switch checking off."""
    raw = os.environ.get("SUBTEXTURE_AUTH_MODE", "")
    if raw.strip():
        return _parse_mode(raw)
    try:
        text = global_config_file().read_text()
    except FileNotFoundError:
        return PERMISSIVE
    except OSError:
        return ENFORCED
    for line in text.splitlines():
        line = _strip_comment(line).strip()
        if not line:
            continue
        if line.startswith("["):
            break                                     # only top-level keys count
        key, sep, value = line.partition("=")
        if not sep or key.strip() != "auth_mode":
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            return _parse_mode(value[1:-1])
        return ENFORCED                               # not a quoted string
    return PERMISSIVE


def _parse_mode(value: str) -> str:
    value = value.strip()
    return value if value in (PERMISSIVE, ENFORCED) else ENFORCED


def _strip_comment(line: str) -> str:
    """The line without a trailing TOML comment; a # inside quotes is kept."""
    double = single = escaped = False
    for i, ch in enumerate(line):
        if escaped:
            escaped = False
        elif ch == "\\" and double:
            escaped = True
        elif ch == '"' and not single:
            double = not double
        elif ch == "'" and not double:
            single = not single
        elif ch == "#" and not double and not single:
            return line[:i]
    return line
