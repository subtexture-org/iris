"""Where Iris keeps config, secrets, identity records, pid files, logs and state.

The same rules as the rest of the Subtexture stack (tessera's SubtexturePaths), so
every daemon on a machine agrees on one layout:

    config    $SUBTEXTURE_CONFIG_DIR, else $XDG_CONFIG_HOME/subtexture, else ~/.config/subtexture
    state     $SUBTEXTURE_STATE_DIR,  else $XDG_STATE_HOME/subtexture,  else ~/.local/state/subtexture
    identity  $SUBTEXTURE_IDENTITY_DIR, else <config>/identity, else ~/.lex/identity when
              only that exists

    <config>/config.toml          stack-wide settings (auth_mode, read by subtexture_auth)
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
