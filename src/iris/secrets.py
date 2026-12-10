"""Credentials are files. One reader for every key and password the door side uses.

Where a credential is looked for, first hit wins:
  1. its file: the name in config (a bare or relative name resolves inside
     <config>/secrets/, see paths.py; an absolute or ~ path is used as written);
  2. its environment variable;
  3. an older location, still read so an upgrade does not break a running install;
     using one prints a single line saying where the credential belongs now.

A secret file that group or other can read gets one warning. A value is never
printed, logged or put in an error: messages name the file or the variable only.
"""
from __future__ import annotations

import os
import stat
import sys
import threading
from pathlib import Path

from . import paths

_said: set[str] = set()                # warnings already printed, one per subject
_lock = threading.Lock()


def _say_once(subject: str, message: str) -> None:
    with _lock:
        if subject in _said:
            return
        _said.add(subject)
    print(f"  iris.secrets: {message}", file=sys.stderr)


def resolve(name: str) -> Path:
    """A credential file's path: absolute and ~ paths as written, anything else
    inside the stack's secrets directory."""
    p = Path(os.path.expanduser(str(name)))
    return p if p.is_absolute() else paths.secrets_dir() / p


def _read_file(path: Path) -> str | None:
    """The file's content without surrounding whitespace, or None when it is missing,
    unreadable or empty. Warns once if group or other can read it."""
    try:
        mode = path.stat().st_mode
        value = path.read_text().strip()
    except OSError:
        return None
    if not value:
        return None
    if stat.S_IMODE(mode) & 0o077:
        _say_once(f"mode:{path}", f"{path} is readable by group or other; run `chmod 600 {path}`")
    return value


def read(name: str | None, *, default_name: str, env: str | None = None,
         legacy: tuple[str, ...] = (), what: str) -> str | None:
    """Find one credential. `name` is the config value (None or "" = `default_name`),
    `env` its environment variable, `legacy` older file locations, `what` a few words
    for the messages ("the Phala API key"). Returns the value, or None when it is
    nowhere."""
    target = resolve(name or default_name)
    value = _read_file(target)
    if value is not None:
        return value
    if env:
        value = (os.environ.get(env) or "").strip()
        if value:
            return value
    for old in legacy:
        old_path = Path(os.path.expanduser(old))
        value = _read_file(old_path)
        if value is not None:
            _say_once(f"legacy:{old_path}",
                      f"{what} was read from its old location {old_path}; move it to "
                      f"{paths.secret_file(default_name)} (mode 600)")
            return value
    return None


def where(name: str | None, *, default_name: str, env: str | None = None) -> str:
    """For a "not found" message: the places that were looked in, never a value."""
    places = str(resolve(name or default_name))
    return f"{places} or ${env}" if env else places
