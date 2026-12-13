"""Process helpers shared by the door and its sidecars: who listens on a port, and
how to stop it.

One stop rule for every process the door manages: find the process from its pid file
(falling back to whoever listens on its port), confirm it is the process we mean,
SIGTERM, wait for the PROCESS to exit (not for the port to free), SIGKILL when the
drain time runs out, then confirm the port is free.

Pid files live at <state>/run/<daemon>.pid (see paths.py). A pid file is a hint, never
proof: pids are reused, so a pid is only signalled after `confirmed` agrees that it
listens on the expected port or runs the expected command.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time


def listener_pid(port: int) -> int | None:
    """Pid of the process listening on `port`, or None. Found with lsof by port, never
    by matching a command line (a command line can be a relative path that no pattern
    matches). -nP skips host and service name lookups, which can take seconds."""
    try:
        out = subprocess.run(["lsof", "-nP", f"-tiTCP:{port}", "-sTCP:LISTEN"],
                             capture_output=True, text=True).stdout.split()
    except OSError:
        return None                                   # no lsof on this system
    return int(out[0]) if out else None


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def command_of(pid: int) -> str:
    """The process's command line, or "" when it cannot be read."""
    try:
        return subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def write_pid(daemon: str, pid: int) -> None:
    """Record `pid` as the running `daemon`. Best effort: a pid file that cannot be
    written costs nothing but the fallback to the port lookup."""
    from . import paths
    try:
        f = paths.pid_file(daemon)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".pid.tmp")
        tmp.write_text(f"{pid}\n")
        os.replace(tmp, f)
    except OSError as e:
        print(f"iris: could not write the pid file for {daemon} ({e})", file=sys.stderr)


def read_pid(daemon: str) -> int | None:
    from . import paths
    try:
        return int(paths.pid_file(daemon).read_text().strip())
    except (OSError, ValueError):
        return None


def remove_pid(daemon: str, only_if: int | None = None) -> None:
    """Delete the pid file; with `only_if`, only when it still names that pid (so a
    process that was replaced does not delete its successor's file)."""
    from . import paths
    if only_if is not None and read_pid(daemon) != only_if:
        return
    try:
        paths.pid_file(daemon).unlink()
    except OSError:
        pass


def confirmed(pid: int, port: int | None, markers: tuple[str, ...]) -> bool:
    """Is `pid` really the daemon we mean? It must be alive, and either listen on the
    daemon's port or run a command line containing one of `markers`."""
    if not alive(pid):
        return False
    if port is not None and listener_pid(port) == pid:
        return True
    cmd = command_of(pid)
    return any(m in cmd for m in markers)


def find_daemon(daemon: str | None, port: int | None, markers: tuple[str, ...] = ()) -> int | None:
    """The daemon's pid: from its pid file when that pid is confirmed, otherwise the
    process listening on its port (an instance started before pid files, or by hand)."""
    if daemon:
        pid = read_pid(daemon)
        if pid is not None and confirmed(pid, port, markers):
            return pid
    return listener_pid(port) if port is not None else None


def tail(path, lines: int = 30) -> str:
    """The last `lines` lines of a text file, for a failure report."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            return "\n".join(f.read().decode("utf-8", "replace").splitlines()[-lines:])
    except OSError as e:
        return f"(cannot read {path}: {e})"


def cap_log(path, max_bytes: int) -> bool:
    """Keep a log another process is appending to under `max_bytes`: when it is over,
    copy it to <path>.1 (replacing the previous one) and truncate it in place. The
    writer needs no cooperation as long as it opened the file for append, which is how
    every sidecar's output is opened; a few lines written during the copy can be lost.
    Returns True when the file was capped."""
    try:
        if os.path.getsize(path) < max_bytes:
            return False
        import shutil
        shutil.copyfile(path, f"{path}.1")
        os.truncate(path, 0)
        return True
    except OSError:
        return False


def stop_port(port: int, label: str, drain_s: int, *, prog: str = "iris",
              daemon: str | None = None, markers: tuple[str, ...] = ()) -> bool:
    """Stop the daemon on `port`. True when the port is free afterwards.

    The process is found from `daemon`'s pid file when that pid is confirmed (it
    listens on `port`, or its command line contains one of `markers`), otherwise it is
    whoever listens on `port`. The pid file is removed once the port is free.

    Waits for the process, not the port. uvicorn drops its listener the moment SIGTERM
    lands and keeps the process alive until every in-flight request finishes, so a port
    check says "free" while the old process is still draining and still holding
    whatever it held. The process gets `drain_s` to finish real work, then SIGKILL: a
    request that cannot finish inside the drain is hung, and callers already handle a
    lost request by retrying."""
    pid = find_daemon(daemon, port, markers)
    if pid is None:
        print(f"{prog}: {label} — nothing listening on :{port}")
        if daemon:
            remove_pid(daemon)                        # a stale file, if there was one
        return True
    print(f"{prog}: stopping {label} pid {pid} on :{port}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        if daemon:
            remove_pid(daemon)
        return True
    for waited in range(drain_s):
        if not alive(pid):
            print(f"{prog}: {label} pid {pid} exited after {waited}s")
            break
        time.sleep(1)
    else:
        print(f"{prog}: {label} pid {pid} still draining after {drain_s}s — SIGKILL "
              f"(whatever it was waiting on was not going to finish)", file=sys.stderr)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for _ in range(10):
            if not alive(pid):
                break
            time.sleep(0.5)
    for _ in range(10):
        if listener_pid(port) is None:
            if daemon:
                remove_pid(daemon)
            return True
        time.sleep(1)
    print(f"{prog}: ERROR — {label} still holds :{port} after SIGKILL", file=sys.stderr)
    return False
