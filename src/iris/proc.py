"""Process helpers shared by the door and its sidecars: who listens on a port, and
how to stop it.

One stop rule for every process the door manages: SIGTERM, wait for the PROCESS to
exit (not for the port to free), SIGKILL when the drain time runs out, then confirm
the port is free.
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


def stop_port(port: int, label: str, drain_s: int, *, prog: str = "iris") -> bool:
    """Stop whoever listens on `port`. True when the port is free afterwards.

    Waits for the process, not the port. uvicorn drops its listener the moment SIGTERM
    lands and keeps the process alive until every in-flight request finishes, so a port
    check says "free" while the old process is still draining and still holding
    whatever it held. The process gets `drain_s` to finish real work, then SIGKILL: a
    request that cannot finish inside the drain is hung, and callers already handle a
    lost request by retrying."""
    pid = listener_pid(port)
    if pid is None:
        print(f"{prog}: {label} — nothing listening on :{port}")
        return True
    print(f"{prog}: stopping {label} pid {pid} on :{port}...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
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
            return True
        time.sleep(1)
    print(f"{prog}: ERROR — {label} still holds :{port} after SIGKILL", file=sys.stderr)
    return False
