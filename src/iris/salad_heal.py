"""Reallocate a Salad node that is online on the tailnet but not doing the work.

Salad hands out home machines, and some of them never work: the tailnet path stays on
a relay that cannot carry an image upload, or the node misses most of its health
checks for as long as it lives. Salad does not notice either one; the group just runs
at half strength until a human presses Reallocate (goodlux, 2026-10-20: do that from
Iris, no separate watcher). The roster refresh in percept.py and vlm.py already looks
at every node every few seconds, so it feeds this module what it saw, and this module
asks Salad for a different machine when a node stays bad.

A node is reallocated when it has been seen for at least WINDOW_S and, over that
window, either
  - every sample was relayed (no direct tailnet path), or
  - at least BAD_SHARE of its health checks failed.
Never when every online node in the group looks bad at once: that is the Mac's own
link (a full upload pipe makes every check time out), not the machines. At most one
reallocation per group per WINDOW_S, so a wrong call costs one node's re-pull, not
the group.

Config, per roster in iris.yml (absent = off):
    salad: {org: <salad-org>, project: <salad-project>, group: <container-group>,
            api_key_file: <file holding the Salad API key>}
The key file is a name inside <config>/secrets/ (default salad-api-key) or a full path;
$SALAD_API_KEY is used when there is no file.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from collections import deque

import httpx

from . import secrets

WINDOW_S = 15 * 60
BAD_SHARE = 0.8
MIN_SAMPLES = 20
_API = "https://api.salad.com/api/public/organizations/{org}/projects/{project}/containers/{group}"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class Healer:
    def __init__(self, label: str):
        self.label = label
        self._samples: dict[str, deque] = {}         # name → (t, ready, relayed)
        self._first_seen: dict[str, float] = {}
        self._last_action = 0.0
        self._lock = threading.Lock()

    def observe(self, salad: dict | None, found: dict[str, dict], now: float | None = None) -> str | None:
        """Record one refresh; start a reallocation if a node has earned one. Returns
        the name of the node being reallocated (for tests), else None."""
        if not isinstance(salad, dict) or not salad.get("group"):
            return None
        now = time.time() if now is None else now
        bad: dict[str, str] = {}
        online = 0
        with self._lock:
            for name, node in found.items():
                if not node.get("online"):
                    continue
                online += 1
                self._first_seen.setdefault(name, now)
                q = self._samples.setdefault(name, deque())
                q.append((now, bool(node.get("ready")), bool(node.get("relayed"))))
                while q and q[0][0] < now - WINDOW_S:
                    q.popleft()
                if now - self._first_seen[name] < WINDOW_S or len(q) < MIN_SAMPLES:
                    continue
                if all(r for _, _, r in q):
                    bad[name] = f"relayed for {WINDOW_S // 60} min"
                elif sum(1 for _, ok, _ in q if not ok) >= BAD_SHARE * len(q):
                    failed = sum(1 for _, ok, _ in q if not ok)
                    bad[name] = f"{failed} of {len(q)} health checks failed in {WINDOW_S // 60} min"
            for name in list(self._samples):                  # forget nodes that left
                if name not in found:
                    self._samples.pop(name, None)
                    self._first_seen.pop(name, None)
            if not bad or now - self._last_action < WINDOW_S:
                return None
            if len(bad) >= online and not any(w.startswith("relayed") for w in bad.values()):
                return None                                   # everyone at once: the Mac's link
            name = sorted(bad)[0]
            why = bad[name]
            self._last_action = now
            self._samples.pop(name, None)
            self._first_seen.pop(name, None)
        threading.Thread(target=self._reallocate, args=(salad, name, why),
                         name=f"iris-heal-{self.label}", daemon=True).start()
        return name

    def _reallocate(self, salad: dict, name: str, why: str) -> None:
        m = _UUID.search(name)
        if not m:
            print(f"  iris.salad: {self.label} {name} is bad ({why}) but has no machine id",
                  file=sys.stderr)
            return
        machine = m.group(0)
        try:
            key = secrets.read(salad.get("api_key_file"), default_name="salad-api-key",
                               env="SALAD_API_KEY", what="the Salad API key")
            if not key:
                print(f"  iris.salad: {self.label} {name} is bad ({why}) but there is no Salad API "
                      f"key at " + secrets.where(salad.get("api_key_file"), default_name="salad-api-key",
                                                 env="SALAD_API_KEY"), file=sys.stderr)
                return
            base = _API.format(org=salad["org"], project=salad["project"], group=salad["group"])
            h = {"Salad-Api-Key": key}
            r = httpx.get(f"{base}/instances", headers=h, timeout=60)
            r.raise_for_status()
            ids = [i.get("id") for i in r.json().get("instances") or []
                   if i.get("machine_id") == machine]
            if not ids:
                print(f"  iris.salad: {self.label} {name} is bad ({why}) but is not in "
                      f"{salad['group']} any more", file=sys.stderr)
                return
            r = httpx.post(f"{base}/instances/{ids[0]}/reallocate", headers=h, timeout=60)
            print(f"  iris.salad: reallocated {name} in {salad['group']} ({why}) → HTTP "
                  f"{r.status_code}", file=sys.stderr)
        except Exception as e:                                # noqa: BLE001
            print(f"  iris.salad: reallocating {name} in {salad.get('group')} ({why}) failed: "
                  f"{type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
