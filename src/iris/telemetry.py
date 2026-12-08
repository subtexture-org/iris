"""In-memory telemetry for the door's health routes: a rolling two-hour request count
and a cached view of every sidecar. Nothing here blocks a health request: the counters
are updated as requests finish, and the sidecars are probed by one background thread,
so GET /iris/health only reads memory.

last2h: 24 buckets of 5 minutes. Each finished request adds one to its bucket, under a
`kind` named by its path (percept/vlm, percept/embed, render, gen, ...). A request that
ends in 5xx counts as failed. GET requests are not counted: they are health checks and
queue polls, not work.

Sidecars: the processes Iris relays to on this machine (vlm.local, vlm.jev,
video_embed, apple_vision, gliner), the fixed remote servers (face, dino) and irisd.
Each enabled one is probed every POLL_S with a short timeout; a disabled one is listed
as disabled and never probed.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from . import config

BUCKET_S = 300
BUCKETS = 24
POLL_S = 10.0
PROBE_TIMEOUT_S = 2.0


class Last2h:
    """A ring of BUCKETS buckets, each BUCKET_S wide. Pure apart from the lock, and
    takes the clock as an argument so it can be tested with a fake one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: list[tuple[int, dict]] = [(-1, {}) for _ in range(BUCKETS)]

    def record(self, kind: str, ok: bool, ms: float, now: float | None = None) -> None:
        n = int((time.time() if now is None else now) // BUCKET_S)
        i = n % BUCKETS
        with self._lock:
            idx, kinds = self._slots[i]
            if idx > n:
                return                                   # older than the window this slot holds
            if idx != n:
                kinds = {}
                self._slots[i] = (n, kinds)
            c = kinds.setdefault(kind, [0, 0, 0.0])      # processed, failed, total ms
            c[0] += 1
            c[1] += 0 if ok else 1
            c[2] += ms

    def snapshot(self, now: float | None = None) -> dict:
        n = int((time.time() if now is None else now) // BUCKET_S)
        oldest = n - BUCKETS + 1
        totals: dict[str, list] = {}
        per_p = [0] * BUCKETS                             # oldest to newest
        per_f = [0] * BUCKETS
        with self._lock:
            for idx, kinds in self._slots:
                if oldest <= idx <= n:
                    for k, (p, f, ms) in kinds.items():
                        t = totals.setdefault(k, [0, 0, 0.0])
                        t[0] += p
                        t[1] += f
                        t[2] += ms
                        per_p[idx - oldest] += p
                        per_f[idx - oldest] += f
        processed = sum(t[0] for t in totals.values())
        total_ms = sum(t[2] for t in totals.values())
        return {
            "processed": processed,
            "failed": sum(t[1] for t in totals.values()),
            "meanMs": round(total_ms / processed, 1) if processed else None,
            "byKind": {k: {"processed": p, "failed": f,
                           "meanMs": round(ms / p, 1) if p else None}
                       for k, (p, f, ms) in sorted(totals.items())},
            "bucketSeconds": BUCKET_S,
            "bucketStartEpoch": oldest * BUCKET_S,
            "processedBuckets": per_p,
            "failedBuckets": per_f,
        }


last2h = Last2h()


def kind_of(path: str) -> str:
    """/percept/vlm → percept/vlm; /gen/ltx/pick/upload/image → gen/ltx; /render → render."""
    parts = [p for p in path.strip("/").split("/") if p]
    if not parts:
        return "root"
    if parts[0] in ("percept", "gen", "neoforge") and len(parts) > 1:
        return f"{parts[0]}/{parts[1]}"
    return parts[0]


# ── sidecars ──────────────────────────────────────────────────────────────────────
def sidecar_specs() -> dict[str, dict]:
    """name → {enabled, url, path}: every process the door relays to, from config."""
    vlm = config.section("vlm")
    local = vlm.get("local") if isinstance(vlm.get("local"), dict) else {}
    jev = vlm.get("jev") if isinstance(vlm.get("jev"), dict) else {}
    host = config.get("mlx", "host") or "127.0.0.1"
    port = int(config.get("mlx", "port", default=1218) or 1218)

    def spec(section: dict, path: str) -> dict:
        return {"enabled": bool(section.get("enabled")), "url": section.get("url"), "path": path}

    return {
        "irisd": {"enabled": True, "url": f"http://{host}:{port}", "path": "/health"},
        "vlm.local": spec(local, "/health"),
        "vlm.jev": spec(jev, "/health"),
        "video_embed": spec(config.section("video_embed"), "/health"),
        "apple_vision": spec(config.section("apple_vision"), "/health"),
        "gliner": spec(config.section("gliner"), "/health"),
        "face": spec(config.section("face"), "/healthz"),
        "dino": spec(config.section("dino"), "/healthz"),
    }


_sidecars: dict[str, dict] = {}
_sidecars_lock = threading.Lock()


def _probe(name: str, s: dict) -> tuple[str, dict]:
    out = {"enabled": s["enabled"], "url": s["url"]}
    if not s["enabled"] or not s["url"]:
        return name, out
    t0 = time.monotonic()
    try:
        r = httpx.get(str(s["url"]).rstrip("/") + s["path"], timeout=PROBE_TIMEOUT_S)
        out |= {"up": r.status_code == 200, "status": r.status_code}
    except httpx.ReadTimeout:
        out |= {"up": True, "busy": True}            # it accepted the connection; it is working
    except Exception as e:                           # noqa: BLE001 — a probe never raises
        out |= {"up": False, "error": f"{type(e).__name__}"}
    out |= {"ms": round((time.monotonic() - t0) * 1000, 1), "at": round(time.time(), 1)}
    return name, out


def poll_once(pool: ThreadPoolExecutor) -> None:
    results = dict(pool.map(lambda kv: _probe(*kv), sidecar_specs().items()))
    with _sidecars_lock:
        _sidecars.clear()
        _sidecars.update(results)


def sidecars() -> dict[str, dict]:
    with _sidecars_lock:
        now = time.time()
        return {n: (s | {"age_s": round(now - s["at"], 1)} if "at" in s else dict(s))
                for n, s in _sidecars.items()}


def _poll_loop() -> None:
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="iris-sidecar") as pool:
        while True:
            try:
                poll_once(pool)
            except Exception:                        # noqa: BLE001 — the poller never dies
                pass
            time.sleep(POLL_S)


def start() -> None:
    threading.Thread(target=_poll_loop, name="iris-sidecars", daemon=True).start()
