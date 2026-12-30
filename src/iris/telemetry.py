"""In-memory telemetry for the door's health routes: a rolling two-hour request count
and a cached view of every sidecar. Nothing here blocks a health request: the counters
are updated as requests finish, and the sidecars are probed by one background thread,
so GET /iris/health only reads memory.

last2h: 24 buckets of 5 minutes. Each finished request adds one to its bucket, under a
`kind` named by its path (percept/vlm, percept/embed, render, gen, ...). A request that
ends in 5xx counts as failed and every other one as processed: the two never overlap,
and meanMs is over both. Each kind under `byKind` carries its own processedBuckets and
failedBuckets (oldest first), so every route can be drawn as its own sparkline. GET
requests are not counted: they are health checks and
queue polls, not work.

Sidecars: the processes Iris relays to on this machine (vlm.local, vlm.jev,
apple_vision, gliner, embed8b, ...), the fixed remote servers (face, dino) and irisd.
Each enabled one is probed every POLL_S with a short timeout; a disabled one is listed
as disabled and never probed. `up` means the process answers AND its model reports
loaded; a process that answers while loading is up false with `loading` true.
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
SAMPLES_PER_BUCKET = 2000     # durations kept per bucket for p95Ms; past this the p95 is of the first 2000


class Last2h:
    """A ring of BUCKETS buckets, each BUCKET_S wide. Pure apart from the lock, and
    takes the clock as an argument so it can be tested with a fake one."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # per slot: [bucket number, {kind: [processed, failed, total ms]}, durations, longest]
        self._slots: list[list] = [[-1, {}, [], 0.0] for _ in range(BUCKETS)]

    def record(self, kind: str, ok: bool, ms: float, now: float | None = None) -> None:
        n = int((time.time() if now is None else now) // BUCKET_S)
        i = n % BUCKETS
        with self._lock:
            slot = self._slots[i]
            if slot[0] > n:
                return                                   # older than the window this slot holds
            if slot[0] != n:
                slot = self._slots[i] = [n, {}, [], 0.0]
            c = slot[1].setdefault(kind, [0, 0, 0.0])    # processed, failed, total ms
            c[0 if ok else 1] += 1
            c[2] += ms
            if len(slot[2]) < SAMPLES_PER_BUCKET:        # durations kept for the p95
                slot[2].append(ms)
            slot[3] = max(slot[3], ms)

    def snapshot(self, now: float | None = None) -> dict:
        n = int((time.time() if now is None else now) // BUCKET_S)
        oldest = n - BUCKETS + 1
        totals: dict[str, list] = {}
        series: dict[str, list] = {}                      # kind -> [processed per bucket, failed per bucket]
        per_p = [0] * BUCKETS                             # oldest to newest
        per_f = [0] * BUCKETS
        samples: list[float] = []
        longest = 0.0
        with self._lock:
            for idx, kinds, durations, slot_max in self._slots:
                if oldest <= idx <= n:
                    samples.extend(durations)
                    longest = max(longest, slot_max)
                    for k, (p, f, ms) in kinds.items():
                        t = totals.setdefault(k, [0, 0, 0.0])
                        t[0] += p
                        t[1] += f
                        t[2] += ms
                        per_p[idx - oldest] += p
                        per_f[idx - oldest] += f
                        sp, sf = series.setdefault(k, [[0] * BUCKETS, [0] * BUCKETS])
                        sp[idx - oldest] += p
                        sf[idx - oldest] += f
        processed = sum(t[0] for t in totals.values())
        failed = sum(t[1] for t in totals.values())
        calls = processed + failed
        total_ms = sum(t[2] for t in totals.values())
        samples.sort()
        p95 = samples[min(len(samples) * 95 // 100, len(samples) - 1)] if samples else 0.0
        return {
            "processed": processed,
            "failed": failed,
            "meanMs": round(total_ms / calls, 1) if calls else None,
            "p95Ms": round(p95, 1),
            "maxMs": round(longest, 1),
            "byKind": {k: {"processed": p, "failed": f,
                           "meanMs": round(ms / (p + f), 1) if p + f else None,
                           "processedBuckets": series[k][0], "failedBuckets": series[k][1]}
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
    """name → {enabled, url, path}: every process the door relays to, from config.
    The local sidecars come from the one table (sidecars.SIDECARS); irisd and the
    fixed remote servers are added here because the door never starts them from it."""
    from . import sidecars
    host = config.get("mlx", "host") or "127.0.0.1"
    port = int(config.get("mlx", "port", default=7500) or 7500)

    def remote(name: str) -> dict:
        section = config.section(name)
        return {"enabled": bool(section.get("enabled")), "url": section.get("url"), "path": "/healthz"}

    return ({"irisd": {"enabled": True, "url": f"http://{host}:{port}", "path": "/health"}}
            | sidecars.probe_specs()
            | {"face": remote("face"), "dino": remote("dino")})


_sidecars: dict[str, dict] = {}
_sidecars_lock = threading.Lock()


def _probe(name: str, s: dict) -> tuple[str, dict]:
    out = {"enabled": s["enabled"], "url": s["url"]}
    if not s["enabled"] or not s["url"]:
        return name, out
    t0 = time.monotonic()
    try:
        r = httpx.get(str(s["url"]).rstrip("/") + s["path"], timeout=PROBE_TIMEOUT_S)
        body = _json(r)
        # Up means it can do its work. A sidecar answers its health route with HTTP 200
        # and "ok": false while its model loads and after a load failed, so the status
        # code alone is not enough.
        up = r.status_code == 200 and body.get("ok") is not False
        out |= {"up": up, "status": r.status_code}
        if not up and r.status_code == 200:
            if body.get("error"):
                out["error"] = str(body["error"])[:160]
            else:
                out["loading"] = True
        if name == "irisd" and r.status_code == 200:
            out |= {k: body[k] for k in _IRISD_ROSTER if k in body}
        elif r.status_code == 200:
            # What the helper says it runs, as it says it: a page can then name the
            # model behind a capability without asking the helper itself.
            out |= {k: body[k] for k in _HELPER_ROSTER if isinstance(body.get(k), str)}
    except httpx.ReadTimeout:
        out |= {"up": True, "busy": True}            # it accepted the connection; it is working
    except Exception as e:                           # noqa: BLE001 — a probe never raises
        out |= {"up": False, "error": f"{type(e).__name__}"}
    out |= {"ms": round((time.monotonic() - t0) * 1000, 1), "at": round(time.time(), 1)}
    return name, out


def _json(r) -> dict:
    try:
        body = r.json()
    except Exception:                                # noqa: BLE001 — not every health route is JSON
        return {}
    return body if isinstance(body, dict) else {}


def poll_now() -> None:
    """One poll on a short-lived pool: fills the cache before the first request."""
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="iris-sidecar") as pool:
        poll_once(pool)


_IRISD_ROSTER = ("ready", "local_models_load_at_boot", "tier", "models")
_HELPER_ROSTER = ("model", "provider", "backend")


def poll_once(pool: ThreadPoolExecutor) -> None:
    results = dict(pool.map(lambda kv: _probe(*kv), sidecar_specs().items()))
    with _sidecars_lock:
        # irisd answers nothing while it is inside a model call. Its models are still
        # the ones it last reported, so a busy reading keeps that roster.
        now, was = results.get("irisd") or {}, _sidecars.get("irisd") or {}
        if now.get("busy"):
            now |= {k: was[k] for k in _IRISD_ROSTER if k in was}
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
