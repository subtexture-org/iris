"""percept — the door's relay to the tailnet perception nodes (deploy/salad-percept).

A node serves /segment, /embed, /pose and /depth on a cheap CUDA card. The door's
/percept/* routes, and only those, come here:

    percept.forward("segment", body, content_type)  → (status, content, ctype) | None

`forward` is the one a caller reaches: the request's bytes go to the node exactly as
they arrived and the node's bytes come back exactly as they were sent, status included.
Nothing is parsed, defaulted or renamed in either direction, so a caller talks to the
node's own API whether or not this door is in the path (goodlux, 2026-09-18).

`call` builds a multipart body from parts and returns parsed JSON; it is for callers
INSIDE this process, never for a route. The node's answer comes back unchanged. Nothing
is refused for being busy: a gaze goes to the node with the shortest queue for its model
and waits there. None means no node could take it — none ready, or every ready node
failed — and the door answers 503 backend_down. There is
no fallback to the Mac: the local routes never use these nodes, and these routes never
use irisd.

Discovery mirrors arke.discovery: `tailscale status --json`, keep peers carrying the
configured tag, dedupe a recreated container's ghost by hostname (prefer online, then
newest handshake), and admit only nodes whose /healthz answers 200 — a percept node
says 503 until all three models are hot, so a cold node is never handed work.

Config (iris.yml):
    percept:
      enabled: true
      tag: "tag:percept"
      port: 8000
      bin: "/opt/homebrew/bin/tailscale"
      api_auth: "user:pass"          # == PERCEPT_API_AUTH on the Salad group
      timeout_s: 300                 # backstop only; a lost node is caught by its health check
      refresh_s: 20                  # how stale the node list may be
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import httpx

from . import config
from .salad_heal import Healer

_guard = threading.Lock()
_healer = Healer("percept")          # reallocates a Salad node that stays bad
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error"}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across ready nodes
_MAX_STALENESS_S = 180.0


_MODES = ("local", "nodes")


def mode() -> str:
    """Where /percept/{segment,embed,pose,depth} go: "off" (percept.enabled false),
    "local" (irisd's own models on this machine) or "nodes" (remote CUDA nodes). An
    unknown percept.mode raises: a typo must not silently pick a backend whose vectors
    land in a caller's index."""
    s = config.get("percept", default=None)
    if not isinstance(s, dict) or not s.get("enabled"):
        return "off"
    m = str(s.get("mode") or "local")
    if m not in _MODES:
        raise ValueError(f"percept.mode must be one of {_MODES}, not {m!r}")
    return m


def spec() -> dict | None:
    """The node settings, only when percept.mode is "nodes"."""
    return config.get("percept") if mode() == "nodes" else None


def parse_peers(status: dict, *, tag: str, port: int) -> dict[str, dict]:
    """The tagged peers in one `tailscale status --json` document → {name: node}.
    Pure; tested on a canned document. Same ghost rule as Arke: a recreated Salad
    container rejoins under the same hostname while the old offline entry lingers,
    so an online peer wins and, between online peers, the newest handshake."""
    found: dict[str, dict] = {}
    for peer in (status.get("Peer") or {}).values():
        tags = list(peer.get("Tags") or [])
        if tag not in tags:
            continue
        ips = [ip for ip in (peer.get("TailscaleIPs") or []) if ":" not in ip]
        if not ips:
            continue
        name = (str(peer.get("HostName") or "").strip()
                or str(peer.get("DNSName") or "").split(".")[0] or ips[0])
        prev = found.get(name)
        if prev is not None:
            if not peer.get("Online"):
                continue
            if prev["online"] and str(peer.get("LastHandshake") or "") <= prev.get("_hs", ""):
                continue
        found[name] = {"url": f"http://{ips[0]}:{port}", "online": bool(peer.get("Online")),
                       "ready": False, "error": None,
                       # no direct address = traffic goes through a Tailscale relay
                       "relayed": bool(peer.get("Online")) and not peer.get("CurAddr"),
                       "_hs": str(peer.get("LastHandshake") or "")}
    for p in found.values():
        p.pop("_hs", None)
    return found


def _status(s: dict) -> dict:
    cmd = [str(s.get("bin") or "tailscale"), "status", "--json"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    if out.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} → rc {out.returncode}: {out.stderr.strip()[:160]}")
    return json.loads(out.stdout or "{}")


def _probe(url: str, timeout: float = 3.0) -> tuple[bool, str | None]:
    try:
        r = httpx.get(url + "/healthz", timeout=timeout)
        return r.status_code == 200, (None if r.status_code == 200 else f"healthz {r.status_code}")
    except httpx.HTTPError as e:
        return False, f"{type(e).__name__}"


def refresh(force: bool = False) -> None:
    """Re-read the tailnet and re-probe every tagged node, if the list is older than
    refresh_s (or force). Failures keep the last good list — a flaky `tailscale
    status` must not empty the pool mid-flight; staleness past 3 min does."""
    global _nodes, _nodes_at
    s = spec()
    if s is None:
        return
    with _guard:
        age = time.time() - _nodes_at
    if not force and age < float(s.get("refresh_s", 20) or 20):
        return
    try:
        found = parse_peers(_status(s), tag=str(s.get("tag") or "tag:percept"),
                            port=int(s.get("port", 8000) or 8000))
    except Exception as e:                                     # noqa: BLE001
        print(f"  iris.percept: discovery failed ({type(e).__name__}: {str(e)[:120]})",
              file=sys.stderr)
        with _guard:
            if time.time() - _nodes_at > _MAX_STALENESS_S:
                _nodes = {}
        return
    for name, node in found.items():
        if node["online"]:
            node["ready"], node["error"] = _probe(node["url"])
    _healer.observe(s.get("salad"), found)
    with _guard:
        was = {n for n, p in _nodes.items() if p["ready"]}
        now = {n for n, p in found.items() if p["ready"]}
        _nodes, _nodes_at = found, time.time()
    for n in sorted(now - was):
        print(f"  iris.percept: +{n} ready at {found[n]['url']}", file=sys.stderr)
    for n in sorted(was - now):
        print(f"  iris.percept: -{n} ({found.get(n, {}).get('error') or 'gone'})", file=sys.stderr)


class NodeLost(httpx.TransportError):
    """The node a call was waiting on went offline on the tailnet before it answered."""


def watched_post(url: str, alive, poll_s: float = 1.0, **kw) -> httpx.Response:
    """httpx.post, abandoned the moment `alive()` turns False.

    Iris owns the timer, not the caller (goodlux, 2026-10-08): a Salad host can vanish
    without a TCP reset, and a plain post would then sit until its read timeout. The
    post runs on a worker thread; this thread polls `alive()` (the roster, refreshed on
    its own cadence) every poll_s and raises NodeLost when the node is gone, so the
    caller can send the request elsewhere at once. An abandoned post finishes or times
    out on its own thread and its answer is dropped."""
    box: dict = {}

    def run() -> None:
        try:
            box["r"] = httpx.post(url, **kw)
        except Exception as e:                                 # noqa: BLE001
            box["e"] = e

    t = threading.Thread(target=run, name="iris-post", daemon=True)
    t.start()
    while True:
        t.join(poll_s)
        if not t.is_alive():
            break
        if not alive():
            raise NodeLost(f"{url}: node left the roster mid-call")
    if "e" in box:
        raise box["e"]
    return box["r"]


def _url_alive(url: str) -> bool:
    """Is the node a call is waiting on still there? Online on the tailnet is the test,
    not a passing /healthz (goodlux, 2026-10-14): a busy node can miss its health check
    while it works on this very call, and abandoning the call then threw the work away
    and sent Pan a 503. A failed health check only keeps new calls off the node."""
    refresh()
    with _guard:
        return any(p["url"] == url and p["online"] for p in _nodes.values())


def ready_urls() -> list[str]:
    refresh()
    with _guard:
        return [p["url"] for p in _nodes.values() if p["ready"]]


def online_urls() -> list[str]:
    """Nodes online on the tailnet whose last health check failed. Tried after the ready
    ones, never refused outright (goodlux, 2026-10-18): the Mac's upload link is full
    with Pan's images, so a 2-3 s health check to a working node times out in waves,
    and refusing then sent Pan 503s for nodes that were up. The call itself finds out."""
    refresh()
    with _guard:
        return [p["url"] for p in _nodes.values() if p["online"] and not p["ready"]]


def snapshot() -> dict:
    """For /health: what percept believes right now, without a refresh."""
    with _guard:
        return {"enabled": spec() is not None, "mode": mode(),
                "ready": sorted(n for n, p in _nodes.items() if p["ready"]),
                "nodes": {n: {k: p[k] for k in ("url", "online", "ready", "error")}
                          for n, p in _nodes.items()},
                "age_s": round(time.time() - _nodes_at, 1) if _nodes_at else None}


def _mark_down(url: str, why: str) -> None:
    with _guard:
        for p in _nodes.values():
            if p["url"] == url:
                p["ready"], p["error"] = False, why


_MODEL_FOR = {"segment": "sam3", "embed": "embed", "pose": "pose", "depth": "depth"}


def _least_loaded(urls: list[str], gaze: str) -> list[str]:
    """Every answering candidate, shortest queue for this gaze's model first (ties keep
    round-robin order). Nothing is left out for being busy (goodlux, 2026-10-08): the
    node queues the gaze on its own model lock and runs it when the model frees, so the
    caller only ever waits. A node whose /healthz does not answer in 2 s, or reports no
    queue, sorts last; it is still tried (2026-10-18: the check times out on a full
    upload link while the node is fine)."""
    model = _MODEL_FOR.get(gaze, gaze)
    scored: list[tuple[int, int, str]] = []
    for i, url in enumerate(urls):
        try:
            r = httpx.get(url + "/healthz", timeout=2.0)
            if r.status_code != 200:
                scored.append((1 << 31, i, url))
                continue
            body = r.json()
        except (httpx.HTTPError, ValueError):
            scored.append((1 << 31, i, url))           # did not answer in time: try it last
            continue
        if "queue" not in body:
            depth = 1 << 30                            # a v1.1 node reports no queue: try it last
        else:
            depth = int((body.get("queue") or {}).get(model, 0))
        scored.append((depth, i, url))
    scored.sort()
    return [u for _, _, u in scored]


def _auth(s: dict) -> tuple[str, str] | None:
    raw = str(s.get("api_auth") or "").strip()
    if not raw or ":" not in raw:
        return None
    u, p = raw.split(":", 1)
    return (u, p)


def forward(gaze: str, body: bytes, content_type: str) -> tuple[int, bytes, str] | None:
    """One gaze, byte for byte, on the first node that answers: ready nodes first, then
    nodes online on the tailnet whose health check last failed.

    The caller's whole request body (multipart, JSON, whatever the node's API takes) is
    relayed with its own content-type; the node's status, body and content-type come
    back untouched. Node selection is the same as `call`: round-robin start, least
    loaded; a node that cannot be reached, drops out mid-call, or answers 502/503/504 is
    marked down and the next is tried. A 4xx or a 500 is the node's answer about this
    image, returned as-is rather than replayed against the rest of the pool. None means
    no node could take it."""
    global _rr
    s = spec()
    if s is None:
        return None
    urls = ready_urls()
    with _guard:
        start = _rr % len(urls) if urls else 0
        _rr += 1
    order = _least_loaded(urls[start:] + urls[:start], gaze) if urls else []
    order += [u for u in online_urls() if u not in order]
    if not order:
        return None
    timeout = float(s.get("timeout_s", 300) or 300)
    auth = _auth(s)
    for url in order:
        try:
            r = watched_post(f"{url}/{gaze}", lambda: _url_alive(url), content=body,
                             headers={"content-type": content_type}, auth=auth,
                             timeout=httpx.Timeout(connect=10.0, read=timeout, write=120.0, pool=5.0))
        except httpx.HTTPError as e:
            _mark_down(url, f"{gaze}: {type(e).__name__}")
            print(f"  iris.percept: {url} {gaze} → {type(e).__name__}; trying next", file=sys.stderr)
            continue
        if r.status_code in (502, 503, 504):
            # the node's proxy is up but its app is not (or still loading): try the next
            _mark_down(url, f"{gaze}: HTTP {r.status_code}")
            print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code}; trying next", file=sys.stderr)
            continue
        # Everything else is the node's answer about THIS image, returned as it came: 200,
        # 422 (cannot be decoded: stop asking), 500 (the model failed on it: ask later).
        return r.status_code, r.content, r.headers.get("content-type", "application/json")
    return None


def call(gaze: str, *, image: bytes | None = None, filename: str = "image.png",
         data: dict | None = None) -> dict | None:
    """One gaze, on the first ready node that answers. Tries each candidate once,
    starting round-robin so two callers do not pile onto the same card. A node that
    cannot be reached, or says 5xx, is marked down until the next refresh. A 4xx is
    the request's fault, not the node's: the first one ends the attempt. Returns
    None when no node could."""
    global _rr
    s = spec()
    if s is None:
        return None
    urls = ready_urls()
    if not urls:
        return None
    with _guard:
        start = _rr % len(urls)
        _rr += 1
    order = urls[start:] + urls[:start]
    # Ask each candidate how deep its queue is for THIS model (one 2 s GET) and send
    # to the shortest; a busy node queues the gaze rather than refusing it.
    order = _least_loaded(order, gaze)
    if not order:
        return None
    timeout = float(s.get("timeout_s", 300) or 300)
    auth = _auth(s)
    files = {"image": (filename, image, "application/octet-stream")} if image is not None else None
    for url in order:
        try:
            r = httpx.post(f"{url}/{gaze}", data=data or {}, files=files, auth=auth,
                           timeout=httpx.Timeout(connect=10.0, read=timeout, write=120.0, pool=5.0))
        except httpx.HTTPError as e:
            _mark_down(url, f"{gaze}: {type(e).__name__}")
            print(f"  iris.percept: {url} {gaze} → {type(e).__name__}; trying next",
                  file=sys.stderr)
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                _mark_down(url, f"{gaze}: non-JSON 200")
                continue
        if r.status_code >= 500:
            _mark_down(url, f"{gaze}: HTTP {r.status_code}")
            print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code}; trying next",
                  file=sys.stderr)
            continue
        # 4xx: our request was wrong for every node; do not burn the rest of the pool
        print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code} {r.text[:120]}",
              file=sys.stderr)
        return None
    return None
