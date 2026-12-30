"""percept — the door's relay to the tailnet perception nodes (deploy/salad-percept).

A node serves /segment, /embed, /pose and /depth on a cheap CUDA card. The door's
/percept/* routes, and only those, come here:

    percept.forward("segment", body, content_type)  → (status, content, ctype) | None

`forward` is the one a caller reaches: the request's bytes go to the node exactly as
they arrived and the node's bytes come back exactly as they were sent, status included.
Nothing is parsed, defaulted or renamed in either direction, so a caller talks to the
node's own API whether or not this door is in the path.

Nothing is refused for being busy: a gaze goes to the node with the shortest queue for its model
and waits there. None means no node could take it — none ready, or every ready node
failed. The door then runs the gaze on irisd's own model if this machine has one for
it, and answers 503 backend_down if it does not. The nodes are looked for the whole
time percept is enabled; nothing has to be set for a node that comes up to be used.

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
      api_auth_file: percept-api-auth  # holds user:pass, the node group's PERCEPT_API_AUTH
      timeout_s: 300                 # backstop only; a lost node is caught by its health check
      refresh_s: 20                  # how stale the node list may be
      embed8b_prefix: "embed8b-"     # hostnames with this prefix are 8B-embedder nodes

Nodes come in two kinds, told apart by hostname: a full percept node, and a node that
serves only Qwen3-VL-Embedding-8B (deploy/salad-percept with PERCEPT_MODELS=embed and
TS_HOST_PREFIX=embed8b). Both carry the percept tag. percept gazes go to percept nodes
only; forward(..., kind="embed8b") reaches the 8B nodes.
"""
from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import httpx

from . import config, paths, secrets
from .salad_heal import Healer

_guard = threading.Lock()
_refresh_lock = threading.Lock()     # held by the one thread re-reading the tailnet
_healer = Healer("percept")          # reallocates a Salad node that stays bad
_nodes: dict[str, dict] = {}          # name → {"url", "online", "ready", "error"}
_nodes_at = 0.0
_rr = 0                               # round-robin cursor across ready nodes
_inflight: dict[str, int] = {}        # url → calls this door has open on it now
# A Salad node's nginx refuses bodies over 64 MB (client_max_body_size in its image).
SALAD_MAX_BODY = 64 * 1024 * 1024
_MAX_STALENESS_S = 180.0


def spec() -> dict | None:
    """The percept settings, or None when percept.enabled is false."""
    s = config.get("percept", default=None)
    return s if isinstance(s, dict) and s.get("enabled") else None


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
    s = spec()
    if s is None:
        return
    if not force and not _stale(s):
        return
    # One refresh at a time. A refresh runs `tailscale status` and probes every node,
    # which takes seconds; every request thread and every in-flight call's liveness
    # poll arrives here while it runs. They use the list as it stands. Only a forced
    # refresh waits for its turn.
    if not _refresh_lock.acquire(blocking=force):
        return
    try:
        if force or _stale(s):                    # another thread may have just finished one
            _refresh(s)
    finally:
        _refresh_lock.release()


def _stale(s: dict) -> bool:
    with _guard:
        age = time.time() - _nodes_at
    return age >= float(s.get("refresh_s", 20) or 20)


# A node named for one gaze (depth-..., pose-..., segment-...) runs only that model, such
# as a small CPU server on the local network. It is tried before the shared nodes.
GAZE_KINDS = ("depth", "pose", "segment")


def kind_of(name: str, s: dict) -> str:
    """"embed8b" for a node whose hostname carries the 8B-embedder prefix, the gaze for a
    node named for one gaze (GAZE_KINDS), else "percept"."""
    prefix = str(s.get("embed8b_prefix") or "embed8b-")
    if name.startswith(prefix):
        return "embed8b"
    return next((g for g in GAZE_KINDS if name.startswith(g + "-")), "percept")


def static_nodes(s: dict) -> dict[str, dict]:
    """Nodes at fixed addresses, from static_nodes ({name: url}): servers that are not
    Salad nodes and carry no tailnet tag, such as a GPU box on the local network. A name
    gives the kind the same way a hostname does (embed8b-... is an 8B node). Probed and
    used like discovered nodes; the healer never sees them."""
    nodes = s.get("static_nodes") or {}
    if not isinstance(nodes, dict):
        return {}
    return {str(n): {"url": str(u).rstrip("/"), "online": True, "ready": False, "error": None,
                     "static": True}
            for n, u in nodes.items() if u}


def _refresh(s: dict) -> None:
    global _nodes, _nodes_at
    try:
        found = parse_peers(_status(s), tag=str(s.get("tag") or "tag:percept"),
                            port=int(s.get("port", 8000) or 8000))
        found.update(static_nodes(s))
        for name, node in found.items():
            node["kind"] = kind_of(name, s)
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
    # the healer reallocates nodes of the percept group only; 8B nodes live in their own group
    _healer.observe(s.get("salad"), {n: p for n, p in found.items()
                                     if p["kind"] == "percept" and not p.get("static")})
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

    Iris owns the timer, not the caller: a Salad host can vanish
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
    not a passing /healthz: a busy node can miss its health check while it works on
    this very call, and abandoning the call would throw that work away. A failed health
    check only keeps new calls off the node."""
    refresh()
    with _guard:
        return any(p["url"] == url and p["online"] for p in _nodes.values())


def _static_urls() -> set[str]:
    with _guard:
        return {p["url"] for p in _nodes.values() if p.get("static")}


def ready_urls(kind: str = "percept") -> list[str]:
    refresh()
    with _guard:
        return [p["url"] for p in _nodes.values() if p["ready"] and p.get("kind", "percept") == kind]


def online_urls(kind: str = "percept") -> list[str]:
    """Nodes online on the tailnet whose last health check failed. Tried after the ready
    ones, never refused outright: when the upload link is saturated with images, a 2-3 s
    health check to a working node can time out in waves while the node itself is up.
    The call itself finds out."""
    refresh()
    with _guard:
        return [p["url"] for p in _nodes.values()
                if p["online"] and not p["ready"] and p.get("kind", "percept") == kind]


PREFER = ("nodes", "local")


def prefer(gaze: str) -> tuple[str, str, str | None]:
    """(side, source, changedAt): which side takes `gaze` first. The side is "nodes"
    or "local"; the source is "control", "own file" or "default"."""
    from . import config
    by_control = config.control_values().get(f"percept.prefer.{gaze}")
    if by_control is not None and by_control["value"] in PREFER:
        return by_control["value"], "control", by_control.get("changedAt")
    value = config.get("percept", "prefer", gaze)
    _, own = config.own_file()
    mine = ((own.get("percept") or {}).get("prefer") or {}) if isinstance(own, dict) else {}
    return (value if value in PREFER else "nodes"), ("own file" if gaze in mine else "default"), None


def snapshot() -> dict:
    """For /health: what percept believes right now, without a refresh."""
    with _guard:
        return {"enabled": spec() is not None,
                "ready": sorted(n for n, p in _nodes.items()
                                if p["ready"] and p.get("kind", "percept") == "percept"),
                "embed8bReady": sorted(n for n, p in _nodes.items()
                                       if p["ready"] and p.get("kind") == "embed8b"),
                "nodes": {n: {k: p.get(k, "percept") if k == "kind" else p[k]
                              for k in ("url", "online", "ready", "error", "kind")}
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
    round-robin order). Nothing is left out for being busy: the node queues the gaze on
    its own model lock and runs it when the model frees, so the caller only ever waits.
    A node whose /healthz does not answer in 2 s, or reports no queue, sorts last and
    is still tried (a check can time out on a full upload link while the node is fine)."""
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
        # The node's queue counts only calls whose body has arrived; a call still
        # uploading over a slow link is invisible there, so add this door's own open calls.
        with _guard:
            depth += _inflight.get(url, 0)
        scored.append((depth, i, url))
    scored.sort()
    return [u for _, _, u in scored]


def _auth(s: dict, roster: str = "percept") -> tuple[str, str] | None:
    """The user:pass the nodes of one roster ("percept" or "vlm") expect, as a pair.

    Read from the file <roster>.api_auth_file (default <config>/secrets/<roster>-api-auth),
    then $PERCEPT_API_AUTH / $VLM_API_AUTH, then the older inline `api_auth` key in the
    config file, which still works and prints one line asking for it to be moved."""
    raw = secrets.read(s.get("api_auth_file"), default_name=f"{roster}-api-auth",
                       env=f"{roster.upper()}_API_AUTH", what=f"the {roster} node password")
    if not raw:
        raw = str(s.get("api_auth") or "").strip()
        if raw:
            secrets._say_once(f"inline:{roster}",
                              f"{roster}.api_auth is written in the config file; put the user:pass "
                              f"in {paths.secret_file(roster + '-api-auth')} (mode 600) instead")
    if not raw or ":" not in raw:
        return None
    u, p = raw.split(":", 1)
    return (u, p)


def forward(gaze: str, body: bytes, content_type: str,
            kind: str = "percept") -> tuple[int, bytes, str] | None:
    """One gaze, byte for byte, on the first node that answers: ready nodes first, then
    nodes online on the tailnet whose health check last failed.

    The caller's whole request body (multipart, JSON, whatever the node's API takes) is
    relayed with its own content-type; the node's status, body and content-type come
    back untouched. Node selection: round-robin start, least loaded; a node that cannot be reached, drops out mid-call, or answers 502/503/504 is
    marked down and the next is tried. A 4xx or a 500 is the node's answer about this
    image, returned as-is rather than replayed against the rest of the pool. None means
    no node could take it."""
    global _rr
    s = spec()
    if s is None:
        return None
    urls = ready_urls(kind)
    with _guard:
        start = _rr % len(urls) if urls else 0
        _rr += 1
    order = _least_loaded(urls[start:] + urls[:start], gaze) if urls else []
    order += [u for u in online_urls(kind) if u not in order]
    if len(body) > SALAD_MAX_BODY:
        # too big for a Salad node's proxy: only fixed-address nodes can take it
        fixed = _static_urls()
        order = [u for u in order if u in fixed]
    if not order:
        return None
    timeout = float(s.get("timeout_s", 300) or 300)
    auth = _auth(s)
    for url in order:
        with _guard:
            _inflight[url] = _inflight.get(url, 0) + 1
        try:
            r = watched_post(f"{url}/{gaze}", lambda: _url_alive(url), content=body,
                             headers={"content-type": content_type}, auth=auth,
                             timeout=httpx.Timeout(connect=10.0, read=timeout, write=120.0, pool=5.0))
        except httpx.HTTPError as e:
            _mark_down(url, f"{gaze}: {type(e).__name__}")
            print(f"  iris.percept: {url} {gaze} → {type(e).__name__}; trying next", file=sys.stderr)
            continue
        finally:
            with _guard:
                _inflight[url] = max(0, _inflight.get(url, 1) - 1)
        if r.status_code in (502, 503, 504):
            # the node's proxy is up but its app is not (or still loading): try the next
            _mark_down(url, f"{gaze}: HTTP {r.status_code}")
            print(f"  iris.percept: {url} {gaze} → HTTP {r.status_code}; trying next", file=sys.stderr)
            continue
        # Everything else is the node's answer about THIS image, returned as it came: 200,
        # 422 (cannot be decoded: stop asking), 500 (the model failed on it: ask later).
        return r.status_code, r.content, r.headers.get("content-type", "application/json")
    return None

