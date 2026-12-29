"""Tests for iris.vlm — Bonsai 2 27B chat completions: local llama-server, tag:vlm nodes, and Phala fallback."""
import json
import pytest


def _vlm_spec(**over):
    s = {
        "enabled": True,
        "tag": "tag:vlm",
        "port": 8000,
        "api_auth": "iris:secret",
        "timeout_s": 10,
        "refresh_s": 60,
        "max_in_flight": 2,
        "fallback_to_phala": True,
    }
    s.update(over)
    return s


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch):
    """Every test here decides its own backends: local is off unless a test turns it
    on, and a test that wants a Salad or Phala leg pins that itself."""
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: None)


class _MockResponse:
    def __init__(self, status_code: int, content: bytes, headers: dict | None = None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {"content-type": "application/json"}


def test_salad_vlm_forward_sends_exact_bytes_and_stamps_headers(monkeypatch):
    from iris import vlm
    import httpx

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec())
    monkeypatch.setattr(
        vlm,
        "_candidate_nodes",
        lambda slots: [(0, "salad-vlm-01", "http://10.64.0.50:8000")],
    )

    posted = []
    fake_reply = b'{"id":"chatcmpl-test","choices":[{"message":{"content":"A scenic forest"}}]}'

    def fake_post(url, **kw):
        posted.append((url, kw))
        return _MockResponse(200, fake_reply)

    monkeypatch.setattr(httpx, "post", fake_post)

    req_body = b'{"model":"qwen/qwen3.8-27b","messages":[{"role":"user","content":"look"}]}'
    status, content, ctype, hdrs = vlm.forward(req_body)

    assert status == 200
    assert content == fake_reply
    assert ctype == "application/json"
    assert hdrs == {}                                   # nothing added to the answer

    url, kw = posted[0]
    assert url == "http://10.64.0.50:8000/v1/chat/completions"
    assert kw["content"] == req_body
    assert "json" not in kw  # zero re-serialization
    assert kw["auth"] == ("iris", "secret")


def test_salad_vlm_falls_back_to_phala_when_fleet_dark(monkeypatch):
    from iris import vlm, phala

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(fallback_to_phala=True))
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda slots: [])
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})

    phala_reply = b'{"choices":[{"message":{"content":"Phala answer"}}]}'
    monkeypatch.setattr(phala, "forward", lambda body: (200, phala_reply, "application/json"))

    req_body = b'{"model":"qwen/qwen3.8-27b"}'
    status, content, ctype, hdrs = vlm.forward(req_body)

    assert status == 200
    assert content == phala_reply
    assert hdrs == {}


def test_salad_vlm_raises_when_no_backend_and_no_fallback(monkeypatch):
    from iris import vlm, phala

    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(fallback_to_phala=False))
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda slots: [])
    monkeypatch.setattr(vlm, "snapshot", lambda: {"ready": []})
    monkeypatch.setattr(phala, "spec", lambda: None)

    with pytest.raises(vlm.VLMUnavailableError) as exc_info:
        vlm.forward(b"{}")
    assert exc_info.value.reason == "backend_down"


def test_door_percept_vlm_returns_headers_and_status(monkeypatch):
    from iris import door, vlm
    from fastapi.testclient import TestClient

    test_bytes = b'{"model":"qwen/qwen3.8-27b","choices":[{"message":{"content":"Hello"}}]}'
    test_hdrs = {
    }

    monkeypatch.setattr(door, "_mlx_base", lambda: "http://127.0.0.1:9")
    monkeypatch.setattr(vlm, "forward", lambda body: (200, test_bytes, "application/json", test_hdrs))

    c = TestClient(door.app)
    r = c.post("/percept/vlm", content=b'{"prompt":"test"}', headers={"content-type": "application/json"})

    assert r.status_code == 200
    assert r.content == test_bytes
    assert not any(h.lower().startswith("x-iris") for h in r.headers)


def test_snapshot_lists_an_offline_node_without_crashing(monkeypatch):
    """A tag:vlm peer that is on the tailnet but offline must appear in the roster as
    online false, ready false — not raise. The roster is what /percept/health shows."""
    from iris import vlm
    monkeypatch.setattr(vlm, "_nodes", {})
    monkeypatch.setattr(vlm, "_nodes_at", 0.0)
    monkeypatch.setattr(vlm, "spec", lambda: {"enabled": True, "tag": "tag:vlm", "port": 8000, "bin": "x"})
    status = {"Peer": {"a": {"HostName": "salad-vlm-1", "TailscaleIPs": ["10.64.0.9"], "Online": False,
                             "Tags": ["tag:vlm"], "LastHandshake": "2000-01-01T00:00:00Z"}}}
    monkeypatch.setattr(vlm, "_status", lambda s: status)
    vlm.refresh(force=True)
    snap = vlm.snapshot()
    assert snap["nodes"]["salad-vlm-1"] == {"url": "http://10.64.0.9:8000", "online": False,
                                            "ready": False, "error": None, "in_flight": 0}
    assert snap["ready"] == []


def _local_spec(**over):
    d = {"enabled": True, "url": "http://127.0.0.1:7508", "max_in_flight": 1, "timeout_s": 5}
    d.update(over)
    return d


def test_local_mlx_is_tried_first_and_gets_the_exact_bytes(monkeypatch):
    import httpx
    from iris import vlm
    sent = {}

    class R:
        status_code = 200
        content = b'{"choices":[{"message":{"content":"a red circle"}}]}'
        headers = {"content-type": "application/json"}

    def fake_post(url, content=None, **kw):
        sent["url"], sent["body"], sent["auth"] = url, content, kw.get("auth")
        return R()

    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec())
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda slots: [(0, "salad-vlm-01", "http://10.64.0.50:8000")])
    monkeypatch.setattr(httpx, "post", fake_post)          # both idle: the Mac wins the tie
    body = b'{"model":"qwen/qwen3.8-27b","messages":[]}'
    status, content, ctype, hdrs = vlm.forward(body)
    assert status == 200 and content == R.content
    assert sent["url"] == "http://127.0.0.1:7508/v1/chat/completions"
    assert sent["body"] is body and sent["auth"] is None
    assert hdrs == {}


def test_local_mlx_not_running_falls_through_to_the_next_backend(monkeypatch):
    import httpx
    from iris import vlm, phala

    def refused(url, **kw):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: None)
    monkeypatch.setattr(httpx, "post", refused)
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    monkeypatch.setattr(phala, "forward", lambda body: (200, b'{"ok":1}', "application/json"))
    status, content, _, hdrs = vlm.forward(b"{}")
    assert status == 200 and hdrs == {}
    assert vlm.snapshot()["local"]["up"] is False


def test_busy_mac_sends_the_next_caption_to_the_least_busy_salad_node(monkeypatch):
    import httpx
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec(max_in_flight=4))
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2))
    monkeypatch.setitem(vlm._local, "in_flight", 4)                          # Mac 4/4
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda slots: [(1, "salad-vlm-01", "http://s1:8000")])   # Salad 1/2
    posted = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: posted.append(url) or _MockResponse(200, b"{}"))
    vlm.forward(b"{}")
    assert posted == ["http://s1:8000/v1/chat/completions"]


def _nodes_at(monkeypatch, **in_flight):
    from iris import vlm
    monkeypatch.setattr(vlm, "refresh", lambda force=False: None)
    monkeypatch.setattr(vlm, "_nodes", {n: {"url": f"http://{n}:8000", "online": True, "ready": True,
                                            "error": None} for n in in_flight})
    monkeypatch.setattr(vlm, "_inflight", dict(in_flight))


def test_everything_busy_queues_on_the_mac_never_503(monkeypatch):
    """A Salad node never gets more than its slots; past that the request queues on the
    Mac's own server (which cannot vanish), never a 503."""
    import httpx
    from iris import vlm, phala
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec(max_in_flight=4))
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2, fallback_to_phala=False))
    monkeypatch.setitem(vlm._local, "in_flight", 9)                          # Mac 9/4
    _nodes_at(monkeypatch, s1=2)                                             # Salad 2/2: full
    monkeypatch.setattr(phala, "spec", lambda: None)
    posted = []
    monkeypatch.setattr(httpx, "post", lambda url, **kw: posted.append(url) or _MockResponse(200, b"{}"))
    assert vlm.forward(b"{}")[0] == 200
    assert posted == ["http://127.0.0.1:7508/v1/chat/completions"]


def test_mac_down_and_salad_full_queues_on_salad_never_503(monkeypatch):
    import httpx
    from iris import vlm, phala
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec(max_in_flight=4))
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2, fallback_to_phala=False))
    _nodes_at(monkeypatch, s1=2)
    monkeypatch.setattr(phala, "spec", lambda: None)
    posted = []

    def post(url, **kw):
        posted.append(url)
        if "7508" in url:
            raise httpx.ConnectError("refused")
        return _MockResponse(200, b"{}")
    monkeypatch.setattr(httpx, "post", post)
    assert vlm.forward(b"{}")[0] == 200
    assert posted[-1] == "http://s1:8000/v1/chat/completions"


def test_node_502_is_retried_on_the_next_server_not_returned(monkeypatch):
    import httpx
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: None)
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2, fallback_to_phala=False))
    _nodes_at(monkeypatch, s1=0, s2=1)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _MockResponse(502 if "s1" in url else 200, b"{}"))
    assert vlm.forward(b"{}")[0] == 200
    assert vlm._nodes["s1"]["ready"] is False


def test_a_node_that_leaves_the_roster_mid_call_is_abandoned_at_once(monkeypatch):
    """Iris owns the timer: a Salad host that vanishes without a TCP reset must not hold
    the caller until a read timeout."""
    import threading, time, httpx
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: None)
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2, fallback_to_phala=False))
    _nodes_at(monkeypatch, s1=0, s2=1)
    never = threading.Event()

    def post(url, **kw):
        if "s1" in url:
            threading.Timer(0.2, lambda: vlm._nodes["s1"].update(online=False, ready=False)).start()
            never.wait(30)                                     # the vanished host: no answer, no reset
        return _MockResponse(200, b"ok")
    monkeypatch.setattr(httpx, "post", post)
    import iris.percept as percept
    real = percept.watched_post
    monkeypatch.setattr(vlm, "watched_post", lambda url, alive, **kw: real(url, alive, poll_s=0.05, **kw))
    t0 = time.time()
    assert vlm.forward(b"{}")[1] == b"ok"                       # answered by s2
    assert time.time() - t0 < 5
    never.set()

def test_vlm_local_builds_the_same_llama_server_line_as_salad():
    from iris import vlm_local

    s = {"host": "127.0.0.1", "port": 7508, "bin": "/opt/homebrew/bin/llama-server",
         "model": "/m/Qwen3.8-27B-UD-Q6_K.gguf", "mmproj": "/m/mmproj-F16.gguf",
         "ctx_size": 262144, "parallel": 1, "kv_type": "q8_0", "image_max_tokens": 1024,
         "temp": 0.6, "min_p": 0.05, "repeat_penalty": 1.05}
    a = vlm_local.argv(s)
    assert a[0] == "/opt/homebrew/bin/llama-server"
    assert a[a.index("--alias") + 1] == "prism-ml/ternary-bonsai-2-27b"   # default: the name every backend answers to
    assert a[a.index("--mmproj") + 1] == "/m/mmproj-F16.gguf"
    assert a[a.index("-c") + 1] == "262144" and a[a.index("-np") + 1] == "1"
    assert a[a.index("-ctk") + 1] == "q8_0" and a[a.index("-ctv") + 1] == "q8_0"
    assert a[a.index("--image-max-tokens") + 1] == "1024"
    assert "--jinja" in a and a[a.index("--temp") + 1] == "0.6"


def test_vlm_local_takes_bonsai_alias_and_reasoning_effort():
    from iris import vlm_local
    s = {"host": "127.0.0.1", "port": 7508, "bin": "/x/llama-prism/llama-server",
         "model": "/m/Ternary-Bonsai-2-27B-PQ2_0.gguf", "mmproj": "/m/mmproj.gguf",
         "ctx_size": 40960, "parallel": 4, "kv_type": "q8_0", "image_max_tokens": 1024,
         "temp": 0.6, "min_p": 0.05, "repeat_penalty": 1.05,
         "alias": "prism-ml/ternary-bonsai-2-27b", "reasoning_effort": "medium"}
    a = vlm_local.argv(s)
    assert a[a.index("--alias") + 1] == "prism-ml/ternary-bonsai-2-27b"
    assert a[a.index("--reasoning-effort") + 1] == "medium"
    assert "--reasoning-effort" not in vlm_local.argv(s | {"reasoning_effort": ""})   # only when settings() gives one



def test_a_refresh_during_a_call_does_not_lose_its_decrement(monkeypatch):
    """refresh() probes for seconds, then swaps in a new roster. A call that ends inside
    that window must still count as ended, or the node sticks at full and never gets work
    again."""
    import threading, httpx
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: None)
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2, fallback_to_phala=False))
    monkeypatch.setattr(vlm, "_nodes", {})
    monkeypatch.setattr(vlm, "_inflight", {}, raising=False)
    monkeypatch.setattr(vlm, "_nodes_at", 0.0)
    status = {"Peer": {"a": {"HostName": "salad-bonsai-1", "TailscaleIPs": ["10.64.0.9"], "Online": True,
                             "Tags": ["tag:vlm"], "LastHandshake": "2000-01-01T00:00:00Z"}}}
    monkeypatch.setattr(vlm, "_status", lambda s: status)
    monkeypatch.setattr(vlm, "_probe", lambda url: (True, None))
    real_refresh = vlm.refresh
    real_refresh(force=True)                                # node known and ready

    in_call, probing, call_ended = threading.Event(), threading.Event(), threading.Event()

    def post(url, **kw):
        in_call.set()
        probing.wait(5)                                     # end the call while a refresh probes
        return _MockResponse(200, b"{}")

    def slow_probe(url):
        probing.set()
        call_ended.wait(5)
        return True, None

    monkeypatch.setattr(vlm, "refresh", lambda force=False: None)   # the call's own refreshes: none
    monkeypatch.setattr(vlm, "watched_post", lambda url, alive, **kw: httpx.post(url, **kw))
    monkeypatch.setattr(httpx, "post", post)
    t = threading.Thread(target=lambda: (vlm.forward(b"{}"), call_ended.set()))
    t.start()
    in_call.wait(5)                                         # count is now 1
    monkeypatch.setattr(vlm, "_probe", slow_probe)
    real_refresh(force=True)                                # copies, probes (call ends), swaps
    t.join(5)
    assert vlm.snapshot()["nodes"]["salad-bonsai-1"]["in_flight"] == 0


def test_local_servers_name_the_config_key_when_a_path_is_unset(monkeypatch):
    """The shipped default has no llama-server binary, model folder or adapter folder:
    those live somewhere different on every machine. Enabling the feature without them
    must name the key to set, not look for files at a made-up path."""
    from iris import config, vlm_jev, vlm_local
    assert vlm_local.settings()["bin"] == "" and vlm_local.settings()["model"] == ""
    assert "vlm.local.bin" in vlm_local.config_error()
    assert "vlm.jev.dir" in vlm_jev.config_error()
    with pytest.raises(SystemExit):
        vlm_local.main()
    real = config.get

    def fake(*keys, default=None):
        if keys == ("vlm", "local"):
            return {"enabled": True, "bin": "/opt/x/llama-server", "model_dir": "/models/b"}
        if keys == ("vlm", "jev"):
            return {"enabled": True, "dir": "/models/jev"}
        return real(*keys, default=default)
    monkeypatch.setattr(config, "get", fake)
    assert vlm_local.config_error() is None and vlm_jev.config_error() is None
    assert vlm_local.settings()["model"].startswith("/models/b/")
    assert vlm_jev.settings()["adapter"] == "/models/jev/adapter/adapter.gguf"


def test_one_version_everywhere():
    import iris
    from iris import door, server
    assert iris.__version__ == "0.3.0"
    assert door.app.version == iris.__version__
    assert server.app.version == iris.__version__


def test_a_node_never_holds_more_than_its_slots_under_concurrent_callers(monkeypatch):
    """The slot check and the increment are one step. Sixteen callers that all saw the
    node with a free slot must not all land on it: at most max_in_flight run there."""
    import threading
    from iris import vlm
    monkeypatch.setattr(vlm, "_inflight", {})
    monkeypatch.setattr(vlm, "_node_alive", lambda name: True)
    gate, lock = threading.Event(), threading.Lock()
    running, peak, results = [0], [0], []

    class R:
        status_code, content, headers = 200, b"{}", {}

    def slow_post(url, alive, **kw):
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        gate.wait(5)
        with lock:
            running[0] -= 1
        return R()
    monkeypatch.setattr(vlm, "watched_post", slow_post)

    def call():
        results.append(vlm._try_nodes([("n1", "http://n1:8000")], b"{}", None, 5.0, slots=2))
    threads = [threading.Thread(target=call) for _ in range(16)]
    for t in threads:
        t.start()
    for _ in range(200):                                    # until the 14 refused have returned
        if len(results) >= 14:
            break
        threading.Event().wait(0.01)
    assert vlm._inflight["n1"] == 2
    gate.set()
    for t in threads:
        t.join(5)
    assert peak[0] == 2
    assert sum(r is not None for r in results) == 2 and len(results) == 16
    assert vlm._inflight["n1"] == 0
    # with no limit (the local server is down), a full node still takes the call
    monkeypatch.setitem(vlm._inflight, "n1", 2)
    gate.set()
    assert vlm._try_nodes([("n1", "http://n1:8000")], b"{}", None, 5.0, slots=None) is not None


def test_overflow_past_a_full_node_still_goes_to_the_local_server(monkeypatch):
    """A node listed as free whose last slot is taken before this call reserves it is
    skipped, and the caption goes on to the next backend in order: the local server."""
    import httpx
    from iris import vlm
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec(max_in_flight=4))
    monkeypatch.setattr(vlm, "spec", lambda: _vlm_spec(max_in_flight=2))
    monkeypatch.setitem(vlm._local, "in_flight", 4)          # local is the fuller one: node first
    monkeypatch.setattr(vlm, "_candidate_nodes", lambda slots: [(1, "n1", "http://n1:8000")])
    monkeypatch.setattr(vlm, "_inflight", {"n1": 2})         # ...but its slots filled meanwhile
    monkeypatch.setattr(vlm, "watched_post", lambda *a, **k: pytest.fail("the full node was used"))
    posted = []

    class R:
        status_code, content, headers = 200, b'{"from":"local"}', {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: posted.append(url) or R())
    status, content, _, _ = vlm.forward(b"{}")
    assert content == b'{"from":"local"}' and posted == ["http://127.0.0.1:7508/v1/chat/completions"]
    assert vlm._inflight["n1"] == 2


def test_local_read_timeout_comes_from_config(monkeypatch):
    import httpx
    from iris import vlm
    seen = []

    class R:
        status_code, content, headers = 200, b"{}", {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: seen.append(kw["timeout"]) or R())
    assert vlm._try_local(_local_spec(timeout_s=45), b"{}") is not None
    assert seen[-1].read == 45 and seen[-1].connect == 1.0
    assert vlm._try_local(_local_spec(timeout_s=0), b"{}") is not None
    assert seen[-1].read is None                             # 0 = wait without limit
    from iris import config
    assert config.get("vlm", "local", "timeout_s") == 300    # the shipped value


def test_a_local_read_timeout_moves_on_to_the_next_backend(monkeypatch):
    import httpx
    from iris import vlm, phala
    monkeypatch.setattr(vlm, "local_spec", lambda: _local_spec())
    monkeypatch.setattr(vlm, "spec", lambda: None)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: (_ for _ in ()).throw(httpx.ReadTimeout("t")))
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    monkeypatch.setattr(phala, "forward", lambda body: (200, b'{"ok":1}', "application/json"))
    assert vlm.forward(b"{}")[1] == b'{"ok":1}'
    assert vlm._local["in_flight"] == 0


@pytest.mark.parametrize("modname", ["vlm", "percept"])
def test_concurrent_callers_share_one_refresh(monkeypatch, modname):
    """A stale roster with many callers: one thread reads the tailnet, the rest use the
    list as it stands and return at once."""
    import importlib
    import threading
    mod = importlib.import_module(f"iris.{modname}")
    monkeypatch.setattr(mod, "_nodes", {})
    monkeypatch.setattr(mod, "_nodes_at", 0.0)
    monkeypatch.setattr(mod, "spec", lambda: {"enabled": True, "tag": "tag:x", "port": 8000, "refresh_s": 20})
    calls, started, release = [], threading.Event(), threading.Event()

    def slow_status(s):
        calls.append(1)
        started.set()
        release.wait(5)
        return {"Peer": {}}
    monkeypatch.setattr(mod, "_status", slow_status)
    first = threading.Thread(target=mod.refresh)
    first.start()
    assert started.wait(5)
    others = [threading.Thread(target=mod.refresh) for _ in range(20)]
    for t in others:
        t.start()
    for t in others:
        t.join(2)
        assert not t.is_alive()                              # none of them waited on the tailnet
    release.set()
    first.join(5)
    assert len(calls) == 1
    mod.refresh()                                            # fresh now: no second read
    assert len(calls) == 1


def test_percept_vlm_runs_on_its_own_threads(monkeypatch):
    """/percept/vlm must not use the loop's default thread pool, which the nodes-mode
    /percept/* routes share: a slow caption server would stall them."""
    import threading
    from fastapi.testclient import TestClient
    from iris import door, vlm
    monkeypatch.setattr(door, "_vlm_pool", None)
    names = []
    monkeypatch.setattr(vlm, "forward", lambda body: (
        names.append(threading.current_thread().name) or (200, b"{}", "application/json", {})))
    r = TestClient(door.app).post("/percept/vlm", content=b"{}")
    assert r.status_code == 200
    assert names and names[0].startswith("iris-vlm")


def test_static_nodes_join_the_roster_and_stay_out_of_the_healer(monkeypatch):
    from iris import vlm
    monkeypatch.setattr(vlm, "_status", lambda s: {})
    monkeypatch.setattr(vlm.percept, "parse_peers", lambda status, tag, port: {})
    monkeypatch.setattr(vlm, "_probe", lambda url: (url == "http://10.0.0.5:8000", None))
    seen = []
    monkeypatch.setattr(vlm._healer, "observe", lambda salad, found: seen.append(dict(found)))
    vlm._refresh({"static_nodes": {"gpu-box": "http://10.0.0.5:8000/", "other": "http://10.0.0.6:8000"}})
    snap = vlm.snapshot()
    assert snap["ready"] == ["gpu-box"]
    assert snap["nodes"]["gpu-box"]["url"] == "http://10.0.0.5:8000"
    assert seen == [{}]
