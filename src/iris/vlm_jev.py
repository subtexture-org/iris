"""vlm_jev — calibrated yes/no, 0–5 and multiple-choice answers about images, on the Mac.

Bonsai-JEV (dakebakery/Bonsai-JEV, Apache 2.0) is a LoRA adapter plus a decision head for
the same Ternary Bonsai 2 27B the caption server runs. One forward pass returns calibrated
probabilities over the options; no text is generated. Two processes:

    .venv/bin/python -m iris.vlm_jev llama   # PrismML llama-server, adapter loaded, on vlm.jev.llama_port (1221)
    .venv/bin/python -m iris.vlm_jev         # this wrapper, POST /v1/decide, on vlm.jev.url (1222)

The llama-server is a second one beside the caption server (vlm_local, port 1219), not an
add-on to it (goodlux, 2026-11-07): it maps the SAME model and mmproj files, so macOS keeps
one copy of the weights for both and this one costs ~2 GB (measured 2026-11-07: 1.9 GB
footprint after image decisions, swap unchanged). Decisions never wait for a caption slot,
and the caption server never mixes adapter and non-adapter requests in one batch. Both
share the GPU, so a caption running beside a decision slows for those ~11 s.

The door relays POST /percept/vlm-jev here verbatim.

    POST /v1/decide  {"kind": "noul" | "score" | "choice",
                      "state": str | [str | {"image": "data:image/...;base64,..."}],
                      "question": str, "options": [str] (choice only, 2–16)}
                  →  {"kind", "options", "probabilities", "choice_index", "choice",
                      "elapsed_seconds", "n_prompt_tokens", "n_cached", "model", "protocol"}

`noul` is yes/no with options ["false", "true"]; `score` is 0–5. Request and answer shape are
JEV's serve_decide.py, so JEV clients work unchanged. Images come ONLY as data: URLs — the
upstream wrapper also reads file paths and fetches web addresses, which would let any caller
read files on this Mac or make it fetch URLs; both are refused here (400).

The decision logic below (prompt template, verbalizer ids, head bias, per-kind temperature)
is adapted from Bonsai-JEV's decide_server.py, Copyright 2026 the Bonsai-JEV authors,
Apache License 2.0; its NOTICE lives beside the weights in vlm.jev.dir.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from urllib.parse import urlparse

from pydantic import BaseModel

from . import config

DEFAULT_URL = "http://127.0.0.1:1222"
DEFAULT_LLAMA_PORT = 1221
LETTERS = "ABCDEFGHIJKLMNOP"
MODEL_NAME = "dakebakery/Bonsai-JEV"


class Decide(BaseModel):
    kind: str
    state: str | dict | list
    question: str
    options: list[str] | None = None
    debug: bool = False


def settings() -> dict:
    from . import vlm_local
    s = dict(config.get("vlm", "jev", default=None) or {})
    base = vlm_local.settings()                       # same bin, model and mmproj files as captions
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    d = str(s.get("dir") or "").strip()               # no default: see config_error()
    d = os.path.expanduser(d) if d else ""
    return {
        "enabled": bool(s.get("enabled")),
        "host": u.hostname or "127.0.0.1",
        "port": int(u.port or 1222),
        "llama_port": int(s.get("llama_port") or DEFAULT_LLAMA_PORT),
        "bin": base["bin"], "model": base["model"], "mmproj": base["mmproj"],
        "image_max_tokens": base["image_max_tokens"],
        "adapter": os.path.join(d, str(s.get("adapter_file") or "adapter/adapter.gguf")) if d else "",
        "decision": os.path.join(d, str(s.get("decision_file") or "decision.json")) if d else "",
        "ctx_size": int(s.get("ctx_size") or 4096),
        "parallel": int(s.get("parallel") or 1),
    }


def llama_argv(s: dict) -> list[str]:
    """The adapter is loaded but starts at scale 0 here; the wrapper sets scale 0 globally
    at boot (the fork ignores --lora-init-without-apply alone) and switches it on per
    decision request."""
    return [
        s["bin"], "-m", s["model"], "--mmproj", s["mmproj"],
        "--lora", s["adapter"], "--lora-init-without-apply",
        "--host", "127.0.0.1", "--port", str(s["llama_port"]),
        "-ngl", "99", "-c", str(s["ctx_size"]), "-np", str(s["parallel"]),
        "--image-max-tokens", str(s["image_max_tokens"]),
        "--cache-reuse", "256", "--metrics",
    ]


# ── the wrapper ──────────────────────────────────────────────────────────────────
def _app(s: dict):
    import httpx
    from fastapi import FastAPI, HTTPException

    llama = f"http://127.0.0.1:{s['llama_port']}"
    dec = json.load(open(s["decision"]))
    ids_all = dec["verbalizer_ids"]
    ranges = {k: tuple(v) for k, v in dec["ranges"].items()}
    bias = dec.get("head_bias", [0.0] * len(ids_all))
    temps = dec.get("per_kind_temperature", {})
    lora_on = {"lora": [{"id": 0, "scale": 1.0}]}
    http = httpx.Client(timeout=600)
    app = FastAPI(title="vlm-jev", description="calibrated decisions from Bonsai-JEV")

    def _adapter_off() -> None:
        r = http.post(f"{llama}/lora-adapters", json=[{"id": 0, "scale": 0}], timeout=10)
        r.raise_for_status()

    def _marker() -> str:
        # Per request, not cached: the fork picks a new media marker each time it starts,
        # and a marker from before a llama-server restart fails to tokenize.
        return http.get(f"{llama}/props", timeout=10).json().get("media_marker", "<__media__>")

    @app.on_event("startup")
    def _boot():
        for _ in range(120):                          # llama-server may still be loading
            try:
                _adapter_off()
                print("iris.vlm_jev: adapter loaded, global scale 0", file=sys.stderr)
                return
            except Exception:                         # noqa: BLE001
                time.sleep(2)
        print("iris.vlm_jev: llama-server never answered /lora-adapters", file=sys.stderr)

    @app.get("/health")
    def health():
        try:
            ok = http.get(f"{llama}/health", timeout=5).status_code == 200
        except Exception:                             # noqa: BLE001
            ok = False
        return {"ok": ok, "role": "vlm-jev", "model": MODEL_NAME}

    @app.post("/v1/decide")
    def decide(req: Decide):
        # Every 5xx is written to the log with its reason (2026-11-25): a 500 in spacegoat's
        # 1,734-call run left no trace here, and its cause could only be found later in
        # llama-server's own lines. 4xx are the caller's mistake and are not logged.
        try:
            return _decide(req)
        except HTTPException as e:
            if e.status_code >= 500:
                print(f"iris.vlm_jev: {e.status_code} kind={req.kind!r}: {e.detail}", file=sys.stderr)
            raise

    def _decide(req: Decide):
        t0 = time.time()
        if req.kind not in ranges:
            raise HTTPException(400, f"kind must be one of {list(ranges)}")
        options = {"noul": ["false", "true"], "score": [str(i) for i in range(6)]}.get(req.kind, req.options)
        if not options or (req.kind == "choice" and not 2 <= len(options) <= 16):
            raise HTTPException(400, "choice needs 2-16 options")
        lo, _ = ranges[req.kind]
        ids = ids_all[lo:lo + len(options)]
        try:
            marker = _marker()
        except Exception as e:                        # noqa: BLE001
            raise HTTPException(503, f"llama-server unreachable ({type(e).__name__})")
        images, text = [], ""
        for p in (req.state if isinstance(req.state, list) else [req.state]):
            if isinstance(p, dict) and "image" in p:
                src = str(p["image"])
                if not src.startswith("data:") or "," not in src:
                    raise HTTPException(400, "images must be data: URLs (no file paths, no web addresses)")
                images.append(src.split(",", 1)[1])
                text += marker
            else:
                text += p if isinstance(p, str) else json.dumps(p, ensure_ascii=False)
        lines = options if req.kind != "choice" else [f"{LETTERS[i]}) {o}" for i, o in enumerate(options)]
        prompt = (f"[kind] {req.kind}\n[state] {text}\n[question] {req.question}\n[options]\n"
                  + "\n".join(lines) + "\n[decision]:")
        # The answer is the option log-probabilities, read from the raw logits BEFORE any
        # sampling (post_sampling_probs false). The one token llama-server must still emit
        # is thrown away, so it is picked greedily, not at random. 2026-11-25 (goodlux's go):
        # until then it was sampled at temperature 1 with no top-k, and about 1 call in 850
        # drew a partial UTF-8 byte ("unparsed Content-only output: �" in the log);
        # llama-server then rejected the whole reply with a 500. Checked on the live server
        # on 4 real prompts (score, choice, noul): option log-probabilities identical to the
        # last digit, sampled or greedy. Results do not change; only those 500s stop.
        body = {"prompt": {"prompt_string": prompt, "multimodal_data": images} if images else prompt,
                "n_predict": 1, "n_probs": 1000, "post_sampling_probs": False, "cache_prompt": True,
                **lora_on, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "samplers": ["top_k"]}
        j: dict = {}
        for _ in range(2):    # upstream saw, rarely, a 200 without probabilities; one retry
            try:
                r = http.post(f"{llama}/completion", json=body)
            except Exception as e:                    # noqa: BLE001
                raise HTTPException(503, f"llama-server unreachable ({type(e).__name__})")
            if r.status_code >= 400:
                raise HTTPException(400 if r.status_code < 500 else 500,
                                    f"llama-server {r.status_code}: {r.text[:300]}")
            j = r.json()
            if j.get("completion_probabilities"):
                break
        else:
            raise HTTPException(500, f"llama-server returned no probabilities: {str(j)[:300]}")
        top = {t["id"]: t["logprob"] for t in j["completion_probabilities"][0]["top_logprobs"]
               if t.get("logprob") is not None}
        if not top:
            raise HTTPException(500, "llama-server returned empty logprobs")
        floor = min(top.values()) - 1.0               # an option outside the top-N is below the N-th
        z = [top.get(t, floor) + bias[lo + i] for i, t in enumerate(ids)]
        T = temps.get(req.kind, 1.0)
        m = max(z)
        e = [math.exp((v - m) / T) for v in z]
        probs = [v / sum(e) for v in e]
        ci = max(range(len(probs)), key=lambda i: probs[i])
        tm = j.get("timings", {})
        out = {"kind": req.kind, "options": options, "probabilities": probs, "choice_index": ci,
               "choice": options[ci], "elapsed_seconds": round(time.time() - t0, 4),
               "n_prompt_tokens": tm.get("prompt_n"), "n_cached": tm.get("cache_n"),
               "model": MODEL_NAME, "protocol": "jev27-bare-v1"}
        if req.debug:
            out["debug"] = {"logprobs": [top.get(t) for t in ids], "bias": bias[lo:lo + len(ids)],
                            "temperature": T, "missing_from_topn": [t for t in ids if t not in top],
                            "timings": tm}
        return out

    return app


def config_error(s: dict | None = None) -> str | None:
    """Why Bonsai-JEV cannot start from this config, naming the key to set; None when
    every required key is set."""
    from . import vlm_local
    s = settings() if s is None else s
    if not s["decision"]:
        return ("vlm.jev.dir is not set: point it at the folder holding the Bonsai-JEV "
                "adapter (adapter/adapter.gguf) and decision.json")
    return vlm_local.config_error()                   # it runs the caption server's binary and weights


def main(argv: list[str]) -> None:
    s = settings()
    err = config_error(s)
    if err:
        print(f"iris.vlm_jev: FATAL: {err}", file=sys.stderr)
        raise SystemExit(1)
    need = ("bin", "model", "mmproj", "adapter") if argv[:1] == ["llama"] else ("decision",)
    for k in need:
        if not os.path.exists(s[k]):
            print(f"iris.vlm_jev: FATAL: {k} not found at {s[k]}", file=sys.stderr)
            raise SystemExit(1)
    if argv[:1] == ["llama"]:
        cmd = llama_argv(s)
        print(f"iris.vlm_jev: llama-server {os.path.basename(s['model'])} + "
              f"{os.path.basename(s['adapter'])} on :{s['llama_port']}", file=sys.stderr)
        os.execv(cmd[0], cmd)
    import uvicorn
    print(f"iris.vlm_jev: /v1/decide on http://{s['host']}:{s['port']} → llama-server "
          f":{s['llama_port']}", file=sys.stderr)
    uvicorn.run(_app(s), host=s["host"], port=s["port"], log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
