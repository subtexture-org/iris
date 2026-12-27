"""text_steer — a pure-text causal LLM whose hidden states can be read and rotated.

A study sidecar, off unless enabled: it loads one MLX text model (default
mlx-community/gemma-3-12b-it-8bit, a family apart from the Qwen models elsewhere in Iris) and offers two calls. One reads the model's hidden states
at chosen layers, so a caller can calibrate a direction in that space. The other writes
text while turning the hidden states at those layers a little toward a given direction,
so the same prompt can be written plainly and steered. A process of its own; the door
relays POST /percept/text-encode and /percept/text-generate-steered here.

    .venv/bin/python -m iris.text_steer      # on text_steer.url (7513)

    POST /text-encode  {"prompts": [...], "taps": [24, 27, 30, 33], "pool": "mean"}
                    →  {"tapLayers": {"24": 24, ...}, "vectorsByTap": {"24": [b64, ...], ...},
                        "dim", "n", "model", ...}
    POST /text-generate-steered
                       {"prompt", "system" (optional), "maxTokens" (default 180),
                        "eta" (default 0), "vectorMapJson" ("{\"24\": b64, ...}" or empty)}
                    →  {"text", "model", "eta", "taps", "tokens", ...}
    GET  /health    →  {"ok", "role": "text_steer", "model", "loaded", "error", "layers", "dim"}

Taps are 0-indexed decoder layers; a tap reads or turns that layer's output. Vectors
travel as little-endian float16, base64: the same encoding punctum_steer.py uses.

/text-encode feeds each prompt as plain text (no chat template), averages the tap's
output over the prompt's tokens and L2-normalises it.

/text-generate-steered writes with the chat template, thinking off, and greedy decoding
(temperature 0), so a prompt always gives the same text. At every tapped layer each
token's hidden state h is turned toward the unit vector v with punctum_steer.py's
norm-preserving rule:

    h_hat = h / |h|;  t = v - (h_hat . v) h_hat;  h' = |h| * norm(h_hat + a t)

with a = eta / (number of taps), so several taps add up to eta rather than multiplying
it. eta 0 or no vectors writes the plain text.
"""
from __future__ import annotations

import base64
import json
import sys
import threading

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import vecserver

SECTION = "text_steer"
DEFAULT_URL = "http://127.0.0.1:7513"
DEFAULT_MODEL = "mlx-community/gemma-3-12b-it-8bit"
MAX_PROMPTS = 64
MAX_TOKENS_CAP = 1024


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {"cache_limit_gb": float(s.get("cache_limit_gb") or 2)}


def encode_f16le_b64(vec) -> str:
    return base64.b64encode(np.asarray(vec, dtype="<f2").tobytes()).decode("ascii")


def decode_f16le_b64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64.strip())
    if not raw or len(raw) % 2:
        raise vecserver.BadInput(f"invalid f16le byte length: {len(raw)}")
    arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise vecserver.BadInput("non-finite value in a steering vector")
    return arr


def steer(h, v_hat, a: float):
    """Turn each row of `h` toward the unit vector `v_hat` by `a`, keeping each row's
    length (punctum_steer.py's _spherical_steer_tokens). Zero rows stay as they are."""
    import mlx.core as mx
    x = h.astype(mx.float32)
    norms = mx.linalg.norm(x, axis=-1, keepdims=True)
    x_hat = x / mx.maximum(norms, 1e-8)
    proj = (x_hat * v_hat).sum(axis=-1, keepdims=True)
    turned = x_hat + a * (v_hat - proj * x_hat)
    turned = turned / mx.maximum(mx.linalg.norm(turned, axis=-1, keepdims=True), 1e-8)
    out = mx.where(norms > 1e-7, turned * norms, x)
    return out.astype(h.dtype)


class Tap:
    """Stands in for one decoder layer: runs it, then hands its output to the hook the
    current call set, if any. The model's forward loop calls each layer in turn, so
    this is the whole of the change to the model."""

    def __init__(self, inner, index: int, hooks: dict):
        self.inner, self.index, self.hooks = inner, index, hooks

    def __call__(self, x, *args, **kwargs):
        out = self.inner(x, *args, **kwargs)
        hook = self.hooks.get(self.index)
        return hook(out) if hook else out

    def __getattr__(self, name):
        # Anything else (cache setup reads attributes off a layer) is the real layer's.
        return getattr(self.inner, name)


def load(s: dict) -> dict:
    import mlx.core as mx
    from mlx_lm import load as mlx_load
    print(f"iris.text_steer: loading {s['model']} ...", file=sys.stderr)
    mx.set_cache_limit(int(s["cache_limit_gb"] * (1 << 30)))
    model, tokenizer = mlx_load(s["model"])
    layers = model.layers          # the decoder's own list, for every mlx_lm model family
    hooks: dict = {}
    for i in range(len(layers)):
        layers[i] = Tap(layers[i], i, hooks)
    seen: list = []
    hooks[0] = lambda h: seen.append(h) or h
    try:
        model(mx.array([tokenizer.encode("a")]))
    finally:
        hooks.clear()
    dim = int(seen[0].shape[-1])
    return {"model": model, "tokenizer": tokenizer, "hooks": hooks,
            "layers": len(layers), "dim": dim, "lock": threading.Lock()}


def _taps(state: dict, taps) -> list[int]:
    if not isinstance(taps, list) or not taps or not all(isinstance(t, int) for t in taps):
        raise vecserver.BadInput("taps must be a non-empty list of layer indices")
    bad = [t for t in taps if not 0 <= t < state["layers"]]
    if bad:
        raise vecserver.BadInput(f"taps {bad} are outside 0..{state['layers'] - 1}")
    return sorted(set(taps))


def encode(state: dict, prompts: list[str], taps: list[int]) -> dict:
    import mlx.core as mx
    taps = _taps(state, taps)
    tok, model, hooks = state["tokenizer"], state["model"], state["hooks"]
    out: dict[str, list[str]] = {str(t): [] for t in taps}
    for p in prompts:
        ids = tok.encode(p)
        if not ids:
            raise vecserver.BadInput("an empty prompt has no tokens to average")
        seen: dict[int, object] = {}
        for t in taps:
            hooks[t] = (lambda t: lambda h: seen.__setitem__(t, h) or h)(t)
        try:
            model(mx.array([ids]))
            for t in taps:
                v = seen[t][0].astype(mx.float32).mean(axis=0)
                v = v / mx.maximum(mx.linalg.norm(v), 1e-8)
                out[str(t)].append(encode_f16le_b64(np.array(v)))
        finally:
            hooks.clear()
    return {"tapLayers": {str(t): t for t in taps}, "vectorsByTap": out,
            "dim": state["dim"], "n": len(prompts), "pool": "mean"}


def generate_steered(state: dict, prompt: str, system: str | None, max_tokens: int,
                     eta: float, vectors: dict[int, np.ndarray]) -> dict:
    import mlx.core as mx
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler
    tok, model, hooks = state["tokenizer"], state["model"], state["hooks"]
    taps = _taps(state, list(vectors)) if vectors else []
    for t, v in vectors.items():
        if v.shape[0] != state["dim"]:
            raise vecserver.BadInput(f"tap {t}: vector has {v.shape[0]} values; the model's "
                                     f"hidden size is {state['dim']}")
    messages = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
    text_in = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)
    steered = bool(taps) and eta != 0
    if steered:
        a = eta / len(taps)
        for t in taps:
            v = mx.array(vectors[t])
            v_hat = v / mx.maximum(mx.linalg.norm(v), 1e-8)
            hooks[t] = (lambda vh: lambda h: steer(h, vh, a))(v_hat)
    try:
        text = generate(model, tok, text_in, max_tokens=max_tokens,
                        sampler=make_sampler(temp=0.0), verbose=False)
    finally:
        hooks.clear()
    return {"text": text.strip(), "eta": eta if steered else 0.0, "taps": taps if steered else [],
            "tokens": len(tok.encode(text))}


def _vectors(raw) -> dict[int, np.ndarray]:
    if raw in (None, "", {}):
        return {}
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError as e:
        raise vecserver.BadInput(f"vectorMapJson is not JSON: {e}") from e
    if not isinstance(parsed, dict):
        raise vecserver.BadInput("vectorMapJson must be an object of tap -> vector")
    out = {}
    for k, b64 in parsed.items():
        if k.startswith("_"):
            continue                              # provenance such as "_meta"
        try:
            out[int(k)] = decode_f16le_b64(str(b64))
        except ValueError as e:
            raise vecserver.BadInput(f"vectorMapJson key {k!r}: {e}") from e
    return out


def make_app(s: dict, provenance: dict) -> FastAPI:
    worker = vecserver.Worker("text_steer", lambda: load(s))
    app = FastAPI(title="text_steer", description=f"{s['model']}: read and steer hidden states")

    @app.get("/health")
    def health():
        st = worker.state if worker.loaded.is_set() else None
        return {"ok": worker.loaded.is_set(), "role": "text_steer", "model": s["model"],
                "loaded": worker.loaded.is_set(), "error": worker.error,
                "layers": st["layers"] if st else None, "dim": st["dim"] if st else None}

    async def _run(fn, *args):
        if not worker.loaded.is_set():
            raise HTTPException(503, "text_steer: model "
                                     f"{'failed: ' + worker.error if worker.error else 'loading'}")
        try:
            out, queued, elapsed = await run_in_threadpool(worker.run, fn, *args)
        except vecserver.BadInput as e:
            raise HTTPException(400, f"text_steer: {e}")
        except Exception as e:                        # noqa: BLE001
            print(f"iris.text_steer: failed: {type(e).__name__}: {e}", file=sys.stderr)
            raise HTTPException(500, f"text_steer: model failed ({type(e).__name__})")
        print(f"iris.text_steer: {fn.__name__} queued {queued:.3f} s compute {elapsed:.3f} s",
              file=sys.stderr)
        return out | {"queued_seconds": round(queued, 3), "elapsed_seconds": round(elapsed, 3)} | provenance

    async def _body(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:                             # noqa: BLE001
            raise HTTPException(400, "text_steer: the body must be JSON")
        if not isinstance(body, dict):
            raise HTTPException(400, "text_steer: the body must be a JSON object")
        return body

    @app.post("/text-encode")
    async def text_encode(request: Request):
        body = await _body(request)
        prompts = body.get("prompts")
        if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
            raise HTTPException(400, "text_steer: prompts must be a non-empty list of strings")
        if len(prompts) > MAX_PROMPTS:
            raise HTTPException(400, f"text_steer: at most {MAX_PROMPTS} prompts in one call")
        if (body.get("pool") or "mean") != "mean":
            raise HTTPException(400, "text_steer: only pool \"mean\" is offered")
        return await _run(encode, prompts, body.get("taps"))

    @app.post("/text-generate-steered")
    async def text_generate_steered(request: Request):
        body = await _body(request)
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise HTTPException(400, "text_steer: prompt (a non-empty string) is required")
        try:
            max_tokens = int(180 if body.get("maxTokens") is None else body["maxTokens"])
            eta = float(0 if body.get("eta") is None else body["eta"])
        except (TypeError, ValueError):
            raise HTTPException(400, "text_steer: maxTokens and eta must be numbers")
        if not 1 <= max_tokens <= MAX_TOKENS_CAP:
            raise HTTPException(400, f"text_steer: maxTokens must be 1 to {MAX_TOKENS_CAP}")
        try:
            vectors = _vectors(body.get("vectorMapJson"))
        except vecserver.BadInput as e:
            raise HTTPException(400, f"text_steer: {e}")
        system = body.get("system") if isinstance(body.get("system"), str) else None
        return await _run(generate_steered, prompt, system or None, max_tokens, eta, vectors)

    return app


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    provenance = {"model": s["model"], "precision": "8bit-mlx", "provider": "local"}
    vecserver.serve("text_steer", "/text-encode and /text-generate-steered", s, make_app(s, provenance))


if __name__ == "__main__":
    main(sys.argv[1:])
