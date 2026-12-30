"""rerank — Qwen3-VL-Reranker-2B: how well each candidate image answers one query.

A cross-encoder: the query and one candidate go through the model together, and the
answer is the model's "yes" against "no" at the last position. Slower than comparing
vectors, so it reorders a short list a vector search already found. PyTorch on the
Apple GPU when there is one, else the CPU. A process of its own; the door relays
POST /percept/rerank here.

    .venv/bin/python -m iris.rerank      # POST /rerank on rerank.url (7512)

    POST /rerank  multipart: query (text) and/or query_image (image), instruction
                  (optional), max_image_tokens (optional), document (an image; one
                  part per candidate, 1 to max_documents)
               →  {"scores": [...], "logits": [...], "n", "image_tokens", "instruction",
                   "model", "precision", "provider", "queued_seconds", "elapsed_seconds"}
    GET  /health  →  {"ok", "role": "rerank", "model", "loaded", "error"}

`scores` has one number per document, in the order sent: sigmoid of `logits`, 0 to 1,
higher is more relevant. `logits` is the raw "yes" minus "no". Each image (query or
document) is scaled down, keeping its shape, to at most `max_image_tokens` tokens of
32 x 32 pixels; smaller is faster and coarser.

Two ways to run it. With `rerank.weights` unset, PyTorch loads `rerank.model` in fp16 on
the Apple GPU (fp32 on a CPU). With `rerank.weights` set to an MLX copy (quantised, e.g.
8-bit; `python -m iris.rerank --make-weights <folder>` makes one from `rerank.model`), MLX
runs it at about half the memory, one pair at a time; inputs are built by the same
processor and the score is the same "yes" minus "no" at the last position.

On the PyTorch path the score is read in two steps, `_last_hidden` then `_score`, so a later experiment can
change the hidden state between them, or hook a decoder layer
(`model.model.language_model.layers`), without touching how inputs are built.
"""
from __future__ import annotations

import math
import os
import sys
import tempfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

from . import vecserver

SECTION = "rerank"
DEFAULT_URL = "http://127.0.0.1:7512"
DEFAULT_MODEL = "Qwen/Qwen3-VL-Reranker-2B"
ROUTE = "/rerank"
PATCH = 32                      # pixels per side of one image token after merging
MIN_TOKENS, MAX_TOKENS = 64, 1280
DEFAULT_INSTRUCTION = "Retrieve images relevant to the user's query."
# The model was trained with this system turn and these labels; changing them changes
# what the scores mean.
SYSTEM = ('Judge whether the Document meets the requirements based on the Query and the '
          'Instruct provided. Note that the answer can only be "yes" or "no".')


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {"device": str(s.get("device") or "auto"),
                "weights": os.path.expanduser(str(s.get("weights") or "")),
                "precision": str(s.get("precision") or "8bit-mlx"),
                "image_tokens": int(s.get("image_tokens") or 512),
                "batch": int(s.get("batch") or 8),
                "max_documents": int(s.get("max_documents") or 100)}


def device(want: str) -> str:
    if want != "auto":
        return want
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _load(s: dict, dev: str):
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    print(f"iris.rerank: loading {s['model']} on {dev} ...", file=sys.stderr)
    dtype = torch.float32 if dev == "cpu" else torch.float16
    lm = Qwen3VLForConditionalGeneration.from_pretrained(s["model"], dtype=dtype).to(dev).eval()
    processor = AutoProcessor.from_pretrained(s["model"], padding_side="left")
    vocab = processor.tokenizer.get_vocab()
    w = lm.lm_head.weight.data
    # One row of the output layer: "yes" minus "no". Applied to the last hidden state
    # it gives the same number as the difference of the two full logits.
    yes_no = (w[vocab["yes"]] - w[vocab["no"]]).to(dtype)
    return {"lm": lm, "processor": processor, "yes_no": yes_no, "device": dev}


def _load_mlx(s: dict):
    """The MLX copy at rerank.weights, and the processor of rerank.model."""
    from mlx_vlm.utils import load_model
    from pathlib import Path
    from transformers import AutoProcessor
    print(f"iris.rerank: loading {s['weights']} (MLX) ...", file=sys.stderr)
    model = load_model(Path(s["weights"]))
    processor = AutoProcessor.from_pretrained(s["model"])
    vocab = processor.tokenizer.get_vocab()
    return {"mlx": model, "processor": processor, "yes": vocab["yes"], "no": vocab["no"]}


def _mlx_logit(state, inputs) -> float:
    """"yes" minus "no" at the last position, for one unpadded pair."""
    import mlx.core as mx
    out = state["mlx"](mx.array(inputs["input_ids"]),
                       pixel_values=mx.array(inputs["pixel_values"]),
                       image_grid_thw=mx.array(inputs["image_grid_thw"]))
    last = getattr(out, "logits", out)[0, -1].astype(mx.float32)
    x = last[state["yes"]] - last[state["no"]]
    mx.eval(x)
    return float(x.item())


def make_weights(out: str, source: str, bits: int = 8) -> None:
    """Download `source` and write an MLX copy quantised to `bits` to `out`."""
    from mlx_vlm.convert import convert
    out = os.path.expanduser(out)
    convert(hf_path=source, mlx_path=out, quantize=True, q_bits=bits)
    print(f"iris.rerank: wrote {out}; set rerank.weights to it", file=sys.stderr)


def fit(image, tokens: int):
    """`image` scaled down, keeping its shape, to at most `tokens` image tokens."""
    from PIL import Image
    w, h = image.size
    k = min(1.0, math.sqrt(tokens * PATCH * PATCH / (w * h)))
    if k >= 1.0:
        return image
    return image.resize((max(PATCH, int(w * k)), max(PATCH, int(h * k))), Image.BICUBIC)


def _messages(instruction: str, query: str | None, query_image: bool) -> list:
    q = [{"type": "text", "text": "<Query>:"}]
    if query_image:
        q.append({"type": "image"})
    if query:
        q.append({"type": "text", "text": query})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": "<Instruct>: " + instruction}, *q,
                                         {"type": "text", "text": "\n<Document>:"},
                                         {"type": "image"}]}]


def _last_hidden(state, inputs):
    """The last position's hidden state for each pair in the batch."""
    return state["lm"].model(**inputs).last_hidden_state[:, -1]


def _score(state, hidden):
    """The raw "yes" minus "no" for each row of `hidden`."""
    return (hidden @ state["yes_no"]).float()


def _compute(state, query: str | None, query_path: str | None, doc_paths: list[str],
             instruction: str, tokens: int, batch: int) -> dict:
    proc = state["processor"]
    qimg = fit(vecserver.open_image(query_path), tokens) if query_path else None
    docs = []
    for i, p in enumerate(doc_paths):
        try:
            docs.append(fit(vecserver.open_image(p), tokens))
        except vecserver.Unreadable as e:
            raise vecserver.Unreadable(f"document {i}: {e}") from e
    text = proc.apply_chat_template(_messages(instruction, query, qimg is not None),
                                    tokenize=False, add_generation_prompt=True)
    logits: list[float] = []
    if "mlx" in state:                            # one pair at a time: no padding to mask
        for d in docs:
            images = [qimg, d] if qimg is not None else [d]
            logits.append(_mlx_logit(state, proc(text=[text], images=images, return_tensors="np")))
    else:
        import torch
        with torch.no_grad():
            for i in range(0, len(docs), batch):
                chunk = docs[i:i + batch]
                images = [im for d in chunk for im in ([qimg, d] if qimg is not None else [d])]
                inputs = proc(text=[text] * len(chunk), images=images, padding=True,
                              return_tensors="pt").to(state["device"])
                logits += _score(state, _last_hidden(state, inputs)).cpu().tolist()
    return {"scores": [round(1 / (1 + math.exp(-x)), 6) for x in logits],
            "logits": [round(x, 4) for x in logits], "n": len(logits),
            "image_tokens": tokens, "instruction": instruction}


def make_app(s: dict, provenance: dict, load) -> FastAPI:
    worker = vecserver.Worker("rerank", load)
    app = FastAPI(title="rerank", description=f"{s['model']} behind POST {ROUTE}")

    @app.get("/health")
    def health():
        return {"ok": worker.loaded.is_set(), "role": "rerank", "model": s["model"],
                "loaded": worker.loaded.is_set(), "error": worker.error}

    @app.post(ROUTE)
    async def rerank(request: Request):
        if not worker.loaded.is_set():
            raise HTTPException(503, "rerank: model "
                                     f"{'failed: ' + worker.error if worker.error else 'loading'}")
        form = await request.form(max_files=s["max_documents"] + 1)
        query = str(form.get("query") or "").strip() or None
        instruction = str(form.get("instruction") or "").strip() or DEFAULT_INSTRUCTION
        qfile = form.get("query_image")
        docs = form.getlist("document")
        try:
            tokens = int(form.get("max_image_tokens") or s["image_tokens"])
        except ValueError:
            raise HTTPException(400, "rerank: max_image_tokens must be a whole number")
        if not MIN_TOKENS <= tokens <= MAX_TOKENS:
            raise HTTPException(400, f"rerank: max_image_tokens must be {MIN_TOKENS} to {MAX_TOKENS}")
        if query is None and not hasattr(qfile, "read"):
            raise HTTPException(400, "rerank: query (text) or query_image required")
        if not docs or not all(hasattr(d, "read") for d in docs):
            raise HTTPException(400, "rerank: one or more document parts, each an image file, required")
        if len(docs) > s["max_documents"]:
            raise HTTPException(400, f"rerank: at most {s['max_documents']} documents in one call")
        paths: list[str] = []
        try:
            for f in ([qfile] if hasattr(qfile, "read") else []) + list(docs):
                suffix = os.path.splitext(f.filename or "")[1] or ".png"
                with tempfile.NamedTemporaryFile(suffix=suffix, prefix="iris-rerank-",
                                                 delete=False) as tmp:
                    while chunk := await f.read(8 << 20):
                        tmp.write(chunk)
                    paths.append(tmp.name)
            qpath = paths[0] if hasattr(qfile, "read") else None
            dpaths = paths[1:] if qpath else paths
            try:
                out, queued, elapsed = await run_in_threadpool(
                    worker.run, _compute, query, qpath, dpaths, instruction, tokens, s["batch"])
            except vecserver.Unreadable as e:
                raise HTTPException(422, f"rerank: image could not be decoded ({e})")
            except Exception as e:                    # noqa: BLE001
                print(f"iris.rerank: failed: {type(e).__name__}: {e}", file=sys.stderr)
                raise HTTPException(500, f"rerank: model failed ({type(e).__name__})")
        finally:
            for p in paths:
                os.unlink(p)
        print(f"iris.rerank: {len(dpaths)} documents at {tokens} tokens, queued {queued:.3f} s "
              f"compute {elapsed:.3f} s", file=sys.stderr)
        return out | {"queued_seconds": round(queued, 3), "elapsed_seconds": round(elapsed, 3)} | provenance

    return app


def main(argv: list[str]) -> None:
    s = settings()
    if argv[:1] == ["--make-weights"]:
        if len(argv) != 2:
            sys.exit("usage: python -m iris.rerank --make-weights <folder>")
        return make_weights(argv[1], s["model"])
    if s["weights"]:
        provenance = {"model": s["model"], "precision": s["precision"], "provider": "local"}
        load = lambda: _load_mlx(s)               # noqa: E731
    else:
        dev = device(s["device"])
        precision = f"{'fp32' if dev == 'cpu' else 'fp16'}-torch-{dev}"
        provenance = {"model": s["model"], "precision": precision, "provider": "local"}
        load = lambda: _load(s, dev)              # noqa: E731
    vecserver.serve("rerank", ROUTE, s, make_app(s, provenance, load))


if __name__ == "__main__":
    main(sys.argv[1:])
