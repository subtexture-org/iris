"""siglip2 — SigLIP 2 so400m: one 1152-float vector for an image, or for a text.

An image tower and a text tower that share one space, so a text vector can search
image vectors. There is no joint image+text vector: a call sends one or the other.
PyTorch on the Apple GPU when there is one, else the CPU. A process of its own; the
door relays POST /percept/siglip2 here.

    .venv/bin/python -m iris.siglip2      # POST /embed on siglip2.url (7510)

    POST /embed   multipart: image OR text
               →  {"vector": [...1152], "dim", "normalized": true, "input": "image"|"text",
                   "model", "precision", "provider", "queued_seconds", "elapsed_seconds"}
    GET  /health  →  {"ok", "role": "siglip2", "model", "loaded", "error"}

An image is resized to the model's fixed square (384 x 384 for the default model) by
the model's own processor, without cropping. A text is padded to 64 tokens, the length
the model was trained with. The vector is L2-normalised.
"""
from __future__ import annotations

import sys

from . import vecserver

SECTION = "siglip2"
DEFAULT_URL = "http://127.0.0.1:7510"
DEFAULT_MODEL = "google/siglip2-so400m-patch14-384"
ROUTE = "/embed"
TEXT_TOKENS = 64


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {"device": str(s.get("device") or "auto")}


def device(want: str) -> str:
    if want != "auto":
        return want
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _load(s: dict, dev: str):
    from transformers import AutoModel, AutoProcessor
    print(f"iris.siglip2: loading {s['model']} on {dev} ...", file=sys.stderr)
    model = AutoModel.from_pretrained(s["model"]).to(dev).eval()
    return model, AutoProcessor.from_pretrained(s["model"]), dev


def _pooled(out):
    """The pooled vector, whether the library returns the tensor or an output object."""
    return out.pooler_output if hasattr(out, "pooler_output") else out


def _compute(state, image_path: str | None, text: str | None) -> dict:
    import torch
    model, processor, dev = state
    if image_path and text:
        raise vecserver.BadInput("send image or text, not both: the two towers give separate vectors")
    with torch.no_grad():
        if image_path:
            ins = processor(images=[vecserver.open_image(image_path)], return_tensors="pt").to(dev)
            v = _pooled(model.get_image_features(**ins))
        else:
            ins = processor(text=[text], padding="max_length", max_length=TEXT_TOKENS,
                            truncation=True, return_tensors="pt").to(dev)
            v = _pooled(model.get_text_features(**ins))
        v = torch.nn.functional.normalize(v.float(), dim=-1)[0].cpu()
    return {"vector": v.tolist(), "dim": int(v.shape[0]), "normalized": True,
            "input": "image" if image_path else "text"}


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    dev = device(s["device"])
    provenance = {"model": s["model"], "precision": f"fp32-torch-{dev}", "provider": "local"}
    vecserver.serve("siglip2", ROUTE, s, vecserver.make_app(
        "siglip2", ROUTE, s, provenance, lambda: _load(s, dev), _compute))


if __name__ == "__main__":
    main(sys.argv[1:])
