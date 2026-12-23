"""iqa — TOPIQ-NR image quality: one score and the features it was read from.

pyiqa's `topiq_nr` (CFANet on a ResNet-50, trained on KonIQ-10k): a no-reference
measure of technical quality (sharpness, noise, compression, exposure), not of taste.
PyTorch on the CPU: the model pools feature maps of any size, which the Apple GPU
backend cannot do. A process of its own; the door relays POST /percept/iqa here.

    .venv/bin/python -m iris.iqa          # POST /iqa on iqa.url (7511)

    POST /iqa     multipart: image
               →  {"score": 0.61, "higher_is_better": true,
                   "vector": [...256], "dim", "normalized": false,
                   "image_width", "image_height", "scored_width", "scored_height",
                   "long_side_max", "resample": "bicubic",
                   "model", "precision", "provider", "queued_seconds", "elapsed_seconds"}
    GET  /health  →  {"ok", "role": "iqa", "model", "loaded", "error"}

`score` is the model's quality estimate, about 0 to 1, higher is better. `vector` is
the 256 features the last layer turns into the score, as they are (not normalised).
An image whose long side is over `iqa.long_side_max` is scaled down to it first
(bicubic, aspect kept); smaller images are scored as they are. The answer says what
was done, since the score depends on the size scored.

pyiqa is installed without its dependency list, which would replace OpenCV:

    uv pip install --no-deps pyiqa==0.1.17 addict==2.4.0 facexlib==0.3.0 filterpy==2.0.0
"""
from __future__ import annotations

import sys

from . import vecserver

SECTION = "iqa"
DEFAULT_URL = "http://127.0.0.1:7511"
DEFAULT_MODEL = "pyiqa/topiq_nr"
ROUTE = "/iqa"


def settings() -> dict:
    s = vecserver.settings(SECTION, DEFAULT_URL, DEFAULT_MODEL)
    return s | {"device": str(s.get("device") or "cpu"),
                "long_side_max": int(s.get("long_side_max") or 1024)}


def _load(s: dict, dev: str):
    import pyiqa
    metric = s["model"].split("/", 1)[-1]
    print(f"iris.iqa: loading {metric} on {dev} ...", file=sys.stderr)
    m = pyiqa.create_metric(metric, device=dev, as_loss=False)
    feats: dict = {}
    # the last layer of the score head is the one linear map from features to score
    m.net.score_linear[-1].register_forward_hook(
        lambda _mod, inp, _out: feats.__setitem__("v", inp[0].detach()))
    return m, feats, s["long_side_max"]


def _compute(state, image_path: str | None, text: str | None) -> dict:
    import torch
    from PIL import Image
    m, feats, cap = state
    if text or not image_path:
        raise vecserver.BadInput("image only: this model scores a picture")
    im = vecserver.open_image(image_path)
    w, h = im.size
    if max(w, h) > cap:
        r = cap / max(w, h)
        im = im.resize((max(1, round(w * r)), max(1, round(h * r))), Image.BICUBIC)
    with torch.no_grad():
        score = float(m(im))
    v = feats.pop("v").float().flatten().cpu()
    return {"score": score, "higher_is_better": not m.lower_better,
            "vector": v.tolist(), "dim": int(v.shape[0]), "normalized": False,
            "image_width": w, "image_height": h, "scored_width": im.size[0],
            "scored_height": im.size[1], "long_side_max": cap, "resample": "bicubic"}


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    dev = s["device"]
    provenance = {"model": s["model"], "precision": f"fp32-torch-{dev}", "provider": "local"}
    vecserver.serve("iqa", ROUTE, s, vecserver.make_app(
        "iqa", ROUTE, s, provenance, lambda: _load(s, dev), _compute))


if __name__ == "__main__":
    main(sys.argv[1:])
