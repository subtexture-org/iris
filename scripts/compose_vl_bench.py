#!/usr/bin/env python3
"""compose_vl_bench — VL-8B vs Qwen3.5-4B on the COMPOSE job (Day 81).

The REAL head-to-head Rob asked for. The model we actually composed with before is
Qwen3-VL-8B (visual-language-trained — does well, unsurprisingly), NOT the plain
text-8B my first bench used by mistake. Both contenders here are VL/multimodal, so
both compose via mlx_vlm TEXT-ONLY using the proven 1x1-dummy-image trick
(copia.iris: 'mlx_vlm.generate is a vision model and wants an --image even when we
use it as a text continuation engine'; must apply_chat_template num_images=1 or it
raises 'Image features and image tokens do not match').

Same brief → each model writes a prompt → render each on the active forge (9B), fixed
seed. Measure tok/s + the pixels. The judge is the render (does it hold sylkie? does
it honor the brief without inventing look-steers?).

Run: uv run --no-sync python scripts/compose_vl_bench.py [--no-render]
"""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

OPENIRIS = "http://127.0.0.1:1215"

MODELS = [
    ("VL-8B (current compose)", "mlx-community/Qwen3-VL-8B-Instruct-8bit"),
    ("3.5-4B (multimodal probe)", "mlx-community/Qwen3.5-4B-MLX-8bit"),
]

# the same composer instruction the eye uses (honor MUST-HAVE, fill the rest)
COMPOSE_SYSTEM = (
    "You are a scene composer for an image renderer. Given a brief, write ONE vivid, "
    "concrete image prompt (a single paragraph, no preamble, no lists, no "
    "explanation). Honor the MUST-HAVE elements EXACTLY — never drop or override "
    "them. Treat appearance DESCRIPTIONS as reference for how a subject looks IF "
    "visible, NOT as instructions for pose/framing. Fill any unspecified scene "
    "elements yourself so the picture is complete and beautiful. Output only the prompt."
)

# representative briefs (the worker-shape: must_have prose carries cast+steer)
BRIEFS = [
    ("pool-dusk",
     "MUST-HAVE (binding): Sylkie — a selkie woman with heterochromic eyes (one "
     "green, one grey), faint jade moss-soft skin, dark wet-look hair — sits at the "
     "edge of a warm lily-pool at golden hour, one hand trailing in the water."),
    ("beach-moonlit",
     "MUST-HAVE (binding): Sylkie — a selkie woman, jade moss-skin, dark wet-look "
     "hair — stands barefoot on a moonlit beach, looking back over her shoulder."),
]


def _post(path, body, params=None, timeout=600):
    url = OPENIRIS + path
    if params:
        from urllib.parse import urlencode
        url += "?" + urlencode(params)
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _dummy_image() -> str:
    """A 1x1 white PNG on disk (mlx_vlm wants an --image even text-only)."""
    p = Path("/tmp/openiris_compose_dummy.png")
    if not p.exists():
        from PIL import Image
        Image.new("RGB", (1, 1), (255, 255, 255)).save(p)
    return str(p)


def vl_compose(model_id: str, brief_text: str, dummy: str, max_tokens=320) -> dict:
    """Compose via mlx_vlm text-only (1x1 dummy + num_images=1 chat template)."""
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    model, processor = load(model_id)
    full = f"{COMPOSE_SYSTEM}\n\n{brief_text}\n\nThe image prompt:"
    templated = apply_chat_template(processor, model.config, full, num_images=1)
    t0 = time.perf_counter()
    r = generate(model, processor, prompt=templated, image=dummy,
                 max_tokens=max_tokens, temperature=0.7,
                 skip_special_tokens=True, verbose=False)
    dt = time.perf_counter() - t0
    text = (r.text if hasattr(r, "text") else str(r)).strip()
    # strip any think scaffolding
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    try:
        ntok = len(processor.tokenizer.encode(text))
    except Exception:
        ntok = len(text.split())
    del model, processor
    import mlx.core as mx
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    return {"prompt": text, "gen_s": round(dt, 2), "gen_tokens": ntok,
            "tok_per_s": round(ntok / dt, 2) if dt else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d-%H%M%S")
    out = Path(__file__).resolve().parents[1] / "scratch" / "bench-vl" / ts
    out.mkdir(parents=True, exist_ok=True)
    dummy = _dummy_image()
    print(f"[vl-bench] out → {out}", flush=True)

    rows = []
    # group by MODEL (load once per model, do both briefs) to avoid reloads
    for label, model_id in MODELS:
        print(f"\n[vl-bench] === {label} ({model_id}) ===", flush=True)
        for bname, btext in BRIEFS:
            print(f"[vl-bench]   compose '{bname}' …", flush=True)
            try:
                c = vl_compose(model_id, btext, dummy)
            except Exception as e:
                print(f"[vl-bench]   ✘ {type(e).__name__}: {e}", flush=True)
                rows.append({"brief": bname, "model": label, "error": str(e)})
                continue
            print(f"[vl-bench]     {c['gen_tokens']} tok @ {c['tok_per_s']} tok/s "
                  f"({c['gen_s']}s)", flush=True)
            print(f"[vl-bench]     “{c['prompt'][:130]}…”", flush=True)
            row = {"brief": bname, "model": label, "model_id": model_id, **c,
                   "png": None}
            if not args.no_render:
                try:
                    r = _post("/render", {"prompt": c["prompt"], "loras": [],
                                          "dims": [832, 1216], "seed": 68068},
                              timeout=600)
                    png = r.get("png_b64")
                    if png:
                        pth = out / f"{bname}__{label.split()[0]}.png"
                        pth.write_bytes(base64.b64decode(png))
                        row["png"] = pth.name
                        print(f"[vl-bench]     rendered → {pth.name}", flush=True)
                except Exception as e:
                    print(f"[vl-bench]     ✘ render: {type(e).__name__}: {e}",
                          flush=True)
            rows.append(row)

    (out / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    print("\n| brief | model | tok/s | gen_tok | png |", flush=True)
    print("|---|---|---|---|---|", flush=True)
    for r in rows:
        if "error" in r:
            print(f"| {r['brief']} | {r['model']} | — | — | ERROR |")
        else:
            print(f"| {r['brief']} | {r['model']} | {r.get('tok_per_s')} | "
                  f"{r.get('gen_tokens')} | {r.get('png') or '—'} |")
    print(f"\n[vl-bench] → {out}", flush=True)


if __name__ == "__main__":
    main()
