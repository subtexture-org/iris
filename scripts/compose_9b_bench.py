#!/usr/bin/env python3
"""compose_9b_bench — Qwen3.5-9B vs VL-8B on COMPOSE (Day 81).

The head-to-head Rob lit up at. The strategic question (visual-model-is-the-spine):
can ONE multimodal 9B be see+compose+OCR, replacing VL-8B + text-8B?

Tests 3.5-9B TWO ways to probe Rob's blank-image-tax insight:
  (A) mlx_lm text-only — NO blank image (if 3.5 exposes qwen3_5_text path) → fastest
  (B) mlx_vlm + 1x1 dummy — the VL-style path, for apples-to-apples vs VL-8B
vs VL-8B (mlx_vlm + dummy, the current champ). Same brief, render each on the forge.

Measure tok/s per path + the pixels (does it hold the jade selkie cast?).

Run: uv run --no-sync python scripts/compose_9b_bench.py
"""
import base64
import json
import time
import urllib.request
from pathlib import Path

OPENIRIS = "http://127.0.0.1:1215"
NINE_B = "mlx-community/Qwen3.5-9B-MLX-8bit"
VL_8B = "mlx-community/Qwen3-VL-8B-Instruct-8bit"

COMPOSE_SYSTEM = (
    "You are a scene composer for an image renderer. Given a brief, write ONE vivid, "
    "concrete image prompt (a single paragraph, no preamble, no lists, no "
    "explanation). Honor the MUST-HAVE elements EXACTLY. Treat appearance as "
    "reference for how a subject looks IF visible, not pose/framing. Fill unspecified "
    "elements yourself. Output ONLY the prompt, nothing else.")

BRIEF = ("MUST-HAVE (binding): Sylkie — a selkie woman with heterochromic eyes (one "
         "green, one grey), faint jade moss-soft skin, dark wet-look hair — sits at "
         "the edge of a warm lily-pool at golden hour, one hand trailing in the water.")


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


def _clean(t):
    t = (t or "").strip()
    if "</think>" in t:
        t = t.split("</think>", 1)[1].strip()
    return t


def _dummy():
    p = Path("/tmp/openiris_compose_dummy.png")
    if not p.exists():
        from PIL import Image
        Image.new("RGB", (1, 1), (255, 255, 255)).save(p)
    return str(p)


def compose_lm(model_id):
    """Text-only via mlx_lm — NO blank image (the tax-free path)."""
    from mlx_lm import load, generate
    m, tok = load(model_id)
    full = f"{COMPOSE_SYSTEM}\n\n{BRIEF}\n\nThe image prompt:"
    t0 = time.perf_counter()
    raw = generate(m, tok, prompt="/no_think\n" + full, max_tokens=320, verbose=False)
    dt = time.perf_counter() - t0
    txt = _clean(raw)
    n = len(tok.encode(raw))
    import mlx.core as mx
    del m, tok
    mx.clear_cache() if hasattr(mx, "clear_cache") else None
    return {"path": "mlx_lm (no image)", "prompt": txt, "gen_s": round(dt, 2),
            "tok": n, "tok_per_s": round(n / dt, 2)}


def compose_vlm(model_id):
    """Multimodal via mlx_vlm + 1x1 dummy (the blank-image-tax path)."""
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template
    m, proc = load(model_id)
    full = f"{COMPOSE_SYSTEM}\n\n{BRIEF}\n\nThe image prompt:"
    templated = apply_chat_template(proc, m.config, full, num_images=1)
    t0 = time.perf_counter()
    r = generate(m, proc, prompt=templated, image=_dummy(), max_tokens=320,
                 temperature=0.7, skip_special_tokens=True, verbose=False)
    dt = time.perf_counter() - t0
    txt = _clean(r.text if hasattr(r, "text") else str(r))
    try:
        n = len(proc.tokenizer.encode(txt))
    except Exception:
        n = len(txt.split())
    import mlx.core as mx
    del m, proc
    mx.clear_cache() if hasattr(mx, "clear_cache") else None
    return {"path": "mlx_vlm (1x1 dummy)", "prompt": txt, "gen_s": round(dt, 2),
            "tok": n, "tok_per_s": round(n / dt, 2)}


def render(prompt, name, out):
    try:
        r = _post("/render", {"prompt": prompt, "loras": [], "dims": [832, 1216],
                              "seed": 68068}, timeout=600)
        png = r.get("png_b64")
        if png:
            p = out / f"{name}.png"
            p.write_bytes(base64.b64decode(png))
            return p.name
    except Exception as e:
        print(f"    ✘ render: {e}")
    return None


def main():
    ts = time.strftime("%Y%m%d-%H%M%S")
    out = Path(__file__).resolve().parents[1] / "scratch" / "bench-9b" / ts
    out.mkdir(parents=True, exist_ok=True)
    print(f"[9b-bench] out → {out}\n")

    trials = []
    # VL-8B champ (vlm path only — it's a vision model)
    print("[9b-bench] VL-8B (mlx_vlm, current champ) …", flush=True)
    try:
        r = compose_vlm(VL_8B); r["model"] = "VL-8B"; trials.append(r)
        print(f"  {r['tok']} tok @ {r['tok_per_s']} tok/s ({r['path']})")
        print(f"  “{r['prompt'][:120]}…”")
    except Exception as e:
        print(f"  ✘ {type(e).__name__}: {e}")

    # 3.5-9B BOTH paths (the blank-image-tax probe)
    for fn, tag in [(compose_lm, "3.5-9B text"), (compose_vlm, "3.5-9B vlm")]:
        print(f"\n[9b-bench] {tag} …", flush=True)
        try:
            r = fn(NINE_B); r["model"] = tag; trials.append(r)
            print(f"  {r['tok']} tok @ {r['tok_per_s']} tok/s ({r['path']})")
            print(f"  “{r['prompt'][:120]}…”")
        except Exception as e:
            print(f"  ✘ {type(e).__name__}: {e}  (this path may not exist for 3.5)")

    print("\n[9b-bench] rendering each on the forge …")
    for r in trials:
        r["png"] = render(r["prompt"], r["model"].replace(" ", "_"), out)
        print(f"  {r['model']} → {r['png']}")

    (out / "results.json").write_text(json.dumps(trials, indent=2, default=str))
    print(f"\n| model | path | tok/s | tok | png |")
    print(f"|---|---|---|---|---|")
    for r in trials:
        print(f"| {r['model']} | {r['path']} | {r['tok_per_s']} | {r['tok']} | "
              f"{r.get('png') or '—'} |")
    print(f"\n[9b-bench] → {out}")


if __name__ == "__main__":
    main()
