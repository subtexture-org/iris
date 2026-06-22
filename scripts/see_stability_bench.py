#!/usr/bin/env python3
"""see_stability_bench — VL-8B vs VL-4B on the SEE job (Day 81).

The real Thursday lever. Measured root cause (not theorized): VL-8B goes DEGENERATE
('!!!!') after 1-2 resident calls, forcing ~9GB reloads = the "9+9" tax (task #121).
This tests whether VL-4B is STABLE where VL-8B isn't — which would fix #121, the
latency, AND save ~4.4GB at once.

For each model: load once, caption the same image N times back-to-back (the RESIDENT
pattern, in-process — same as Eye.see_resident, NOT the subprocess see()). Measure:
  - stability: how many of N calls go degenerate (the bug)
  - speed: seconds per caption (after load)
  - quality: the caption text + noun extraction (eyeball)
  - memory: peak mlx resident

Run: uv run --no-sync python scripts/see_stability_bench.py [image_path] [N]
"""
import sys
import time
from pathlib import Path

IMG = sys.argv[1] if len(sys.argv) > 1 else \
    str(Path(__file__).resolve().parents[1] / "scratch" / "brain-spa.png")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 6

MODELS = [
    ("VL-8B (current)", "mlx-community/Qwen3-VL-8B-Instruct-8bit"),
    ("VL-4B (probe)",   "mlx-community/Qwen3-VL-4B-Instruct-8bit"),
]

# the honest "what's actually in the image" prompt the see-eye uses
SEE_PROMPT = (
    "Describe what is ACTUALLY visible in this image in one vivid sentence, then "
    "list the concrete nouns a segmentation model could find. Be literal."
)


def _is_degenerate(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    compact = "".join(s.split())
    return len(set(compact)) <= 2  # all one or two chars (the !!!! state)


def run_model(label: str, model_id: str, img: str, n: int) -> dict:
    import mlx.core as mx
    from mlx_vlm import load, generate
    from mlx_vlm.prompt_utils import apply_chat_template

    print(f"\n[see-bench] === {label} ({model_id}) ===", flush=True)
    t0 = time.perf_counter()
    model, processor = load(model_id)
    load_s = time.perf_counter() - t0
    print(f"[see-bench]   loaded in {load_s:.1f}s", flush=True)

    config = model.config if hasattr(model, "config") else None
    times, degens, caps = [], 0, []
    for i in range(n):
        try:
            formatted = apply_chat_template(processor, config, SEE_PROMPT,
                                            num_images=1)
            t1 = time.perf_counter()
            out = generate(model, processor, formatted, [img],
                           max_tokens=160, verbose=False)
            dt = time.perf_counter() - t1
            text = out if isinstance(out, str) else getattr(out, "text", str(out))
            deg = _is_degenerate(text)
            degens += int(deg)
            times.append(dt)
            caps.append(text.strip()[:200])
            flag = " ⚠️DEGENERATE" if deg else ""
            print(f"[see-bench]   call {i+1}/{n}: {dt:.1f}s{flag}", flush=True)
            if not deg and i == 0:
                print(f"[see-bench]     “{text.strip()[:160]}…”", flush=True)
        except Exception as e:
            print(f"[see-bench]   call {i+1}/{n}: ✘ {type(e).__name__}: {e}",
                  flush=True)
            caps.append(f"ERROR: {e}")

    peak_gb = mx.get_peak_memory() / 1e9 if hasattr(mx, "get_peak_memory") else None
    avg = sum(times) / len(times) if times else 0
    res = {"label": label, "model": model_id, "load_s": round(load_s, 1),
           "avg_caption_s": round(avg, 2), "degenerate": degens, "n": n,
           "peak_gb": round(peak_gb, 1) if peak_gb else None,
           "first_caption": caps[0] if caps else None}
    print(f"[see-bench]   → {degens}/{n} degenerate, "
          f"{avg:.1f}s/caption avg, peak {res['peak_gb']}GB", flush=True)
    # free before next model so peak is per-model honest
    del model, processor
    if hasattr(mx, "clear_cache"):
        mx.clear_cache()
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    return res


def main():
    print(f"[see-bench] image: {IMG}\n[see-bench] N={N} back-to-back caps/model",
          flush=True)
    rows = [run_model(lbl, mid, IMG, N) for lbl, mid in MODELS]
    print("\n" + "=" * 60)
    print(f"| model | load_s | s/cap | degen | peak GB |")
    print(f"|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['label']} | {r['load_s']} | {r['avg_caption_s']} | "
              f"{r['degenerate']}/{r['n']} | {r['peak_gb']} |")
    print("\n[see-bench] first caption each:")
    for r in rows:
        print(f"  {r['label']}: {r['first_caption']!r}")


if __name__ == "__main__":
    main()
