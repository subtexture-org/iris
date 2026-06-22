#!/usr/bin/env python3
"""compose_bench — the compose-model A/B bench (Day 81).

Same brief, N compose models, render each on the active forge (9B clxbox by
default), drop prompts + images + metrics into a timestamped grid I can show Rob.
Phase 1 of the Composer experiment: who writes the better scene prompt?

  {compose model} × {VRAM-ish via load_s, tok/s, prompt quality (the pixels)}

Runs against a LIVE OpenIris (:1215) via /compose2 (the bench seam, off the live
/compose) and renders via /render (whatever render-backend.json points at — flip
to 'remote' to visualize on the 9B). Each brief is resolved through copia's REAL
brief_resolve.expand so the bench composes from the true worker-shape brief, not a
toy. Best-effort per cell — a model that fails a brief logs and the grid goes on.

Usage:
  uv run --no-sync python scripts/compose_bench.py
  uv run --no-sync python scripts/compose_bench.py --no-render   # prompts only
"""
import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

OPENIRIS = "http://127.0.0.1:1215"

# The bench roster. Baseline first (the incumbent), then the two probes.
MODELS = [
    ("baseline-3-8B",   "mlx-community/Qwen3-8B-8bit"),       # incumbent
    ("upgrade-3.5-4B",  "mlx-community/Qwen3.5-4B-MLX-8bit"), # native-multimodal probe
    # VL-4B is a different loader (mlx_vlm) — added once compose2 grows a VL branch.
    # ("shrink-VL-4B", "mlx-community/Qwen3-VL-4B-Instruct-8bit"),
]

# Representative chevrons — the real steering shape the worker composes from.
# Apostrophe-free on purpose (these get re-wrapped + resolved through copia).
CHEVRONS = [
    ("pool-dusk",
     "&sylkie sits at the edge of the warm lily-pool at golden hour, "
     "one hand trailing in the water"),
    ("beach-moonlit",
     "&sylkie stands barefoot on a moonlit beach, wet-look hair, "
     "looking back over her shoulder"),
]


def _post(path: str, body: dict, params: dict | None = None,
          timeout: int = 600) -> dict:
    """POST `body` as the raw JSON request body. `params` ride in the query string
    (FastAPI binds non-Body function args from the query, NOT the body — sending
    compose_model in the body would make it part of `brief` and silently blank the
    real brief; render-truth caught exactly that, Day 81)."""
    url = OPENIRIS + path
    if params:
        from urllib.parse import urlencode
        url += "?" + urlencode(params)
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _resolve_brief(chevron: str) -> dict:
    """The true worker-shape brief for this chevron. NOTE: we do NOT import copia
    here — copia's graph stack (pyoxigraph etc.) isn't in the openiris venv, and the
    bench only needs the BRIEF DATA, not the resolver. To bench against a REAL
    resolved brief, run `copia-gen`-side brief_resolve.expand once and paste the
    {must_have, descriptions, conversation} dict into BRIEFS below. For now the
    chevron rides straight in as must_have (the degrade-never-filter shape)."""
    return {"must_have": [chevron], "descriptions": "", "conversation": ""}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-render", action="store_true",
                    help="compose only; skip the forge render")
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--out", default=None, help="output dir (default: scratch/bench/<ts>)")
    args = ap.parse_args()

    ts = time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out) if args.out else (
        Path(__file__).resolve().parents[1] / "scratch" / "bench" / ts)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[bench] out → {out}", flush=True)

    rows = []
    for cname, chevron in CHEVRONS:
        print(f"\n[bench] === brief '{cname}': {chevron[:60]}…", flush=True)
        brief = _resolve_brief(chevron)
        (out / f"{cname}.brief.json").write_text(json.dumps(brief, indent=2, default=str))

        for label, model in MODELS:
            print(f"[bench]   compose {label} ({model}) …", flush=True)
            try:
                # brief is the RAW body; model+max_tokens are QUERY params
                # (FastAPI binds them from the query, not the body).
                c = _post("/compose2", brief,
                          params={"compose_model": model,
                                  "max_tokens": args.max_tokens})
            except Exception as e:
                print(f"[bench]   ✘ compose failed: {type(e).__name__}: {e}", flush=True)
                rows.append({"brief": cname, "model": label, "error": str(e)})
                continue

            prompt = c.get("prompt", "")
            row = {"brief": cname, "model": label, "model_id": model,
                   "prompt": prompt, "tok_per_s": c.get("tok_per_s"),
                   "gen_tokens": c.get("gen_tokens"), "load_s": c.get("load_s"),
                   "gen_s": c.get("gen_s"), "png": None}
            print(f"[bench]     {c.get('gen_tokens')} tok @ {c.get('tok_per_s')} tok/s "
                  f"(load {c.get('load_s')}s, gen {c.get('gen_s')}s)", flush=True)
            print(f"[bench]     “{prompt[:120]}…”", flush=True)

            if not args.no_render:
                try:
                    r = _post("/render",
                              {"prompt": prompt, "loras": [],
                               "dims": c.get("dims", [1024, 1024]),
                               "seed": 12345},  # FIXED seed — only the prompt varies
                              timeout=600)
                    png_b64 = r.get("png_b64") or r.get("png") or r.get("image")
                    if png_b64:
                        pth = out / f"{cname}__{label}.png"
                        pth.write_bytes(base64.b64decode(png_b64))
                        row["png"] = pth.name
                        row["provenance"] = r.get("provenance", {})
                        print(f"[bench]     rendered → {pth.name}", flush=True)
                except Exception as e:
                    print(f"[bench]     ✘ render failed: {type(e).__name__}: {e}",
                          flush=True)
            rows.append(row)

    (out / "results.json").write_text(json.dumps(rows, indent=2, default=str))

    # a compact markdown summary table for the eyeball pass
    lines = ["# Compose bench " + ts, "",
             "| brief | model | tok/s | gen_tok | gen_s | png |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['brief']} | {r['model']} | — | — | — | ERROR |")
        else:
            lines.append(f"| {r['brief']} | {r['model']} | {r.get('tok_per_s')} | "
                         f"{r.get('gen_tokens')} | {r.get('gen_s')} | "
                         f"{r.get('png') or '—'} |")
    (out / "SUMMARY.md").write_text("\n".join(lines))
    print(f"\n[bench] done. {len(rows)} cells → {out}/SUMMARY.md", flush=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
