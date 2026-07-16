"""OpenIris memory logger — footprint over time, the baseline instrument.

WHY: on Apple Silicon, MLX model weights live in UNIFIED (GPU) memory, which the
OS under-reports in a process's RSS — `ps` shows the eye as ~1GB while it actually
holds ~15GB of resident models. So an external sampler CANNOT see the eye's true
footprint. The honest number comes from MLX's OWN accounting (mx.get_active_memory),
which only works IN-PROCESS. This module runs a background sampler INSIDE the eye so
it reads the real MLX allocation, and pairs it with the system view (vm_stat: free /
swap / compressed) so you can see headroom on the whole box.

Two entry points:
  1. start_sampler(interval_s) — a daemon thread the eye starts at boot; appends one
     CSV row per tick to the memlog file. This is the "over time" baseline.
  2. snapshot() — a one-shot dict (used by the CLI + the /meminfo route) for "right now".

The point (Rob, 2026-07-03): a baseline to compare against when swapping models/quants
— so a model change's real GB cost is MEASURED, not guessed from a spec sheet. Pairs
with the capacity-tier work (auto-pick a roster by RAM) and the small-Qwen A/B (what's
lost going smaller, at what GB saving).

MLX-optional: if mlx.core isn't importable (non-Mac / no MLX), the MLX fields are None
and only the system view is logged — the logger never crashes the eye.
"""
from __future__ import annotations

import csv
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import config

# CSV columns — stable header so the file is append-safe across restarts + diffable.
_FIELDS = [
    "ts",              # unix seconds (int)
    "iso",             # UTC isoformat (human-readable)
    "mlx_active_gb",   # MLX's own active allocation — the TRUTH for the eye's models
    "mlx_peak_gb",     # MLX peak since process start (catches an inference spike)
    "mlx_cache_gb",    # MLX's reclaimable cache pool
    "proc_rss_gb",     # ps RSS (under-reports MLX; kept for reference/delta)
    "sys_wired_gb",    # system wired (kernel + locked, incl. some MLX)
    "sys_active_gb",
    "sys_compressed_gb",
    "sys_free_gb",
    "swap_used_gb",    # the tell — nonzero means the working set exceeded phys RAM
    "hw_total_gb",     # physical RAM (constant; handy for headroom math in the sheet)
    "note",            # optional tag (e.g. a model id on a swap) — blank by default
]


def _hw_total_gb() -> float:
    try:
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                             text=True, timeout=3).stdout.strip()
        return int(out) / 1073741824
    except Exception:
        return 0.0


def _mlx_mem() -> dict:
    """MLX's own memory accounting — the only honest read of the eye's unified-mem
    footprint. Returns GB floats, or all-None if MLX isn't available in this process."""
    try:
        import mlx.core as mx
        return {
            "mlx_active_gb": round(mx.get_active_memory() / 1073741824, 3),
            "mlx_peak_gb": round(mx.get_peak_memory() / 1073741824, 3),
            "mlx_cache_gb": round(mx.get_cache_memory() / 1073741824, 3),
        }
    except Exception:
        return {"mlx_active_gb": None, "mlx_peak_gb": None, "mlx_cache_gb": None}


def _proc_rss_gb() -> float:
    """This process's RSS via ps (under-reports MLX unified mem — kept for the delta,
    which itself is informative: rss vs mlx_active shows how much hides in the GPU pool)."""
    try:
        import os
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                             capture_output=True, text=True, timeout=3).stdout.strip()
        return round(int(out) / 1048576, 3)   # ps rss is in KB
    except Exception:
        return 0.0


def _sys_mem() -> dict:
    """System-wide memory from vm_stat + swap from sysctl. GB floats. The headroom view:
    free + inactive is what's genuinely reclaimable; swap_used>0 is the pressure tell."""
    out = {"sys_wired_gb": None, "sys_active_gb": None, "sys_compressed_gb": None,
           "sys_free_gb": None, "swap_used_gb": None}
    try:
        vm = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=3).stdout
        page = 16384  # default Apple-Silicon page size; parse the real one if present
        vals = {}
        for line in vm.splitlines():
            if "page size of" in line:
                for tok in line.split():
                    if tok.isdigit():
                        page = int(tok)
            for key, label in (("sys_wired_gb", "Pages wired down"),
                               ("sys_active_gb", "Pages active"),
                               ("sys_compressed_gb", "Pages occupied by compressor"),
                               ("sys_free_gb", "Pages free")):
                if line.startswith(label):
                    n = line.rsplit(":", 1)[-1].strip().rstrip(".")
                    vals[key] = round(int(n) * page / 1073741824, 3)
        out.update(vals)
    except Exception:
        pass
    try:
        sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True,
                           text=True, timeout=3).stdout
        # "total = 14336.00M  used = 12703.75M  free = 1632.25M"
        import re
        m = re.search(r"used\s*=\s*([\d.]+)([MG])", sw)
        if m:
            v = float(m.group(1))
            out["swap_used_gb"] = round(v / 1024 if m.group(2) == "M" else v, 3)
    except Exception:
        pass
    return out


def snapshot(note: str = "") -> dict:
    """One-shot memory reading: MLX (in-process truth) + system view + swap. The dict
    keys match _FIELDS so it drops straight into a CSV row or a JSON route."""
    import datetime as _dt
    row = {"ts": int(time.time()),
           "iso": _dt.datetime.now(_dt.timezone.utc).isoformat(),
           "hw_total_gb": round(_hw_total_gb(), 2),
           "proc_rss_gb": _proc_rss_gb(),
           "note": note}
    row.update(_mlx_mem())
    row.update(_sys_mem())
    return row


def _logfile() -> Path:
    """Where the memlog CSV lives. config memlog.path, else next to the eye log."""
    p = config.get("memlog", "path")
    if p:
        return Path(str(p)).expanduser()
    # default: the config dir (~/.config/openiris). Set memlog.path to relocate (e.g.
    # ~/.iris/ alongside the runtime log).
    return Path("~/.config/openiris/memlog.csv").expanduser()


def _append(row: dict) -> None:
    fp = _logfile()
    fp.parent.mkdir(parents=True, exist_ok=True)
    new = not fp.exists()
    with fp.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


_sampler_started = False


def start_sampler(interval_s: int | None = None) -> None:
    """Start ONE background daemon thread that appends a memlog row every interval_s.
    Idempotent (a second call is a no-op). Runs INSIDE the eye process so mlx_active
    is the real model footprint. interval_s None → config memlog.interval_s (default
    300s = 5min). Best-effort: a sampling error logs once, never crashes the eye."""
    global _sampler_started
    if _sampler_started:
        return
    if interval_s is None:
        interval_s = int(config.get("memlog", "interval_s") or 300)
    if interval_s <= 0:                     # 0/negative disables it
        print("  openiris.memlog: sampler disabled (interval_s<=0)", file=sys.stderr)
        return

    def _loop():
        # one row at startup (the cold baseline), then every interval.
        while True:
            try:
                _append(snapshot())
            except Exception as ex:
                print(f"  openiris.memlog: sample failed ({type(ex).__name__}: "
                      f"{str(ex)[:120]})", file=sys.stderr)
            time.sleep(interval_s)

    t = threading.Thread(target=_loop, name="openiris-memlog", daemon=True)
    t.start()
    _sampler_started = True
    print(f"  openiris.memlog: sampler started (every {interval_s}s → {_logfile()})",
          file=sys.stderr)


def _fmt_snapshot(s: dict) -> str:
    """Human one-shot summary for the CLI."""
    def g(k):
        v = s.get(k)
        return f"{v:.2f}" if isinstance(v, (int, float)) else "n/a"
    lines = [
        f"OpenIris memory snapshot  ({s.get('iso')})",
        f"  hardware total:      {g('hw_total_gb')} GB",
        f"  --- the eye (MLX unified mem, in-process truth) ---",
        f"  mlx active:          {g('mlx_active_gb')} GB   (the resident model footprint)",
        f"  mlx peak:            {g('mlx_peak_gb')} GB   (max since boot — catches inference spikes)",
        f"  mlx cache:           {g('mlx_cache_gb')} GB   (reclaimable pool)",
        f"  proc rss (ps):       {g('proc_rss_gb')} GB   (UNDER-reports MLX — for reference)",
        f"  --- the box ---",
        f"  system wired:        {g('sys_wired_gb')} GB",
        f"  system active:       {g('sys_active_gb')} GB",
        f"  system compressed:   {g('sys_compressed_gb')} GB",
        f"  system free:         {g('sys_free_gb')} GB",
        f"  swap used:           {g('swap_used_gb')} GB   (>0 = working set exceeded phys RAM)",
    ]
    return "\n".join(lines)


def main() -> None:
    """CLI: `python -m openiris.memlog` → one-shot snapshot to stdout.
    `python -m openiris.memlog --append [note]` → also write a row to the memlog."""
    args = sys.argv[1:]
    note = ""
    do_append = False
    if args and args[0] == "--append":
        do_append = True
        note = args[1] if len(args) > 1 else ""
    s = snapshot(note=note)
    print(_fmt_snapshot(s))
    if do_append:
        _append(s)
        print(f"\n(appended to {_logfile()})")


if __name__ == "__main__":
    main()
