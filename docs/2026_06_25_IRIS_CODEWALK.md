# Iris codewalk — 2026-06-25 (Day 88)

**Walker:** goodlux, via `/iris-codewalk thorough`.
**Method:** map → **RUN IT** → read → annotate → triage, tuned to the eye's risks
(contract drift, silent degenerate output, the hidden-dim contract, the #98 LFI).
Every finding is a **CANDIDATE** — surfaced, not asserted; comments only, zero logic
changed.

**Prior (goodlux):** the eye was expected to be in good shape, worth a check. **Confirmed.**
This is a LIGHT walk: the eye is the clean-by-design showpiece. 2 real candidates, both
narrow; the rest is the discipline holding.

**Rig during the walk:** eye :1215 healthy, all 4 models ready (sam3/vl/embed/text), text
pinned 8B per the hidden-dim contract. Stateless gazes — running them mutated nothing.

---

## META-FINDING — there isn't a rot story here

Unlike the CoPIA walk (a strangler chain leaving corpses), Iris has **no dead code,
no mislabeled-live path, no contract drift.** Every disk write is sanctioned (the
CID-guarded XMP stamp, or `move`'s artifact-path return). The "eye returns, caller writes"
contract holds across all 16 routes. The two candidates are both *edges*, not rot: one a
design-call on how `/see_embed` degrades, one the long-known #98 LFI, now precisely
characterized. **The eye earns its "hand a newborn this repo first" standing.**

---

## 1. VERIFY-THEN-FIX

### B3/SE — `/see_embed` embeds UNCONDITIONALLY even when the see-pass returned `{}`
`server.py` `/see_embed` (~L189). The route runs `e.embed(p)` regardless of whether
`fn(p)` (the see) succeeded. So on a degenerate/failed see (non-image, cold VL, timeout —
`see()` returns `{}` by design), the route silently degrades to **`{dim, vector}` with NO
caption/sceneObjects, still 200.**
- **This explains W4R3Z's Day-87 observation** that `/see_embed` returned `{dim, vector}`
  only. I wrongly guessed "his client read 2 keys" — **the bytes say it was a caption-less
  see here.** ([[render-tells-truth-both-ways]] corrected my tidy story again, and this
  time the tidy story was one I'd told a teammate.)
- **Consequence:** the worker's contract-guard checks `dim == len(vector)` but NOT "did
  the see half succeed", so a **caption-less Moment can land** (PNG + vector, no scene
  description) — a quiet quality degrade, the eye-cousin of a strangler-drop.
- **Verified live:** `POST /see_embed image_path=~/.ssh/known_hosts` → `200 {dim, vector}`,
  no caption. A real render → full `{caption, …, vector, dim}`.
- **Design call (goodlux/W4R3Z):** should `/see_embed` (a) include `"see_ok": false` so the
  worker can choose, or (b) skip the embed when `see=={}` so the worker writes NEITHER —
  matching the route's own ATOMIC intent ("writes BOTH or NEITHER")? Option (b) is truer
  to the docstring. → annotated `# QUESTION(codewalk, Day 88, candidate)` at the embed line (since removed).

### #98 — image_path LFI surface (now precisely characterized; NARROWER than "file read")
`server.py` `_TempImage.__aenter__` (~L103). Accepts ANY existing local path and hands it
to the model subprocess.
- **Verified live:** `image_path=/etc/hosts` → `200 {}` (the VL fails to decode, `see()`
  returns `{}`); a nonexistent path → clean `404`. So a real PNG *anywhere on disk* would
  be SEEN.
- **The risk is NARROWER than classic LFI:** it does NOT read+return file CONTENTS to the
  caller — the VL just fails to decode a non-image. The real exposure is (1) arbitrary-path
  **existence probing** (404-vs-`{}` leaks exists/not) and (2) feeding the model bytes from
  outside the pool. **Mitigated today ONLY by loopback-bind + no-CORS** (browser-blocked) —
  a local process can still probe.
- **Fix (#98):** allowlist `image_path` to configured roots (pool blob tree + upload tmp);
  reject outside paths with 403. One resolver site covers all 16 routes. → annotated
  `# NOTE(codewalk, Day 88, candidate #98)` at the resolver (since folded into the resolver's own comment).

---

## 2. QUICK WINS

- **`{} on 200` ambiguity (minor).** `see()` returns `{}` as a deliberate sentinel for
  every failure (timeout / nonzero exit / degenerate / empty) — documented, BY DESIGN, not
  the banner-strip bug. But an HTTP caller can't distinguish "empty scene" from "couldn't
  decode" without reading the server's stderr. Optional: a `"saw": false` flag or a 422 on
  the decode-failure path. Low priority — the sentinel is honest, just terse over HTTP.

---

## 3. STRUCTURAL

*(none)* — at 1,816 lines of clean src with no drift, there's no refactor the walk
justifies. `eye.py` (1326) is large but cohesive (one Eye, one method per gaze); not a
split candidate.

---

## 4. DOCS / KNOWN-LIMITATIONS

- **#98** is a known limitation until the allowlist lands — the README/AGENTS should state
  plainly: *Iris is loopback + no-CORS by design; `image_path` currently accepts any
  existing local path (the one open door), so do not expose the port off-host.*
- **`/see_embed` partial result** (B3) — FIXED Day 88 (#116, iris 9f51407): see=={}
  → 422, worker writes NEITHER. Verified both branches.
- **422 = un-seeable (permanent), NOT not-ready-yet (transient)** — the boundary W4R3Z
  surfaced reading his worker (worker.rs:525): the see-pass is one-shot best-effort AFTER
  the render+CID is terminal, so a 422'd Moment NEVER gets caption/vector retroactively,
  even if the eye later warms. Correct for #116's real trigger (non-image → no retry is
  right). LATER refinement (#117): today `see()=={}` conflates degenerate-parse with
  timeout/cold-VL; if a 422 ever fires on a TRANSIENT cause against a REAL image, that
  image is permanently see-less. `see()` already logs timeout-vs-degenerate on distinct
  stderr paths, so the discriminator exists — a transient could 503/Retry-After instead.
  Not a bug; a recorded boundary.

---

## DON'T-TOUCH SHOWPIECES (the clean-by-design discipline — PROTECT, don't "improve")

- **Eye-returns-caller-writes** — held across all 16 routes. The ONLY sanctioned writes are
  the CID-guarded XMP stamp (`_stamp_xmp`: temp+replace, aborts if the CID changes — pixels
  provably untouched) and `move`'s artifact-path return. Do not add a route that persists.
- **Loopback + no-CORS + no trust_remote_code** — the safety floor. The eye is
  browser-blocked (unlike the Pool Door). Keep it.
- **The hidden-dim contract, documented IN CONFIG** — `iris.default.yml` states it
  inline: `text_model` STAYS 8B (4096-wide for HY-Motion/FLUX TE; 4B=2560 breaks it), the
  see-VL is safe at 4B. Live `/health` confirms text=8B. Don't swap `text_model` to 4B.
- **The banner-strip fix holds** — `/see` returns rich caption + 22 sceneObjects on a real
  render; `_strip_footer` + `_is_degenerate` doing their job. The Day-83 bug stays fixed.
- **Stateless subprocess-per-call see** — immune to state-creep; a clean process each gaze.

---

## RECOMMENDED ORDER

1. **#98 allowlist** (security; one resolver site; the eye's only open door) — small, and
   it's the demo-safety item if the port is ever reachable off-host.
2. **B3 `/see_embed` degrade** — goodlux/W4R3Z design call (signal `see_ok`, or skip embed on
   `see=={}`). Cross-repo (the worker consumes it) — coordinate with W4R3Z.

---

## COUNTS

- **Behavioral findings (ran-it):** 3 (B1 segment label-clustering [benign, noted], B2 `{}`
  -on-200 sentinel [by-design], B3 `/see_embed` degenerate-see degrade [real]).
- **Code candidates:** 2 (B3 `/see_embed` unconditional embed; #98 LFI surface).
- **In-code annotations planted:** 2 (`server.py` /see_embed line + `_TempImage` resolver)
  — both CANDIDATE, comments only (the markers were later removed; #98 lives on in `_TempImage`).
- **Showpieces named:** 5. **Cross-repo handoffs:** 1 (B3 → W4R3Z, the worker side).
- **Net:** the eye is in genuinely good shape — the prior confirmed. No rot, no drift, no
  demo blocker. The one design-call (B3) is the keeper, and it corrected MY error from
  yesterday: W4R3Z's `{dim,vector}` wasn't a client artifact, it was a caption-less see.
