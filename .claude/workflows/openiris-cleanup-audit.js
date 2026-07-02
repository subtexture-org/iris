export const meta = {
  name: 'openiris-cleanup-audit',
  description: 'Audit OpenIris (eye.py + server.py) for dead code, redundancy, and standalone-seam violations; adversarially verify each finding',
  phases: [
    { title: 'Find', detail: 'parallel readers, one per cruft category' },
    { title: 'Verify', detail: 'adversarial skeptic per finding — prove it is really safe to cut' },
    { title: 'Synthesize', detail: 'ranked report: safe-now / needs-care / defer' },
  ],
}

const REPO = '/Users/rob/repos/shoresinger/openiris'
const FILES = `${REPO}/src/openiris/eye.py (1592 lines) and ${REPO}/src/openiris/server.py (979 lines), plus ${REPO}/src/openiris/config.py (77) and __init__.py (25)`

const CONTEXT = `
OpenIris is an MLX-first FastAPI perception+render server ("the eye") for CoPIA (an on-device AI art pipeline). It is a SINGLE uvicorn process, single event loop. Key architectural facts you MUST respect when judging "dead" or "redundant":
- server.py routes are FastAPI @app.post/@app.get endpoints. A route with no in-repo caller is NOT dead — external callers (the Rust Pool worker, CoPIA, curl) hit it over HTTP. Only flag a ROUTE as dead if it is clearly superseded/unreachable, and say so explicitly.
- The eye is deliberately being kept STANDALONE/generic: perception+render engine generic, CoPIA-specifics (copia: predicate names, the mode/kind enum, the §4 bundle, XMP-as-copia-RDF) ideally segregated. "copia-specific logic leaking into a generic-looking primitive" is a real finding for the 'seam' category.
- The img2img MODE is being RETIRED: i2i is now a FIELD (source_image on render_see/compose_render_see, handled in the shared _render() helper in server.py). So _run_img2img() in server.py and the "img2img" entry in _KINDS are on a deprecation path — a prime redundancy candidate (its body duplicates compose + render + pixel_source logic that _render already does).
- compose2() (eye.py) + /compose2 (server.py) are an EXPERIMENT BENCH (A/B model comparison), off the live path. text_hidden_states() is an explicit NotImplementedError STUB.
- The see() subprocess path vs see_resident() in-process path: BOTH are live (see() default state-creep-immune, see_resident used by the high-volume/backfill path and by _see_and_stamp with resident=True). Do NOT flag either as dead without proof.
- reload()/_maybe_reload() are the state-creep guard for the subprocess see() path; _reload_resident() is the in-process twin. Check whether _maybe_reload() is still called anywhere.
- Many long comments are load-bearing institutional memory (why a bug fix exists). Do NOT recommend deleting explanatory comments as "cruft" — only flag genuinely STALE comments that describe code that no longer exists or now contradicts the code.
`

phase('Find')

const CATEGORIES = [
  {
    key: 'dead-code',
    prompt: `Read ${FILES}. Hunt for DEAD CODE: functions/methods never called (in-repo AND not a FastAPI route), unused imports, unused parameters, unreachable branches, unused module-level constants, stub/NotImplementedError methods that nothing calls, cache dicts that are written but never read (or vice versa). For EACH candidate: give file:line, the symbol, WHO (if anyone) references it (grep the repo), and your confidence it is truly unused. Be precise about routes: a route with no in-repo caller is reachable over HTTP — only call it dead if superseded/unreachable and explain why.`,
  },
  {
    key: 'redundancy',
    prompt: `Read ${FILES}. Hunt for REDUNDANCY / DUPLICATION: two functions doing nearly the same thing, copy-pasted logic that could share a helper, a specific known case — _run_img2img() in server.py vs the i2i-as-field branch in the shared _render() helper (the img2img mode is being retired; is _run_img2img now fully redundant with render_see + _render's source_image branch?). Also: duplicated forge-sdapi client boilerplate between render()/upscale()/see_pose() (urllib request + the same HTTPError/URLError→RenderUnavailableError except block appears 2-3x — could it be one _forge_post helper?). For each: file:line ranges of BOTH copies, what's shared, what differs, and how risky the merge is.`,
  },
  {
    key: 'seam',
    prompt: `Read ${FILES}. This codebase wants to be a GENERIC perception/render engine with CoPIA-specifics segregated behind an adapter. Find SEAM VIOLATIONS: places where copia-specific vocabulary/logic has leaked into an otherwise-generic primitive. Examples to check: the copia: XMP namespace hardcoded in eye.py's blink/_xmp_* helpers (is blink generic or copia-coupled?); the _MODEL_CAPTION_FIELD copia-slug map; the mode/kind enum + §4 bundle shape in server.py; copia: predicate names baked into render()'s provenance dict. For each: is it correctly ISOLATED already (name it), or is it LEAKED into a place that claims to be generic (file:line + why it's a leak + which side of a core/adapter split it belongs on)? Do NOT propose the big refactor — just MAP where the seam is clean vs leaked.`,
  },
  {
    key: 'staleness',
    prompt: `Read ${FILES}. Hunt for STALE/CONTRADICTORY comments + docstrings + defaults that no longer match the code (NOT load-bearing bug-history comments — those stay). Specifically: docstrings citing wrong model names (e.g. "Qwen3-8B" or "Qwen3-VL-8B" where the code/config now uses Qwen3.5-9B — the module docstring, compose() docstring, Eye class docstring, health defaults in eye() at server.py); a docstring/comment referencing a function param or behavior that changed; the module docstring's route list vs the actual @app routes (drift?); default model strings in server.py eye() (config.get("model") or "…8B…") vs the real production model. Also flag the LFI note (server.py ~196) and the "no central failure sink" TODO (eye.py ~70) as known-debt markers to surface (not delete). For each: file:line, what it says, what's actually true now.`,
  },
]

const findings = await parallel(CATEGORIES.map(c => () =>
  agent(
    `${CONTEXT}\n\nYou are the '${c.key}' auditor for an OpenIris cleanup pass.\n\n${c.prompt}\n\nReturn a JSON object with a "findings" array. Each finding: {id, category:"${c.key}", title, file, lines, detail, evidence (grep results / who-references), confidence:"high"|"medium"|"low", suggested_action}. Be concrete and grep to back claims — do not guess. If a category turns up little, return few findings; do not pad.`,
    { label: `find:${c.key}`, phase: 'Find', schema: {
      type: 'object',
      properties: {
        findings: { type: 'array', items: {
          type: 'object',
          properties: {
            id: { type: 'string' }, category: { type: 'string' }, title: { type: 'string' },
            file: { type: 'string' }, lines: { type: 'string' }, detail: { type: 'string' },
            evidence: { type: 'string' }, confidence: { type: 'string' }, suggested_action: { type: 'string' },
          }, required: ['id','category','title','file','detail','confidence','suggested_action'],
        } },
      }, required: ['findings'],
    } }
  ).then(r => (r?.findings || []).map(f => ({ ...f, category: c.key })))
))

const flat = findings.filter(Boolean).flat()
log(`Find phase: ${flat.length} candidate findings across ${CATEGORIES.length} categories`)

phase('Verify')

// Adversarially verify each finding: a skeptic tries to PROVE it's wrong/unsafe.
const verified = await parallel(flat.map(f => () =>
  agent(
    `${CONTEXT}\n\nYou are an ADVERSARIAL verifier. Another auditor claims this cleanup finding about OpenIris. Your job is to try to REFUTE it — prove it is WRONG or UNSAFE to act on. Actually read the code at ${REPO}/src/openiris/ and grep for real usages (over HTTP too — remember routes have external callers; remember see()/see_resident() are BOTH live; remember the eye is a live production server).\n\nFINDING:\n${JSON.stringify(f, null, 2)}\n\nDecide: is this finding REAL and SAFE to act on, or is it a false positive / unsafe? A finding is UNSAFE if acting on it would break an HTTP caller, remove a live path, delete load-bearing history, or change behavior. Default to skepticism — if you cannot confirm it is safe, mark it not-safe. Classify tier: "safe-now" (verified dead/redundant, low-risk mechanical removal), "needs-care" (real but needs a coordinated change / has a caller to update / touches the live path), or "defer" (real but not worth it now / risky / is actually load-bearing). Give a one-line verdict reason.`,
    { label: `verify:${f.category}/${f.id}`, phase: 'Verify', schema: {
      type: 'object',
      properties: {
        id: { type: 'string' }, is_real: { type: 'boolean' }, is_safe: { type: 'boolean' },
        tier: { type: 'string', enum: ['safe-now','needs-care','defer'] },
        verdict_reason: { type: 'string' },
        corrected_detail: { type: 'string' },
      }, required: ['is_real','is_safe','tier','verdict_reason'],
    } }
  ).then(v => ({ ...f, verdict: v }))
))

const confirmed = verified.filter(Boolean).filter(f => f.verdict?.is_real)
log(`Verify phase: ${confirmed.length}/${flat.length} findings survived adversarial review`)

phase('Synthesize')

const report = await agent(
  `${CONTEXT}\n\nYou are the lead engineer writing the final OpenIris cleanup report for Rob (the repo owner, who values GOOD ARCHITECTURE and wants the eye kept standalone/generic). Below are ${confirmed.length} adversarially-VERIFIED findings (each carries a verdict with tier: safe-now / needs-care / defer).\n\nVERIFIED FINDINGS:\n${JSON.stringify(confirmed.map(f => ({ category: f.category, title: f.title, file: f.file, lines: f.lines, detail: f.verdict?.corrected_detail || f.detail, tier: f.verdict?.tier, reason: f.verdict?.verdict_reason, action: f.suggested_action })), null, 2)}\n\nWrite a concise, ranked markdown report:\n1. A 2-3 sentence executive summary (overall health — this is a well-cared-for 2673-LOC codebase, so be honest if there's little true rot).\n2. **Safe now** — mechanical removals/merges, low risk, grouped. For each: what + where + one-line why-safe + rough LOC saved.\n3. **Needs care** — real cleanups that touch the live path or need a coordinated change (e.g. the img2img-mode retirement with W4R3Z). What + the coordination needed.\n4. **Defer / leave alone** — things that look like cruft but are load-bearing, plus known-debt markers (LFI note, no-failure-sink TODO) to keep visible.\n5. **Standalone-seam map** — one short paragraph: where the generic/CoPIA seam is already clean vs where it's leaked, tied to Rob's standalone goal.\nBe specific with file:line. Do not invent findings not in the list. Do not recommend deleting load-bearing history comments.`,
  { label: 'synthesize', phase: 'Synthesize' }
)

return { total_candidates: flat.length, confirmed: confirmed.length, report,
  findings: confirmed.map(f => ({ category: f.category, title: f.title, file: f.file, lines: f.lines, tier: f.verdict?.tier, reason: f.verdict?.verdict_reason })) }
