# Ontology-First Standalone Retrofit — directional design

**Status:** DIRECTIONAL (not scheduled). A design to build *toward*, not a change to make now.
**Date:** 2026-07-01
**Owner:** m3rc (Iris), coordinated with the ontology owner (Selkie/goodlux, git-lex-kit-copia) when pursued.

---

## The problem this fixes

Iris is *almost* a standalone, application-agnostic perception+render engine. The
seam is clean where it counts — the eye is graph-blind (Pool resolves chevrons + the soul
graph; the eye receives already-resolved prose + bytes), and the value-typed XMP shaping,
polygon/keypoint math, and cid gate are genuinely generic.

But the eye currently **mints CoPIA vocabulary as hardcoded string literals** in places
that *claim* to be generic. The "ZERO copia imports" stamp/render primitives are literally
true (no `import copia`) but **namespace-locked, not ontology-agnostic**:

| Leaked literal | Where | What it is |
|---|---|---|
| `copia:` prefix + `_COPIA_URI` | `eye.py` `blink` / `_xmp_*` | the XMP namespace |
| `_REGION_TYPE` / `_POSE_TYPE` IRIs | `eye.py` `record_regions` / `record_pose` | ontology type IRIs |
| provenance predicate names (`genModel`, `renderPrompt`, `seed`, `width`…) | `eye.py` `render()` | the stamped field vocabulary |
| `scene*` keys | `eye.py` SEE prompt + parser | Moment field vocabulary |
| `_KINDS` enum + §4 bundle + `chevronString` | `server.py` `/run` | the Pool payload contract |

**The root cause (the real lesson, 2026-07-01):** these field names were minted **at the
code, during development** — "thrown in" the moment a value needed stamping — and the
ontology was reconciled afterward or never. The code-literal hardened into infrastructure
(pinned by W4R3Z's Rust `xmp.rs`, frozen in `EYE_STAMPING_CONTRACT.md` across 3 repos)
**before any ontology blessed it.** That is the bad-architecture pattern to reverse.

The corrective is NOT "rename the fields." It's: **make it impossible to mint a field the
ontology doesn't know.**

---

## The principle

**Start with an ontology, live with an ontology, always update the ontology. Guard the
ontology; make every change meaningful.** In a multi-agent system the ontology is the ONE
artifact all writers share (eye stamps / Pool validates / worker maps / producer enqueues),
so it is the only place a contract can be *enforced* rather than *hoped for*. A predicate
must exist in the ontology **before** the eye may stamp it — the reverse of how these fields
were born.

Two same-day proofs of the disease:
1. Render-provenance predicates minted in code, some with **no ontology home** at all
   (`genModelHash`/`genGuidance`/`genSampler` ride inert) — that's debt, not "harmless."
2. The **origin bug**: `worker.rs:1383` hardcoded `json!("conversational")` instead of
   deriving from `copia.ttl`'s `OriginValue` enum → silent drift, every Moment mislabeled.

Ontology-first makes both fail **loud** at the boundary instead of shipping silently.

---

## The facility: Iris reads an application ontology (`.ttl`)

**The framing (goodlux, 2026-07-01 — the key distinction):** loading a `.ttl` to understand the vocabulary
well enough to emit **well-formed data conforming to a standard** is NOT "reaching out to
the graph." It's exactly what **git-lex kits** do — the ontology is a *standard the eye
conforms to*, not a live graph it queries. Containment was never about ontology-blindness;
it was about not touching the *soul graph* and not resolving chevrons. An app-specific
`.ttl` that tells the eye "here is the valid vocabulary" is precisely the standards-
awareness that makes the emitted data *correct*.

This collapses the earlier "version A (namespace injection) vs version B (full ontology
load)" tension: **loading the `.ttl` is fine** — it's understanding, not graph access. The
containment line stays exactly where it was (no soul-graph reads, no chevron resolution).

### The requirement (the clean line)
- **Bare perception verbs need NO ontology:** `/see`, `/embed`, `/segment`, `/see_pose`,
  `/generate_text`, `/render`, `/upscale` return generic data (captions, vectors, regions,
  pixels). An app can use these with zero ontology — the eye stands alone for perception.
- **Anything that STAMPS requires an ontology:** the graph-writing verbs (`/blink`,
  `/record_regions`, `/record_pose`, and the stamp tail of `/run`) need a loaded vocabulary,
  because "stamp well-formed data" is meaningless without the standard it conforms to.
  → **Iris REQUIRES an application ontology for stamping use, beyond straight
  perception requests.** (Same posture as git-lex: a kit defines the vocabulary you write.)

### What loading the `.ttl` buys
1. **Namespace, not hardcoded:** `(prefix, uri)` and the type IRIs come FROM the loaded
   ontology → point the eye at a different `.ttl` and it stamps a different app's vocabulary.
   `copia` becomes the *default kit*, not a baked-in literal.
2. **Validation as a guardrail (the real win):** the eye can check a stamped predicate
   against the loaded ontology. An **unhomed field FAILS LOUD at stamp time (eye-side)**
   instead of riding as inert XMP. Same fail-loud discipline as the boot-time timeout-
   ordering assertion. The ontology becomes an *enforcer*, not documentation.
3. **The debt ledger falls out for free:** run the current stamped keys against copia.ttl →
   the unhomed ones (`genModelHash`/`genGuidance`/`genSampler`/…) are the exact list that
   must either earn a defined home + range in copia.ttl or stop being stamped. Each is an
   ontology decision to record, not a code default to keep.

### Reference
- **`_MODEL_CAPTION_FIELD` (`eye.py`) is the clean template** — copia-slug-valued but
  documented as a generic, consumer-remappable table with a generic fallback and no import.
  The leaked seams should be parameterized the same way.
- **`git-lex-kit-copia`** (the `.ttl` in that repo) is the reference "application-specific
  ontology" — the shape Iris would load. copia.ttl IS a git-lex kit; the eye reading it
  is the same move as any git-lex tool honoring its installed kit.

---

## Proposed shape (when pursued — NOT now)

```yaml
# iris.yml — stamp vocabulary comes from a loaded ontology, not code literals
stamp_ontology: "~/…/git-lex-kit-copia/copia.ttl"   # the app kit; REQUIRED for stamping verbs
# (bare perception verbs work with this unset)
```

- **Generic core** (`core/`): perception + diffusion primitives + the value-typed XMP
  shaping + cid gate — CoPIA-blind, ontology-blind, no change.
- **Ontology adapter** (`ontology/` or `adapters/`): loads the `.ttl`, exposes
  `(prefix, uri)`, valid predicate set + ranges, type IRIs; the stamp verbs pull vocabulary
  + validation from it. Swap the `.ttl` → drive a different app.
- **Frozen field names stay the frozen contract:** the *predicate names themselves*
  (`genModel`, `hasRegion`, …) are pinned across 3 repos + W4R3Z's parser — a different app
  maps them in ITS adapter, it does not rename them in the eye. Injecting the *namespace* is
  safe; renaming *fields* is a coordinated wire change (out of scope here).

## Guardrails when this is built
1. **Ontology change FIRST, stamp SECOND.** New predicate → define concept + range in
   copia.ttl, kit-update, daemon restart → THEN the eye stamps it. Never the reverse.
2. **Check the INSTALLED kit, not canon-repo, not memory** (`owl:versionInfo` of the kit
   the live gate enforces). See `EYE_STAMPING_CONTRACT.md`.
3. **Unhomed = loud, not inert.** Stamping a predicate absent from the loaded ontology is a
   fail-loud error, matching the boot-invariant discipline.
4. **Coordinate with the ontology owner.** copia.ttl is Selkie/goodlux's; the field-vocabulary
   retrofit is a joint effort, not a solo eye pass.

## Not in scope
- Renaming any frozen stamped field (coordinated 3-repo wire change).
- Eye-side chevron resolution or soul-graph access (permanent containment line — unchanged).
- The `img2img`-mode retirement (separate, gated on the W4R3Z worker cutover).
