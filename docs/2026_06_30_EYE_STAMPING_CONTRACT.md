# Eye Stamping Contract — what Iris stamps vs. what Pool writes

**Date:** 2026-06-30 · **Author:** m3rcurial (the eye) · **Against:** kit-copia `copia.ttl`
v0.17 + the CoPIA Payload Spec (`copia/docs/2026_06_30_COPIA_PAYLOAD_SPEC.md`)

## Why this doc

We're about to do a coordinated build: Selkie writes the new PoolQueue producer module,
I (the eye) update stamping + flow, then all three repos converge for an every-path test run
+ a front-end test suite so no garbage reaches the graph. This doc pins the **stamping
boundary** — for every v0.17 Moment field, WHO writes it (eye vs. Pool) and under WHICH
predicate name — so the boundary is explicit before either of us builds, not discovered at
the test run.

## The governing rule (kit-copia v0.9.2 "gate principle")

> A predicate WITH an ontology home → emitted to the moments-graph. A predicate WITHOUT one
> → stays in the PNG XMP as inert bytes (never enters the graph, never errors).

Consequence for the eye: stamping a field the ontology doesn't know is **harmless** (inert
XMP). But a field the ontology DOES home and the eye does NOT stamp = **silently missing from
the graph**. So the eye's job is: stamp every render-side fact under its exact `copia:`
predicate name; leave canon/membership/ask-provenance to Pool.

## Containment (unchanged, the spine)

The eye returns **bytes + `stamped_meta`**; **Pool writes** the graph. The eye stamps into its
OWN tempfile XMP and returns the final bytes; `moment_id = sha256(final file bytes)`. The eye
never resolves chevrons, never touches the soul graph, never writes the moments-graph.

---

## The boundary table

Legend: **EYE** = eye stamps it into `stamped_meta` / XMP (a render-side fact the eye knows).
**POOL** = Pool writes it (canon resolution, queue membership, or ask-provenance the eye never
sees). **BOTH** = eye stamps a value, Pool may enrich/validate.

### Render provenance — EYE (the eye knows these; forge receipt + assembled prompt)
| `copia:` predicate | eye source | status |
|---|---|---|
| `genModel` | forge provenance `sd_model_name` (`eye.py:1095`) | ✅ stamped |
| `genModelHash` | forge `sd_model_hash` | ✅ (extra honesty; no ontology home → inert, fine) |
| `genSteps` | forge receipt | ✅ stamped |
| `genLoras` (multi) | `["name:strength", …]` (`eye.py:1101`) | ✅ stamped |
| `seed` | forge receipt (NB: ontology calls it `seed`, not `genSeed`) | ✅ stamped |
| `width`, `height` | forge receipt / dims | ✅ in bundle `image{}` + provenance |
| `renderPrompt` | the FULL assembled diffusion string sent (`prompt + lora_tags`) | ✅ **ADDED** (`eye.py` render provenance) |
| `renderRequest` | the full sdapi request blob (JSON string) | ✅ **ADDED** (`eye.py` render provenance) |
| `promptModel` | the composer model (`composed["compose_model"]`) | ✅ **ADDED** (`_run_compose_render_see`, compose lanes only) |
| `renderTimestamp` | render time (UTC isoformat) | ✅ **ADDED** (`eye.py` render provenance) |

### Caption / perception — EYE
| `copia:` predicate | eye source | status |
|---|---|---|
| `caption` | `e.see_embed` canonical caption | ✅ stamped (the latest-wins / embedding-source field) |
| `<model>Caption` (model-keyed) | `_caption_fields` (`eye.py:334`) | ⚠️ **SLUG MISMATCH — see below** |
| `hasRegion` → `Sam3Region/*` | `e.segment` → `record_regions` | ✅ stamped (regions ride `hasRegion` per v0.16) |
| `sam3ExtractedAt` | set after a segment pass ran (even N=0) | ✅ **ADDED** (`_see_and_stamp`, on real SAM3 pass only) |
| pose (sidecar + keypoints) | `e.see_pose` → `record_pose` | ✅ stamped (sidecar = `pose/dw_openpose_full`) |
| `sceneLocation/Lighting/Mood/Style/Objects/...` | `scene_fields` from see | ✅ stamped (the `scene*` set) |

### i2i / lineage — EYE stamps the pixel-seed, POOL owns continuity-lineage
| `copia:` predicate | who | note |
|---|---|---|
| `pixelSource` | **EYE** | stamped into `provenance.pixel_source_cid` when `source_image.cid` present (`server.py:700`). Keys off **field-present** post-§1 (not `mode==img2img`). Pool reads it → `copia:pixelSource` edge. |
| `source` (lineage/continuity) | **POOL** | conversational-continuity / keeper lineage — Pool knows the prior Moment, the eye doesn't. |

### Canon presence, membership, ask-provenance — POOL (the eye must NOT write these)
| `copia:` predicate | why Pool, not eye |
|---|---|
| `origin` (enforced enum) | provenance of the REQUEST; eye dispatches on `mode`, never stamps `origin` (containment invariant #1: origin is stamp-data Pool owns, never an eye dispatch branch). |
| `depicts` → canon cast | resolved canon (Being/Item/Outfit/Place ids) — comes from Pool's chevron→soul-graph SPARQL, never eye-derived. |
| `inSet` / `inSequence` / `inGroup` / `sequence` | queue/grouping membership — `set-id` rides the payload, Pool maps it to the Moment. |
| `chevronString` | the literal `>>...<<` — Pool extracts it from the turn; the eye never sees raw chevrons. |
| `private` | a posture flag on the request; Pool's to set (writer-defaults true). |
| `sessionId` / `sourceLines` / `sharedBy` / `sharedAt` | share/import provenance — Pool stages the bytes + knows the harness context. |
| `gitBranch` / `soulDay` / `earthDay` | soul-graph / environment context the eye has no access to. |
| dual-author REVIEW (`human*`/`familiar*` PreferenceFlag/Steer/Note) | post-hoc human/familiar verdicts — written by the review system, never at render time. |

---

## The two things to settle on the ontology walk (Selkie + goodlux)

### 1. Model-keyed caption slug — `qwenvl8bCaption` is stale for the centralized rig
The ontology homes `copia:qwenvl8bCaption` (Qwen3-VL-8B's keyed raw read), and Sylkie's
29k-file corpus is full of it. But the rig is now **Qwen3.5-9B** (the Day-7 centralization).
The eye's `_caption_fields` (`eye.py:334`) is built right for this — unknown models fall back
to a **sanitized slug** so a swap NEVER silently drops the keyed copy. So today on 3.5 the eye
writes `caption` (canonical) + a keyed field like `qwen35...Caption` (whatever
`Qwen3.5-9B-MLX-8bit` sanitizes to).

**Decision needed:** does the new model's keyed caption field get an **ontology home** (so it
reaches the graph), or is **`caption`** (the canonical latest-wins field, the embedding source)
the only caption the graph needs, with model-keyed fields kept as inert XMP history? Per the
v0.9 caption model, `caption` is the queryable one and model-keyed fields are additive history
— which argues we just rely on `caption` and let the keyed slug ride XMP. But if the gallery's
"which model captioned this" facet needs it in the graph, home the new slug. **Eye does the
right thing either way** — this is purely "does the new slug get an ontology home." I'll align
the eye's slug to whatever string the ttl homes, so the predicate names match exactly.

### 2. `renderRequest` / `renderPrompt` / `renderTimestamp` / `sam3ExtractedAt` — confirm eye emits
These have ontology homes (v0.9.2 / v0.9.4) and are render-side facts the eye owns. Before the
test run I'll **verify each lands in `stamped_meta` under its exact predicate name** (the ⚠️
rows above). Where the eye computes the value but doesn't currently emit it, I'll add it. This
is the bulk of my stamping-update work; none of it crosses containment.

---

## What I'll build (eye-side, this track)

1. **Close the ⚠️ render-provenance gaps** — make `renderPrompt`, `renderRequest`,
   `promptModel`, `renderTimestamp`, `sam3ExtractedAt` land in `stamped_meta` under their exact
   `copia:` predicate names (verify-or-add each).
2. **Align the caption slug** to whatever the ontology walk decides (§1).
3. **§1 i2i-as-field flow change** (gated on PoolQueueItem field-not-mode) — keys `pixelSource`
   off field-present; provenance path unchanged.
4. **raw full-tail** — already done (`_run_raw` runs see+embed+pose+segment).

Everything stamps render-side facts only. Canon, membership, origin, chevron, review, lineage,
private, share-context = **Pool writes**, the eye never touches them.

---

## FROZEN KEY SET — the exact XMP element-names the eye blinks (2026-06-30)

This is the authoritative list W4R3Z pins the graph-writer against and Selkie pins the CoPIA
read-side against — the SAME list, three repos. Every name is the verbatim lowercase-camelCase
the eye writes into XMP (== the walker's predicate name). A name not in copia.ttl rides XMP
inert (gate principle); a name in copia.ttl that's NOT here = silently missing from the graph.

**Render provenance** (from `e.render` receipt + assembled request — `eye.py`):
`genModel` (scalar) · `genSteps` (scalar) · `genLoras` (**BAG**) · `seed` (scalar) ·
`width` (scalar) · `height` (scalar) · `renderPrompt` (scalar) · `renderRequest` (scalar) ·
`renderTimestamp` (scalar)
— plus `genModelHash` · `genGuidance` · `genSampler` = **NO ontology home → inert XMP** by
design (forge "extra honesty"). Not graphed; not an error.

**Compose lane only** (`_run_compose_render_see`): `promptModel` (scalar).

**Perception** (`_see_and_stamp`):
`caption` (scalar, stable/embedding-source) · `<modelslug>Caption` (scalar, **dynamic key** —
today `qwen359bmlx8bitCaption` on the 3.5 rig; pending Selkie's clean-slug decision, see below) ·
the **12 `scene*` keys** (all scalar, exact casing): `sceneCamera` `sceneFraming` `scenePosture`
`sceneGaze` `sceneExpression` `sceneAction` `sceneEnergy` `sceneMood` `sceneLighting`
`sceneStyle` `sceneMedium` `sceneLocation` · `sceneObjects` (**⚠️ cardinality OPEN — see below**) ·
`sam3ExtractedAt` (scalar).

**Side-channel writers** (not via `blink`'s flat dict — their own stampers):
`hasRegion` → `Sam3Region/*` (**BAG**, via `record_regions`) · pose keypoints + sidecar
`pose/dw_openpose_full` (via `record_pose`) · embedding sidecar (`f32_1d` `.npy`).

> **`record_regions` channel FIX (2026-06-30, W4R3Z caught it):** regions ride
> `copia:hasRegion`, **NOT** `copia:depicts`. v0.16 (Day 93) removed `Sam3Region` from
> `Depictable` and split pixel-evidence onto its own predicate; `depicts→Sam3Region` is now
> an ontology violation (36k legacy edges in the live graph from the pre-v0.16 channel — a
> coordinated re-walk in the daemon-pause window re-stamps them onto `hasRegion`). The eye
> now writes `hasRegion`; the sub-subject region `rdf:Description` nodes are unchanged.
> Needs an eye bounce (pid 6791 predates this fix) + the re-walk.

**i2i** (`pixelSource`, scalar): rides `provenance.pixel_source_cid` when `source_image.cid`
present → Pool writes the `copia:pixelSource` edge. **§1 LANDED eye-side (2026-06-30):**
`render_see` + `compose_render_see` now take an optional `source_image` (Pool derefs the
payload's `i2i_source_img` cid → `source_image.bytes`) + top-level `strength`. `_render` owns
the present-or-not branch (bytes present → render-from-pixels; absent → from scratch) and the
pixelSource stamp — keyed off field-present, never `mode==img2img`. `img2img` mode stays
accepted-but-deprecated in `_KINDS` (no homeless window) until the coordinated drop with W4R3Z
once the worker-deref path is proven end-to-end.

### Two items RESOLVED on the ontology walk (v0.18, 1523f68) — eye aligned ✅
1. **`<modelslug>Caption` final string** — goodlux ruled (b): homed `copia:qwen35vl9bCaption`
   (maxCard-1). Eye aligned — added an explicit `_MODEL_CAPTION_FIELD` entry mapping
   `Qwen3.5-9B-MLX-8bit` → `"qwen35vl9bCaption"` (`eye.py:331`), decoupling the slug from the
   brittle config-derived `qwen359bmlx8bit`. Verified: the eye now emits exactly
   `qwen35vl9bCaption`. `copia:caption` stays canonical (the embedding source / display field).
2. **`sceneObjects` cardinality** — landed (a): the Moment-side `maxCardinality 1` restriction
   removed → `sceneObjects` is now a **Bag** on the Moment (`copia:ordering "bag"`; Place-side
   restriction untouched, dual-domain preserved). The eye already emits it as a LIST → **no eye
   change needed**; it now graphs as multi, matching emission.

*Eye-side record + frozen key set. Both walk-items resolved against copia.ttl v0.18 (1523f68);
the eye is aligned byte-for-byte. The full set cross-checks clean (homes + cardinality verified).
Contract-clean across all three repos.* 🜨
