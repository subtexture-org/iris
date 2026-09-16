# Iris Direct API — spec (v0.1)

**Status:** DRAFT for review. Two endpoints to start; the pattern, then grow.
**Date:** 2026-07-07
**Owner:** m3rc (Iris), with goodlux.

---

## 1. What this is (and is NOT)

Today the eye's HTTP surface is the **Pool contract**: Pool's worker calls `/run` (and the
granular `/render`, `/see_embed`, …) to produce Moments. Those endpoints are the
render/perception *pipeline* — driven by the worker, one Moment at a time.

The **Direct API** is a NEW, separate surface: a thin **admin/control proxy over the forge
sdapi**, called **directly from the UI** (not through Pool). It lets a human operator
inspect and steer the eye's render backend from the front-end. It is deliberately LIMITED
— a curated, safe subset of forge control, not a passthrough of the whole sdapi.

- **NOT** a render endpoint (renders stay on the Pool `/run` path — provenance, stamping,
  and the §4 bundle all live there; the Direct API never mints a Moment).
- **NOT** a general sdapi proxy (no arbitrary forge command passthrough — that would
  re-open the containment + safety surface we keep narrow).
- **IS** operator control: "which render servers do I have, are they alive, switch to that one."

### The two starter endpoints (this spec)
1. `GET /forges` — **list** the configured render servers + their **live status**.
2. `POST /forge` — **switch** the active render server.

Get this pattern right, then add (later): forge model/checkpoint info, queue depth, a
render-health probe, etc. — one at a time.

---

## 2. Module segregation (goodlux's ask: keep it separate from Pool requests)

New module: **`src/iris/direct.py`** (a FastAPI `APIRouter`), mounted onto the app in
`server.py` under a distinct prefix — proposed **`/direct/*`** — so the surface is
namespaced and obviously separate from the Pool pipeline routes.

```
server.py  ── mounts ──►  direct.py  (APIRouter, prefix="/direct")
   │                          │
   │ Pool pipeline            │ operator control (UI-called)
   ▼                          ▼
 /run /render /see_embed …   /direct/forges   /direct/forge
```

Rationale: the Pool routes and the operator routes have different callers (worker vs UI),
different auth posture (eventually), and different change cadence. A separate module +
prefix keeps them from tangling — and matches the standalone/adapter direction
(`2026_07_01_ONTOLOGY_FIRST_STANDALONE_RETROFIT.md`): the Direct API is an *operator
adapter*, distinct from the *Pool adapter*.

---

## 3. The forge registry (the "list of servers" source of truth)

Today only `render.url` (a single string) is wired — there is NO declared list of KNOWN
forge servers. `/direct/forges` needs one. Introduce a config block:

```yaml
# iris.yml (or the packaged default) — the known render servers.
forges:
  clxbox: "http://clxbox.local:7860"   # idle box, x3n0FluxX-FP8, ~5s renders
  crunch: "http://crunch.local:7860"   # FLUX-bf16 daily-driver; can't carry i2i
  chora:  "http://chora.local:7860"    # local NeoForge on this Mac
# the ACTIVE one is still render.url (read at startup + switchable via /direct/forge).
render:
  url: "http://clxbox.local:7860"
```

- `forges` = the declared set the UI can list + switch among (a name→url map).
- `render.url` = the ACTIVE forge (what renders actually use today).
- **A switch (`POST /direct/forge`) sets the active forge = one of the `forges` entries.**

This does NOT reintroduce the "named forge switch" complexity goodlux rejected for *config
resolution* — the config stays "one url, read at startup." The registry is data the
Direct API reads; the ACTIVE forge is still a single value.

---

## 4. Endpoint: `GET /direct/forges` — list + live status

**Purpose:** the UI shows the operator every configured render server and whether it's
reachable RIGHT NOW, so they can pick a live one.

**Request:** `GET /direct/forges` (no body).

**Behavior:** for each entry in the `forges` registry, do a READ-ONLY liveness probe
(`GET <url>/sdapi/v1/options`, short timeout ~3s — the same read-only check the eye
already uses to confirm a forge without POSTing a render). Probe all concurrently so the
whole call returns in ~one timeout, not N×timeout.

**Response (200):**
```json
{
  "active": "clxbox",
  "forges": [
    {"name": "clxbox", "url": "http://clxbox.local:7860", "live": true,  "latency_ms": 17,  "active": true},
    {"name": "crunch", "url": "http://crunch.local:7860", "live": true,  "latency_ms": 22,  "active": false},
    {"name": "chora",  "url": "http://chora.local:7860",  "live": false, "error": "connection refused", "active": false}
  ]
}
```

- `live` = the read-only `/sdapi/v1/options` returned 200 within the timeout.
- `active` (per-forge) = this is the current `render.url`.
- `latency_ms` on live ones (cheap health signal); `error` on dead ones (short reason).
- **Read-only only** — NEVER a render POST at a forge to test it (the eye's hard rule:
  a render probe can crash a wedged forge; liveness uses `/sdapi/v1/options`).

**Notes:**
- If the active forge's url isn't in the registry (a one-off render.url), include it as a
  synthetic entry `{"name": "(active)", ...}` so the UI always shows what's actually live.
- Failure of one forge's probe never fails the call — each entry independently reports
  live/dead.

---

## 5. Endpoint: `POST /direct/forge` — switch the active render server

**Purpose:** the operator picks a different (live) render server from the UI.

**Request:**
```json
POST /direct/forge
{"name": "crunch"}            // a name from the `forges` registry
```
(Optionally later: `{"url": "http://one-off:7860"}` for an ad-hoc host — deferred; start
with registry names only, to keep the surface small + safe.)

**Behavior:**
1. Resolve `name` → url from the `forges` registry. Unknown name → **400** (list the known
   names in the error — legible, not silent).
2. **Liveness-gate the switch:** probe the target (`/sdapi/v1/options`) BEFORE switching.
   If it's not live → **409 Conflict** ("target forge <name> not reachable; not switched")
   so the UI can't strand renders by switching to a dead box. (goodlux's call: gate on live,
   or allow a force-switch? Proposed: gate by default.)
3. Set the ACTIVE forge = target url. **Mechanism (the real design question, §6).**
4. Return the new active forge + its status.

**Response (200):**
```json
{"active": "crunch", "url": "http://crunch.local:7860", "live": true, "switched_from": "clxbox"}
```

---

## 6. The runtime-switch mechanism (the honest tension)

goodlux was explicit: **config is read at startup; no on-the-fly rerouting.** `POST
/direct/forge` is a runtime switch — which *is* changing the render backend without a
restart. How to reconcile:

**The distinction that resolves it:** the config-resolution rule ("one url, at startup, no
auto-rerouting") is about the eye NOT silently deciding to reroute itself. `/direct/forge`
is the OPPOSITE: an EXPLICIT, human-initiated, UI-driven admin action. The operator
deliberately says "switch to crunch." That's not auto-rerouting; it's a deliberate control
input — the same category as "restart the eye with a new config," just without the restart.

**So the mechanism should be a deliberate, explicit, in-memory override of the active
forge — NOT a config-file rewrite, NOT auto-anything:**

- Option A (recommended): an in-memory `_active_forge_override` in the eye process. When
  set (by `/direct/forge`), `render()`/`_forge_post` resolve the forge url from it instead
  of `config.render.url`. Cleared on restart (so a restart returns to the config value —
  the config stays the source of truth for the DEFAULT; the override is a live, transient
  operator choice). Simple, honest, reversible: restart = back to config.
- Option B: `/direct/forge` rewrites `render.url` in the override file + triggers a
  config reload. Persists across a restart, but mutates the user's config file from an
  API — heavier, and blurs "config is what YOU wrote." Not recommended for v0.1.

**Proposed:** Option A. The switch is a live, in-memory, explicit override; a restart
reverts to the config's `render.url`. This keeps "config = startup default, hand-edited"
intact while giving the UI a real live switch. The config value is the home base; the
override is a deliberate detour that a restart undoes.

**One caveat to flag:** a switch mid-render — the in-flight render finishes on the OLD
forge; the NEXT render uses the new one. The switch is not retroactive. (`_forge_post`
resolves the url per-call, so this falls out naturally — no in-flight interruption.)

---

## 7. Out of scope for v0.1 (the "add later" list)
- Ad-hoc `{"url": ...}` switch (registry names only for now).
- Persisting a switch across restart (Option B).
- Forge model/checkpoint introspection (`/direct/forge/model`).
- Queue depth / render-health beyond a liveness ping.
- Auth on the Direct API (loopback-bind + no-CORS is the current posture; a UI-exposed
  control surface eventually wants real auth — track separately).
- Any render/Moment-minting endpoint (stays on the Pool `/run` path, permanently).

## 8. Open questions for goodlux
1. Prefix: `/direct/*` ok, or a different namespace?
2. Switch liveness-gate: gate by default (409 on dead target), or allow a force-switch flag?
3. Mechanism: Option A (in-memory override, restart reverts) confirmed? Or persist (B)?
4. The `forges` registry: in the packaged default (ships with clxbox/crunch/chora), or
   user-config only (the eye ships knowing no forges, the user declares theirs — the
   standalone-purist choice)?
