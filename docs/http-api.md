# Iris HTTP API

Every route below is served by the door at `http://127.0.0.1:7406` (`server.host` and
`server.port`). The door answers some routes itself and relays the rest, so the same
address serves all of them. A running door also serves interactive OpenAPI docs at
`/docs` and the schema at `/openapi.json`.

Two families of routes read the same pictures. `/see`, `/vl`, `/embed`, `/segment` and
the other bare routes reach the local model process (`irisd`) directly, so they need
MLX models loaded on this machine. `/percept/*` is the backend-agnostic contract that
the rest of the stack calls: it works the same whether the backend is local models,
remote nodes or a hosted API, so prefer it when you are writing a client.

## Conventions

**Authentication.** `GET /iris/health`, `/health`, `/iris/whoami` and `/openapi.json`
never need a token. Every other route needs none in `permissive` mode (the default) and
needs `Authorization: Bearer <token>` in `enforced` mode. A refused request gets:

| Status | When | Body |
|---|---|---|
| 401 | enforced mode with no token, or any mode with a token that is not valid | `{"error": "<why>", "origin": "iris", "reason": "unauthorized"}` plus a `WWW-Authenticate` header |
| 403 | a service token whose grant lacks the scope `iris:use`; or, in enforced mode, a request that names a file with `image_path` | `{"error": "<why>", "origin": "iris", "reason": "forbidden", "scope_required": "iris:use"}` (`field: "image_path"` for the file case) |

The controls list has its own rule; see [Controls](#controls).

**Image input.** Routes marked "image" take a multipart upload in the field `image`.
In permissive mode they also accept a form field `image_path`, a path readable on the
Iris machine, instead of an upload. The path form is refused with 403 in enforced mode.
A missing path is 404; sending neither is 400.

**Relays are verbatim.** A route marked "relay" sends your request body to the backend
as it arrived and returns the backend's status, body and content type unchanged. Iris
declares no fields, fills no defaults, and adds nothing. The backend's own API is the
contract, so check its answer for the status codes of an invalid request.

**Errors from Iris itself:**

| Status | Body | Meaning |
|---|---|---|
| 503 | `{"error": "capability_unconfigured", "capability": "...", "hint": "...", ...}` | This install is not set up for that route (backend disabled, models off, path unset). Do not retry until the configuration changes. `hint` names the key. |
| 503 | `{"unavailable": "model_server", "reason": "backend_down", "scope": "fleet", "detail": "..."}` and `Retry-After: 10` | A backend is configured but not reachable or not loaded. Retry later. |
| 503 | `{"unavailable": "render_server", "reason": "...", "scope": "...", "detail": "..."}` and `Retry-After: 10` | Render lane. `reason` is `admission` (Iris is at `render.max_in_flight`; the body adds `admission: {max_in_flight, current_in_flight}`), `busy`, `backend_down`, or a word Arke passed on. `scope: "request"` means this job cannot run as sent, so do not retry. |
| 503 | `{"unavailable": "see_model", "detail": "..."}` and `Retry-After: 5` | The caption model timed out or crashed. Retry; it works once warm. |
| 504 | as the 503 body, with `reason: "busy"` | `irisd` did not finish within `mlx.proxy_read_timeout_secs`. |
| 422 | | The request is wrong or the image is unreadable. Final, do not retry. |

All routes that need a model in `irisd` can answer these 503s. Where a route also has
its own status codes they are listed with it.

## Health and identity

| Route | Purpose |
|---|---|
| `GET /iris/health` | The door's health from memory only. Fields are in [Install and run](install-and-run.md). Always 200. |
| `GET /health` | The same decision with a live probe of `irisd`. Always 200. |
| `GET /iris/whoami` | `{identity, caller, actor, service: "iris", authMode}`, plus token details when a valid token is sent. 401 for a token that is not accepted. |
| `GET /percept/health` | Percept and caption backends. With percept enabled: `{enabled, ready, nodes, age_s, queues, vlm}`. Otherwise `{enabled, vlm}`. `vlm` lists the caption nodes, or the hosted API's state (`enabled`, `key_present`, `reachable`, `model_listed`). Probes the network, so it is slower than `/iris/health`. |
| `GET /meminfo` | Memory snapshot of `irisd`. `?append=true&note=tag` also writes a CSV row. |
| `POST /warmup` | Loads all models in `irisd` now. Returns `{warmed: {vl, embed, sam3, text}, ready: {...}}`; a model that failed shows its error string. 503 `capability_unconfigured` when `local_models_load_at_boot` is false. |

## Controls

The things a person can switch in Iris, as one list. A page or a command line can
show and change them without knowing Iris. Every Subtexture service that has
controls lists them in this shape.

### `GET /iris/controls`

`200` `{"service": "iris", "controls": [entry, ...]}`, in a stable order. In enforced
mode a service token may read it with any of the scopes `iris:read`, `iris:use` or
`iris:admin`; `iris:read` opens no other route.

| Field | Meaning |
| --- | --- |
| `id` | Stable name, for example `local_models_load_at_boot`. |
| `capability`, `group` | Which row and which section of a page the control belongs to. |
| `order` | Stable position in the list. |
| `label`, `help` | Fixed text. |
| `kind` | `toggle`, `select` or `action`. An action also has `actionLabel`. |
| `value` | What is in effect. |
| `target` | The value being moved to while `state` is `changing`; otherwise `null`. |
| `options` | For a select: `[{"value", "label"}]`. An option may carry `disabled` with a `reason`, `costs` and `confirm`. |
| `state`, `detail` | `ready`, `changing`, `failed` or `unavailable`, and why in plain words. |
| `retryAfterMs` | While changing: when to read the list again. `null` when the change waits for a person, such as a restart. |
| `canChange`, `cannotChangeReason` | Whether the caller who asked may change it, and why not. |
| `costs` | `{"amount", "currency", "per"}` for something rented; otherwise `null`. |
| `confirm` | A sentence to show before a disruptive change; otherwise `null`. |
| `needsRestart` | Whether a change waits for a restart. |
| `source` | `default`, `stack file`, `own file` or `control`. |
| `changedAt` | When a control last set it; otherwise `null`. |
| `version` | Send it back with a change. |

Iris's controls:

| `id` | Kind | What it switches |
| --- | --- | --- |
| `local_models_load_at_boot` | toggle | Whether `irisd` loads this machine's models when it starts. The same setting as the config key. Needs a restart of `irisd`. |
| `models.restart` | action | Restarts `irisd`, the same as `irisd restart`. Send `{}`. It answers `202`; the entry is `changing` with the step in `detail` until `irisd` is back with its models, then `ready`, or `failed` if it is not back in ten minutes. `unavailable` when `mlx.managed` is false. |
| `capability.segment.prefer`, `capability.embed.prefer`, `capability.pose.prefer` | select | Which side takes that capability first when both can: `nodes` (a perception node, the default) or `local` (this machine's model). A preference only: the other side takes the call when the preferred one cannot, and nodes are looked for whatever is chosen. It takes effect at once. `detail` says which side is taking the capability now. |

A control with `needsRestart` records the new value and leaves the running process
alone. Until the restart the entry is `changing`: `value` is what the process runs
with and `target` is what it will start with.

### `POST /iris/controls/{id}`

Body: `{"value": <new value>, "version": "<version>"}`, or `{"reset": true}` to go
back to what the config files say. `version` is optional; when sent, it must be the
one last read.

Who may change a control: the machine owner with their own token, or a service whose
grant from the machine owner holds the scope `iris:admin`. That scope is in no default
grant. In permissive mode no token is needed, but a token that is sent must qualify.

- `200` the updated entry. `202` the updated entry with `state: "changing"`.
- `401`, `403` as for any route, when the caller may not change controls.
- `404` `{"error": "unknown_control", "detail": "..."}`.
- `409` `{"error": "stale_version", "detail": "..."}`: the control changed since it
  was read. Read it again and retry.
- `409` `{"error": "busy" | "unavailable", "detail": "..."}`: that control is already
  changing, or cannot work with this config.
- `422` `{"error": "bad_body" | "bad_value", "detail": "..."}`.

A value set here is kept in `<state>/iris/controls.json` and read when a process
starts. The config file is never rewritten.

## Captions and vision (irisd)

These run in `irisd` on its single main thread, one request at a time. Send one at a
time; a second request waits for the first.

### `POST /see` (image)

Form fields: `image` or `image_path`; `max_tokens` (int, default 320); `resident`
(bool, default false). Returns the caption and the objects found in it:

```json
{"caption": "A woman in a red coat stands on a wet street at dusk.",
 "qwen35vl9bCaption": "A woman in a red coat stands on a wet street at dusk.",
 "sceneObjects": ["woman", "coat", "street"],
 "sceneCamera": "eye level", "sceneMood": "quiet"}
```

`caption` is always present. The model-named key (`<model>Caption`) repeats it, so the
key depends on the active model. `sceneObjects` is left out when none were parsed, and
the other `scene*` fields appear when the model produced them. By default each call
runs the caption model in a fresh subprocess, which cannot carry a bad state between
calls but reloads the weights every time and is slow. `resident=true` uses the model
that is already loaded.

- `422` `{"error": "unseeable_image", "detail": "..."}`: the file is not an image the
  model can read, or the model's output collapsed. Final for that image.
- `503` `{"unavailable": "see_model", "detail": "..."}` with `Retry-After: 5`: the
  model timed out, or its process failed on an image that opens. Ask again.

### `POST /see_embed` (image)

Same fields as `/see`. Returns the `/see` fields plus `vector` (2048 floats,
unit length) and `dim`. Caption and vector come together or not at all: a transient
failure is 503 with `Retry-After: 5`, and a non-image or collapsed output is 422.

### `POST /vl` (image)

Form fields: `image`/`image_path`, `prompt` (required), `max_tokens` (320),
`temperature` (0.3). Returns `{"text": "...", "model": "<id>"}`: the model's raw
answer to your prompt, no parsing. `text` is empty when the image is unreadable.

### `POST /embed` (image or text)

Form fields: `image`/`image_path` and/or `text`. Image only, text only, or both embedded
together as one input. Returns
`{"vector": [... 2048 floats], "dim": 2048, "model", "precision", "provider": "local"}`.
400 when neither is sent. Vectors are normalized to unit length.

### `POST /segment` (image)

Form fields: `prompts` (required, comma-separated nouns), `image`/`image_path`,
`confidence` (0.4), `polygon_verts` (16). Returns
`{"regions": [{"prompt", "score", "bbox": [x0, y0, x1, y1], "area", "polygon", "verts"}], "model", "precision", "provider"}`.
No masks are returned. Needs the `segment` extra.

### `POST /see_pose` (image)

Form fields: `image`/`image_path`, `with_keypoints` (true). Runs RTMW whole-body pose
in-process on the CPU by default. Returns
`{"skeleton_png_b64": "...", "keypoints": [[[x, y, confidence], ...133 joints], ...one per person], "model", "precision", "provider"}`.
An image with nobody in it is `200` with `"keypoints": []`. Needs the `pose` extra.

- `422` `{"error": "unseeable_image", "detail": "..."}`: the file does not decode as an
  image. Final for that image.
- `503` `{"unavailable": "pose_model", "detail": "..."}` with `Retry-After: 5`: the pose
  model failed to load or run. Ask again.

### `POST /aes` (image)

Form fields: `image`/`image_path`. Returns `{"score": 0-100, "scale": "0-100", "model"}`
from ERNIE-Image-Aes. Deterministic. The first call loads about 16 GB and takes one to
two minutes. 422 for an unreadable image. Needs the `aes` extra.

### `POST /move`

Form fields: `text` (required), `frames` (60), `rewrite_host`, `out_dir`. Generates
motion with HY-Motion and returns `{npz, frames_dir, n_frames, seconds}`: paths on the
Iris machine, not file contents. 503 `capability_unconfigured` unless
`paths.hy_motion_spike` is set; 504 after `paths.hy_motion_timeout_secs`; 500 on a
failure inside the tool.

## Text generation (irisd)

### `POST /generate_text`

Form fields: `prompt` (required), `max_tokens` (256), `no_think` (true), `system`
(optional system message). Returns `{"text": "..."}`. Uses the local caption server when
`vlm.local.enabled`, otherwise the resident text model. With `vlm.local` enabled and
its server down: 503; if that server refuses the request: 422 with
`{"error": "text_request_rejected", "upstream_status", "detail"}`. Request bodies are
not logged.

### `POST /compose`

JSON body: a brief with these keys, all optional: `must_have` (list or string),
`descriptions`, `conversation`, `chevron`, `graph_other`, `prev_seen`, `soft_priors`,
`loras` and `dims` (`[w, h]`, passed through). Query: `compose_model` (an `mlx_lm`
model id to write the scene instead of the default writer), `max_tokens` (320).
Returns `{"prompt": "...", "loras": [...], "dims": [w, h], "compose_model": "<writer>"}`,
a request you can send to `/render`.

### `POST /compose2`

Same brief, with `compose_model` (default `mlx-community/Qwen3.5-9B-MLX-8bit`) loaded
on demand, and speed metrics in the answer (`tok_per_s`, `gen_tokens`, `load_s`,
`gen_s`). For comparing prompt-writing models. Holds one model at a time.

## Rendering (through Arke)

### `POST /render`

JSON body: the render server's own sdapi txt2img/img2img body, plus a few Iris fields.
`prompt` is required and non-empty. `loras`: `[{"name", "strength"}]` or
`["name:strength"]`, appended to the prompt as `<lora:name:strength>`. `reference_b64`:
a base64 start image, which makes the call an img2img at the image's own size. Any
other sdapi field (`width`, `height`, `steps`, `cfg_scale`, `distilled_cfg_scale`,
`sampler_name`, `scheduler`, `negative_prompt`, `seed`, `batch_size`, `n_iter`,
`denoising_strength`, `override_settings`, ...) is forwarded under its own name; a null
value is left out. The older names `dims`, `guidance`, `sampler`, `negative` and
`reference_strength` are still read, and the sdapi name wins if both are sent. A
setting you leave out is filled from the render server's own defaults for the loaded
model.

Returns:

```json
{"images": ["<base64 PNG>", "..."], "png_b64": "<same as images[0]>", "count": 1,
 "info": {"...": "the render server's own receipt, verbatim"},
 "width": 1024, "height": 1536, "provenance": {"...": "Iris's receipt of the same render"}}
```

Status: 422 for a wrong request (no prompt, a non-numeric number, malformed `loras`),
503 when the render server is down, busy, or Iris is at `render.max_in_flight` (see the
503 table above). The call waits for the image; there is no progress route.

### `POST /upscale`

JSON body: `image_b64` (the image), `scale` (default 2.0), `upscaler` (default
`ESRGAN`). Returns `{"png_b64", "width", "height"}`. `image_path` is accepted instead of
`image_b64` only for a file inside `paths.upscale_root`, otherwise 403 (404 when the
file is not there). 422 for a missing or invalid body.

### `GET /neoforge/internal/ping`, `/neoforge/sdapi/v1/sd-models`, `/neoforge/sdapi/v1/loras`

Reads of the active render server, relayed verbatim: whether it is up (200 `{}`, or 503),
which checkpoints it has, and which LoRAs it has. A caller can pick a valid checkpoint
without knowing which server Iris points at.

### `GET /gen`, and `GET|POST|PUT|DELETE /gen/{path}`

Generation servers that queue their own work, such as video clips, relayed to Arke's
`/gen`. The upstream path, query, body, content type and status pass through, and the
caller's `Authorization` header goes on to Arke. Answers 404 with
`{"error": "...", "origin": "iris"}` when `gen.url` is not set, and 503 when Arke does
not answer. The shapes and a worked example are in
[Generation routes](gen-routes.md).

## Percept routes (relays)

The percept routes are relays to the backend you configured. The request fields are
the backend's own; the OpenAPI page at `/docs` shows them.

### `POST /percept/segment`, `/percept/embed`, `/percept/pose`, `/percept/depth`

Multipart. Iris looks for remote percept nodes the whole time `percept.enabled` is
true, and picks the backend for each request:

- A remote node can take it: the request goes to that node, and the node's answer
  comes back unchanged.
- No node can take it: `segment`, `embed` and `pose` go to `irisd`'s `/segment`,
  `/embed` and `/see_pose`, which take the same fields. `depth` has no local model and
  is 503 `backend_down`. So are the other three when `local_models_load_at_boot` is
  false.
- `percept.enabled: false`: all four are 503 `capability_unconfigured`.

A node and `irisd` run different builds of each model, so their embed vectors are
close but not the same. Every answer carries `model`, `precision` and `provider`.

Fields: `segment` takes `prompts` (comma-separated), `image`, `confidence`,
`polygon_verts`. `embed` takes `image` and/or `text`. `pose` takes `image` and
`with_keypoints`. `depth` takes `image`. Every answer is stamped with `model`,
`precision` and `provider`; vectors from a remote node and from `irisd` are different builds,
so a caller that keeps an index should read the stamp.

### `POST /percept/vlm`

Chat completions. JSON body: a standard OpenAI-style request, with the image as a
`data:` URL in an `image_url` content part:

```json
{"model": "prism-ml/ternary-bonsai-2-27b",
 "messages": [{"role": "user", "content": [
   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,<base64>"}},
   {"type": "text", "text": "Describe this image in two sentences."}]}],
 "max_tokens": 400}
```

The body goes to the chosen backend byte for byte and the answer comes back byte for
byte, with whatever status the backend gave. Nothing is added, so a client behaves the
same with or without Iris. The backend is the local caption server, a caption node, or
the hosted API (see the routing rule in the configuration doc); `/percept/health` shows
which are up. 503 `capability_unconfigured` (capability `vlm`) when none is configured,
503 `{"unavailable": "vlm" | "phala", "reason", "scope", "detail"}` when none can be
reached.

### `POST /percept/vlm-jev`

Calibrated answers from Bonsai-JEV. JSON body: `kind` (`noul` for yes/no, `score` for
0 to 5, `choice` for one of `options`), `state` (a string, or a list of strings and
`{"image": "data:image/..."}` objects), `question`, `options` (2 to 16 strings, for
`choice`), `debug` (bool). Returns `{kind, options, probabilities, choice_index,
choice, elapsed_seconds, model, protocol, ...}`. 400 for a bad `kind`, option count or
an image that is not a `data:` URL. Requires `vlm.jev.enabled`.

### `POST /percept/video-embed`

Multipart: `video` (required; anything ffmpeg reads), `text`, `fps`, `max_frames`.
Runs on this machine's 8B embedder (`embed8b`, its `POST /embed-video`), so a clip never
crosses the network. Returns one vector for the whole video, for an index of its own:
`{vector, dim, frames, frame_times, duration_seconds, input_tokens, truncated,
elapsed_seconds, model, precision, provider}`. 422 when the upload cannot be decoded
(do not retry), 500 when the model fails (retry later). Requires `embed8b.enabled`.
See [Video embeddings](video-embed.md).

### `POST /percept/aesthetics`, `/percept/ocr`, `/percept/labels`, `/percept/featureprint`

Apple Vision, multipart with `image` (required). `aesthetics` returns `overall_score`
(-1 to 1) and `is_utility`. `ocr` takes `languages`, `detect_language`,
`language_correction`, `level` (`accurate` or `fast`) and returns `lines` with `text`,
`confidence` and `box`. `labels` takes `confidence` (default 0.3) and returns `labels`.
`featureprint` returns `vector` (768 floats) and `dim`. Every answer also carries
`model`, `revision`, `os_version`, `provider`, `image_width`, `image_height` and
`elapsed_seconds`. 422 for a non-image. Requires macOS 15 and `apple_vision.enabled`.
See [Apple Vision percepts](apple-vision-percepts.md).

### `POST /percept/face`, `/percept/dino`

Multipart with `image` (required), relayed to the server at `face.url` or `dino.url`.
`face` takes `affect` (bool) to add expression estimates. `dino` takes `patches` (bool)
and returns a 2560-float vector, in a different space from `/percept/embed`. 503
`capability_unconfigured` when the section is disabled, 503 `backend_down` when the
server is unreachable.

## Image-vector routes on this machine

Three models that run only on this machine, each a process of its own. Each answer
carries `model`, `precision`, `provider` (`local`), `queued_seconds` and
`elapsed_seconds`. Each vector lives in a space of its own: keep one index per `model`.
Errors are the same for all three: 400 for inputs the model does not take, 422 for an
upload that is not a readable image (do not retry), 500 when the model fails on a
readable input, 503 `capability_unconfigured` when the section is disabled, and 503
while the model is loading or unreachable.

### `POST /percept/embed-8b`

Qwen3-VL-Embedding-8B. Multipart `image` and/or `text`, as `/percept/embed` takes:
image alone, text alone (a search query), or both as one joint vector. Returns
`{"vector": [...4096], "dim": 4096, "normalized": true, ...}`. The vector is
L2-normalised. Not in `/percept/embed`'s space.

### `POST /percept/siglip2`

SigLIP 2 so400m. Multipart `image` OR `text`; both together is a 400, since the image
tower and the text tower give separate vectors in one shared space. Returns
`{"vector": [...1152], "dim": 1152, "normalized": true, "input": "image" | "text", ...}`.
The image is resized to the model's fixed square (384 x 384) by the model's own
processor, without cropping; a text is padded to 64 tokens.

### `POST /percept/iqa`

TOPIQ-NR, a no-reference measure of technical quality (sharpness, noise, compression,
exposure), not of taste. Multipart `image` only. Returns `{"score": 0.71,
"higher_is_better": true, "vector": [...256], "dim": 256, "normalized": false,
"image_width", "image_height", "scored_width", "scored_height", "long_side_max",
"resample": "bicubic", ...}`. `score` is about 0 to 1, higher is better. `vector` is the
256 features the score is read from, as they are. An image whose long side is over
`iqa.long_side_max` is scaled down to it before scoring, and the answer says what size
was scored, since the score depends on it.

### `POST /percept/rerank`

Qwen3-VL-Reranker-2B, a cross-encoder: how well each candidate image answers one query.
Multipart: `query` (text) and/or `query_image` (an image), optional `instruction` (one
sentence saying what to look for; a default when absent), optional `max_image_tokens`
(64 to 1280), and one `document` part per candidate image, 1 to `rerank.max_documents`
(default 100). Returns `{"scores": [...], "logits": [...], "n", "image_tokens",
"instruction", ...}`: one score per document, in the order sent, 0 to 1, higher is more
relevant; `logits` are the raw values the scores are the sigmoid of. Each image is
scaled down, keeping its shape, to at most `image_tokens` tokens of 32 x 32 pixels.
Every candidate is a pass through the model, so send a short list that a vector search
already found. A 422 names the document that could not be decoded.

## Text extraction routes (relays to GLiNER)

### `POST /gliner2-decide`

JSON: `texts` (list of strings) and `tasks` (`{head: [labels]}` or the long form with
`labels`, `multi_label`, `cls_threshold`), optional `threshold`, `include_confidence`,
`include_spans`, `batch_size`, `max_len`. Returns `{"results": [...one per text...],
"model", "queued_seconds", "elapsed_seconds"}`. 400 for an invalid body.

### `POST /gliner2-extract`

JSON: `texts` and `schemas` (one object for all texts, or a list with one per text;
keys `entities`, `relations`, `entity_descriptions`, `relation_descriptions`),
optional `threshold`, `include_confidence`, `include_spans`, `batch_size`,
`chunk_size`, `chunk_overlap`. Long texts are read in overlapping chunks. Spans are
character offsets. 503 when `gliner.extract_model` is empty.

Both need `gliner.enabled` and the `gliner` extra, and answer 503 while the model is
loading or unreachable.

## Everything else

Any other path and method is forwarded to `irisd` as is. That is how `/see`, `/vl`,
`/see_embed`, `/embed`, `/segment`, `/see_pose`, `/aes`, `/move`, `/generate_text`,
`/compose`, `/compose2`, `/meminfo` and `/warmup` reach it. An unknown path is
answered by `irisd` with 404. When `irisd` is not answering the door returns 503
`backend_down`.
