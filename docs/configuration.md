# Configuring Iris

Iris works with no configuration file: the packaged defaults run the on-device rig on
loopback addresses with every remote backend off. You write a file only for what you
change.

## Where configuration is read from

The packaged `src/iris/iris.default.yml` is always the base layer and carries every
key. The first override file that exists, in this order, is merged onto it:

1. the file named by `$IRIS_CONFIG` (`.toml` or `.yml`)
2. `./iris.yml` in the working directory
3. `$SUBTEXTURE_CONFIG_DIR/iris/config.toml`
4. `~/.config/subtexture/iris/config.toml`
5. `~/.config/iris/config.toml`
6. `~/.config/iris/iris.yml`

Only that one file is used; later ones are ignored. `iris config show` prints every value
in effect and marks the ones that do not come from the packaged defaults with what set
them (`own file`, `stack file` or `control`). `iris config check` reports a key the
defaults do not list, a value of the wrong kind, an enabled relay with no address and a
service in use with no credential; it exits 1 when any of those is an error. Both read
files only and work while Iris is stopped. A value set with a control
(`iris set`, or `POST /iris/controls/{id}`) is kept in `<state>/iris/controls.json`
and is layered over the file; `iris set <id> --default` removes it. `local_models_load_at_boot` and the three `percept.prefer` keys can be set that way. The merge is key by key through
nested tables, so an override states only the keys it changes. A list or a scalar in
the override replaces the default. A file ending in `.toml` is read as TOML and
anything else as YAML; the keys and nesting are the same. `config_source` in the
health body names the file in use.

Configuration is read when a process starts. Restart the door for door-side keys
(`iris daemon restart --door-only`) and `irisd` for model keys (`irisd restart`). The
auth mode is the exception and is re-read every two seconds.

Directories follow the Subtexture layout shared by every service in the stack:

| Name | Value |
|---|---|
| config dir | `$SUBTEXTURE_CONFIG_DIR`, else `$XDG_CONFIG_HOME/subtexture`, else `~/.config/subtexture` |
| state dir | `$SUBTEXTURE_STATE_DIR`, else `$XDG_STATE_HOME/subtexture`, else `~/.local/state/subtexture` |

An empty environment variable counts as unset. Iris does not read a `[ports]` table:
every port is a key of the section it belongs to, as listed below.

## Common setups

Both go in `~/.config/subtexture/iris/config.toml`. Restart Iris after editing.

**On-device, a 16 to 24 GB Mac.** The default `tier = "max"` keeps about 24 GB of
models resident. The `medium` tier uses 4B caption and text models and about 18 GB.

```toml
tier = "medium"
```

**No local models, one OpenAI-compatible endpoint.** Captions go to a hosted or
self-run chat-completions API. Put the key in
`~/.config/subtexture/secrets/phala-api-key` (mode 600), or export `PHALA_API_KEY`.
(The section is named `phala`, but `base_url` can be any OpenAI-style endpoint.)

```toml
local_models_load_at_boot = false

[percept]
enabled = false

[phala]
enabled = true
base_url = "https://api.example.com/v1"
api_key_file = "phala-api-key"
```

Only `/percept/vlm` works in the second setup; see
[A remote-only setup](#a-remote-only-setup) for what every other route answers.

## Secrets

Credentials are files, never keys in the config file. A key such as
`phala.api_key_file` holds either a bare name, which is looked up in
`<config dir>/secrets/`, or an absolute or `~` path. For each credential Iris tries, in
order, the file, then an environment variable, then (for a few) an older location with a
one-line notice.

```bash
mkdir -p ~/.config/subtexture/secrets && chmod 700 ~/.config/subtexture/secrets
printf '%s' 'the-key-value' > ~/.config/subtexture/secrets/phala-api-key
chmod 600 ~/.config/subtexture/secrets/phala-api-key
```

A secret file that group or other can read produces a one-time warning in the log.
Values are never logged or put into an error message; messages name only the file or
variable.

| Credential | Default file | Environment variable | Used by |
|---|---|---|---|
| hosted caption API key | `phala-api-key` | `PHALA_API_KEY` | `phala` |
| percept node login, `user:password` | `percept-api-auth` | `PERCEPT_API_AUTH` | `percept`, when remote nodes are used |
| caption node login, `user:password` | `vlm-api-auth` | `VLM_API_AUTH` | `vlm` nodes |
| cloud API key for reallocating a node | `salad-api-key` | `SALAD_API_KEY` | `percept.salad`, `vlm.salad` |

## Auth mode

Every route except `GET /iris/health`, `/health`, `/iris/whoami` and `/openapi.json`
is a protected route. The stack-wide auth mode decides what protected routes require.

| Mode | Behaviour |
|---|---|
| `permissive` (default) | No `Authorization` header is required. A header that is sent but is not a valid token is refused with 401. |
| `enforced` | A valid `Authorization: Bearer <token>` is required, else 401. An identity's own token passes. A service's token also needs the scope `iris:use` in its grant, else 403. A form field `image_path` (a file path on the Iris machine) is refused with 403; upload the image bytes instead. |

The mode is `SUBTEXTURE_AUTH_MODE` if set and not blank, else the top-level
`auth_mode` key of `<config dir>/config.toml`, else `permissive`:

```toml
# ~/.config/subtexture/config.toml
auth_mode = "enforced"
```

A value that is present but not one of the two words, or a file that cannot be read, is
treated as `enforced` and shows up as `authModeError` in `/iris/health`. A typo never
opens the machine. Tokens are Ed25519 JWTs checked against the key list in the identity
directory (`$SUBTEXTURE_IDENTITY_DIR`, else `<config dir>/identity`). Iris only
verifies tokens; it does not issue them. Run it on loopback, which is the default, if
you stay in permissive mode.

In enforced mode, Iris calls Arke with a service token it mints through
`git lex identity token --service iris` when a request has no caller header to
forward. Without that grant Arke answers 401 to those calls.

The model process and sidecars check nothing and listen on loopback; the caller's
`Authorization` header is never passed to them. Remote nodes and the hosted caption API
get their own credentials, never the caller's.

## Keys

All keys, as in `iris.default.yml`. Dotted names are tables in the file.

### Top level

| Key | Default | Meaning |
|---|---|---|
| `tier` | `max` | Model set. `max`: Qwen3.5-9B for captions and text, Qwen3-VL-Embedding-2B for embeddings, full SAM3; about 24 GB resident. `medium`: Qwen3.5-4B for captions and text, the same embedding model and SAM3; about 18 GB resident. An unknown value falls back to `max` with a log line. Restart `irisd` to apply. |
| `local_models_load_at_boot` | `true` | `false` makes `irisd` serve its routes but load nothing, and `/iris/health` treats the missing models as intended. See below. The earlier name, `load_at_boot` under `[models]`, is still read when this key is not set. |
| `model` | unset | Overrides the captioning model for the tier (an MLX Hugging Face id). |
| `embed_model` | unset | Overrides the embedding model. |
| `text_model` | unset | Overrides the model for `/generate_text` and `/compose`. |
| `dummy_image` | `~/.config/iris/dummy.png` | Placeholder image `mlx_vlm` needs for text-only calls. Created if missing. |
| `reload_every` | `0` | Reload the resident captioning model every N in-process calls. 0 turns the count-based reload off. A reload when the model emits collapsed output is always on. |
| `timeout` | `180` | Per-call timeout in seconds for the subprocess caption path. |

### `server` (the door)

| Key | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | Bind address of the door. `irisd` checks no credentials and always binds `127.0.0.1`, whatever this is. |
| `port` | `7406` | The door's port. When Iris's own config does not set it, `[ports] iris` in the stack-wide `~/.config/subtexture/config.toml` is used if present. |
| `log_file` | empty | Empty means `<state>/logs/iris.log`. |
| `log_max_mb` | `50` | Size cap for every log (door, `irisd`, sidecars). |
| `log_keep` | `1` | Old files kept per log. |
| `notify` | `true` | macOS notification when `irisd` or a managed Arke goes down or comes back. |
| `start_timeout_s` | `90` | How long `iris daemon start` waits for `/iris/health`. |

### `mlx` (irisd)

| Key | Default | Meaning |
|---|---|---|
| `host`, `port` | `127.0.0.1`, `7500` | Where the door finds `irisd`. |
| `log_file` | empty | Empty means `<state>/logs/irisd.log`. |
| `managed` | `true` | The door starts `irisd` at boot when its port is silent, and `iris stop` stops it. `false` leaves `irisd` to you; the door only forwards. |
| `cache_limit_gb` | `2` | Cap on MLX's buffer cache. 0 removes the cap. Uncapped, the cache can grow to the size of the models and push the machine into swap. |
| `ensure_cmd` | empty | Command the door runs to start `irisd`. Empty means the `irisd` script beside the door's Python. |
| `proxy_read_timeout_secs` | `900` | How long the door waits for `irisd` to finish one forwarded request. On expiry the door answers 504 with `reason: "busy"`. |

### `memlog`

| Key | Default | Meaning |
|---|---|---|
| `interval_s` | `300` | Seconds between memory samples. 0 disables sampling. |
| `path` | empty | Empty means `<state>/iris/memlog.csv`. |
| `gpu_regions` | `true` | Also count the process's Metal VM regions (about 2 s per sample). |

### `paths`

| Key | Default | Meaning |
|---|---|---|
| `hy_motion_spike` | empty | Directory of a HY-Motion-1.0 install (with `local_infer.py`, `.venv` and `ckpts/`). Empty makes `/move` answer 503 `capability_unconfigured`. |
| `hy_motion_timeout_secs` | `900` | Time limit for each of `/move`'s two subprocesses; past it the answer is 504. |
| `upscale_root` | empty | The only folder `/upscale` may read an `image_path` from. Empty disables path reads; send `image_b64`. |

### `render` and `gen` (Arke)

Callers talk to Iris on port 7406. Iris forwards `/render` to Arke, which is on by default because `render.url` points at Arke on 7407. It forwards `/gen` to Arke only when `gen.url` is set (for example `http://127.0.0.1:7407/gen`). It is empty by default, so `/gen` answers 404 until you set it, and 503 when it is set but Arke does not answer.

| Key | Default | Meaning |
|---|---|---|
| `render.url` | `http://127.0.0.1:7407/forge-neo` | Base URL of the render server's sdapi, normally Arke. When Iris's own config does not set it, the port follows `[ports] arke` in the stack-wide `~/.config/subtexture/config.toml` if present. See the note below about an empty value. |
| `render.recipe_ttl_secs` | `60` | How long Iris caches the server's own default settings, which fill any render field the caller leaves out. |
| `render.max_in_flight` | `1` | Renders and upscales Iris holds at once. One more is refused at once with 503 `reason: "admission"`. Iris never queues. Set it to the number of servers behind a gateway. Read at start. |
| `render.read_timeout_secs` | `900` | Longest silence from the render server before a render fails with 503. 0 waits forever. |
| `render.slot_max_age_s` | `1200` | An in-flight slot held longer than this is reclaimed. Keep it above `read_timeout_secs`. |
| `render.upscale_timeout_secs` | `90` (commented out) | How long `/upscale` waits. The older name `render.timeout_secs` is still read when this is unset. |
| `render.ensure_arke_cmd` | empty | Command that starts a local Arke. When set and `render.url` is local, `iris start` starts Arke if it does not answer and `iris stop` stops whatever listens on that port. |
| `gen.url` | empty | Arke's `/gen` address, for example `http://127.0.0.1:7407/gen`. Empty makes the `/gen` routes answer 404. |

Note on an empty `render.url`: `/iris/health` then omits `render` from
`configuredCapabilities`, and `/render`, `/upscale` and the `/neoforge` routes answer
503 `capability_unconfigured` with the hint `render.url`.

### `aes` and `pose`

| Key | Default | Meaning |
|---|---|---|
| `aes.model` | `baidu/ERNIE-Image-Aes` | Aesthetic scorer (about 16 GB, bf16). Loaded on the first `/aes` call regardless of `local_models_load_at_boot`. |
| `aes.device` | `mps` | `mps` or `cpu`. |
| `pose.device` | `cpu` | onnxruntime device for RTMW pose: `cpu`, `mps` or `cuda`. |

### `percept`

Settings for `/percept/segment`, `/percept/embed`, `/percept/pose` and
`/percept/depth`. Iris looks for remote percept nodes the whole time this section is
enabled and sends each request to one that can take it. With no node up, `segment`,
`embed` and `pose` run on `irisd`'s own models; `depth` has no local model and waits
for a node. There is no setting that chooses between the two.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | `false` makes those four routes answer 503 `capability_unconfigured`. |
| `tag` | `tag:percept` | Tailscale tag that percept nodes advertise. |
| `port` | `8000` | Port on each node. |
| `bin` | `tailscale` | The `tailscale` command, used for `tailscale status --json`. |
| `api_auth_file` | `percept-api-auth` | Secret file with the nodes' `user:password` (HTTP Basic). |
| `timeout_s` | `120` | One call on one node. |
| `refresh_s` | `20` | How stale the node roster may get. |

With no ready node, `segment`, `embed` and `pose` run on `irisd` and `depth` answers
503 `backend_down`.

### `vlm` (caption servers behind `/percept/vlm`)

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Use remote caption nodes (found by Tailscale tag). |
| `tag`, `port`, `bin`, `api_auth_file`, `timeout_s`, `refresh_s` | `tag:vlm`, `8000`, `tailscale`, `vlm-api-auth`, `300`, `15` | As for `percept`. |
| `max_in_flight` | `2` | Concurrent calls per node. |
| `relay_threads` | `64` | Door threads for `/percept/vlm`; further captions wait for a thread. |
| `fallback_to_phala` | `true` | Use the hosted API when no node or local server can answer. |

Routing for `/percept/vlm`: each request goes to the backend with the lowest
in-flight-to-slots ratio among the local server and ready nodes (the local server wins
ties). If no node has a free slot and the local server is down, it queues on a node.
The hosted API is used last, when nothing else can answer and `fallback_to_phala` is
true (or when only `phala` is configured). A backend that answers is final, whatever
its status code.

### `phala` (hosted caption API)

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Forward `/percept/vlm` to an OpenAI-style chat-completions API as the last backend. |
| `base_url` | `https://inference.phala.com/v1` | API base. |
| `api_key_file` | `phala-api-key` | Secret file; `$PHALA_API_KEY` is the fallback. |
| `model` | `qwen/qwen3.8-27b` | Shown in `/percept/health` only. The request body names the model. |
| `aci_verified` | `true` | Shown in `/percept/health` only. |
| `timeout_s` | `180` | Read timeout. |

The key is added to the request; the body and the answer pass through unchanged. The
local routes `/see` and `/vl` never use this API.

### Sidecars and remote servers

| Section | Keys and defaults | Route |
|---|---|---|
| `video_embed` | `enabled false`, `url http://127.0.0.1:7503`, `model mlx-community/Qwen3-VL-Embedding-2B-8bit`, `fps 1`, `max_frames 64`, `total_pixels 7864320`, `cache_limit_gb 2` | `/percept/video-embed` |
| `apple_vision` | `enabled false`, `url http://127.0.0.1:7504` | `/percept/aesthetics`, `ocr`, `labels`, `featureprint` |
| `gliner` | `enabled false`, `url http://127.0.0.1:7505`, `model fastino/GLiNER2.5-Decide`, `extract_model fastino/gliner2.5-base-v1` (empty turns `/gliner2-extract` off), `threads 0` (torch default) | `/gliner2-decide`, `/gliner2-extract` |
| `embed8b` | `enabled false`, `url http://127.0.0.1:7509`, `weights ""` (the MLX copy to load: a folder or a Hugging Face id; required), `model Qwen/Qwen3-VL-Embedding-8B` (the name answers carry), `precision 8bit-mlx`, `cache_limit_gb 2` | `/percept/embed-8b` |
| `siglip2` | `enabled false`, `url http://127.0.0.1:7510`, `model google/siglip2-so400m-patch14-384`, `device auto` (`mps` when there is one, else `cpu`) | `/percept/siglip2` |
| `iqa` | `enabled false`, `url http://127.0.0.1:7511`, `model pyiqa/topiq_nr`, `device cpu`, `long_side_max 1024` | `/percept/iqa` |
| `rerank` | `enabled false`, `url http://127.0.0.1:7512`, `model Qwen/Qwen3-VL-Reranker-2B`, `device auto` (`mps` when there is one, else `cpu`), `image_tokens 512`, `batch 8`, `max_documents 100` | `/percept/rerank` |
| `face` | `enabled false`, `url http://127.0.0.1:7507`, `timeout_s 60` | `/percept/face` |
| `dino` | `enabled false`, `url http://127.0.0.1:7506`, `timeout_s 60` | `/percept/dino` |

`video_embed`, `apple_vision`, `gliner`, `embed8b`, `siglip2`, `iqa`, `rerank`, `vlm.local` and
`vlm.jev` are processes on
this machine. `iris start` raises each enabled one, `iris stop` stops it, and its port
is the port in its `url`. `face` and `dino` are one fixed machine each, which Iris only
relays to and never starts; the servers are in `deploy/face` and `deploy/dino`. A
disabled section makes its routes answer 503 `capability_unconfigured`.

## `local_models_load_at_boot: false`

With `false`, `irisd` loads no weights and downloads nothing. `/iris/health` stays
`ok` with `local_models_load_at_boot: false`. The health field is the value the
running `irisd` started with; a value set since then shows as `target` in
`GET /iris/controls` until `irisd` is restarted. Then:

- `/see`, `/see_embed`, `/vl`, `/embed`, `/segment` and `/warmup` answer 503
  `capability_unconfigured` with hint `local_models_load_at_boot`.
- `/generate_text` and `/compose` do the same unless `vlm.local` is enabled, in which
  case the local caption server writes the text.
- `/see_pose`, `/aes` and `/compose2` still load their model on first use, because
  that is what they are for.
- `/percept/segment`, `/percept/embed` and `/percept/pose` work only while a remote
  percept node is up.

Use it when another local model needs the whole machine, or when you want a remote-only
install.

## A remote-only setup

This is `config.example.toml` at the repository root. It loads no local model, and
sends captions to one hosted API.

```toml
local_models_load_at_boot = false

[percept]
enabled = false

[phala]
enabled = true
api_key_file = "phala-api-key"

[render]
url = ""
```

Save it as `~/.config/subtexture/iris/config.toml` and put the key in
`~/.config/subtexture/secrets/phala-api-key` (mode 600) or export `PHALA_API_KEY`.
`render.url = ""` makes `/render` answer 503 `capability_unconfigured`; see the note above.

What you get with it: `GET /iris/health` with `ok: true` and `configuredCapabilities`
of `["percept/vlm"]`, and `POST /percept/vlm`, which forwards your chat-completions request to
the hosted API and returns its answer. Nothing else is available:

| Route | Answer |
|---|---|
| `/see`, `/see_embed`, `/vl`, `/embed`, `/segment`, `/warmup`, `/generate_text`, `/compose` | 503 `capability_unconfigured` (hint `local_models_load_at_boot`) |
| `/percept/segment`, `/embed`, `/pose`, `/depth` | 503 `capability_unconfigured` (hint `percept.enabled = true`) |
| `/percept/vlm-jev`, `/percept/video-embed`, `/percept/aesthetics`, `ocr`, `labels`, `featureprint`, `/gliner2-*`, `/percept/face`, `/percept/dino` | 503 `capability_unconfigured`, one per disabled section |
| `/move` | 503 `capability_unconfigured` (hint `paths.hy_motion_spike`) |
| `/render`, `/upscale` | 503 `backend_down` unless a render server is reachable at `render.url` |
| `/gen` | 404 unless `gen.url` is set |

To add remote perception without local models, set `[percept]` to
`enabled = true`, `mode = "nodes"` with your own nodes, or point `vlm` at your caption
nodes. `irisd` still runs in this setup because the door starts it, but it holds no
weights. `/see_pose` and `/aes` can still run locally if their extras are installed.

## Error body for an unconfigured capability

```json
{"error": "capability_unconfigured",
 "capability": "vlm",
 "hint": "set vlm.local.enabled, vlm.enabled or phala.enabled in ~/.config/subtexture/iris/config.toml",
 "unavailable": "vlm", "reason": "backend_down", "scope": "fleet",
 "detail": "no caption backend is configured (vlm.local, vlm, phala)"}
```

Status 503 with `Retry-After: 10`. Program against `error` and `capability`: they are
stable. The older fields (`unavailable`, `reason`, `scope`, `detail`) remain for callers
that read them. A caller that sees `capability_unconfigured` should stop retrying,
because the answer will not change until the configuration does. Routes served by
`irisd` itself (such as `/see` with models off) return the same keys with
`unavailable: "models"` and `scope: "irisd"`.

## Advanced

Keys most installs never set.

**Local caption server (`vlm.local`).** Runs a `llama-server` on this Mac that the door
starts with `iris daemon start`. Needs a `llama-server` built from the PrismML llama.cpp
fork, because stock llama.cpp cannot load this model.

**Bonsai-JEV (`vlm.jev`).** Calibrated yes/no, 0-5 and multiple-choice answers at
`/percept/vlm-jev`: a second `llama-server` on the same weights plus an adapter.

**Node reallocation (`salad`).** Under `percept` or `vlm`: `{org, project, group,
api_key_file}`. When set, Iris asks the cloud provider for a replacement machine when a
node stays relayed or fails 80% of its health checks for 15 minutes. Unset means never.
The key is the secret file `salad-api-key` or `$SALAD_API_KEY`.

| Key | Default | Meaning |
|---|---|---|
| `local.enabled` | `false` | Run a local `llama-server` on this Mac. The door starts it with `iris start`. |
| `local.url` | `http://127.0.0.1:7508` | Its address; its port is read from here. |
| `local.bin` | empty | Required when enabled. Path to a `llama-server` binary built from the PrismML llama.cpp fork (stock llama.cpp cannot load this model). |
| `local.model_dir` | empty | Required when enabled. Folder holding the two GGUF files named below. |
| `local.model_file`, `local.mmproj_file` | `Ternary-Bonsai-2-27B-PQ2_0.gguf`, `Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf` | The model and its vision projector. |
| `local.alias` | `prism-ml/ternary-bonsai-2-27b` | Model name the server reports. |
| `local.reasoning_effort` | `medium` | The model template's reasoning level. |
| `local.ctx_size`, `local.parallel` | `40960`, `4` | Context size and parallel slots (`ctx_size / parallel` tokens each). |
| `local.kv_type` | `q8_0` | KV cache type. |
| `local.image_max_tokens` | `1024` | About one megapixel per image. |
| `local.temp`, `local.min_p`, `local.repeat_penalty` | `0.6`, `0.05`, `1.05` | Sampling. |
| `local.max_in_flight` | `4` | Match `parallel`. This weights routing; it never refuses a call. |
| `local.timeout_s` | `300` | Longest wait for this server, queue time included; past it the next backend is tried. 0 waits without limit. |
| `jev.enabled` | `false` | Bonsai-JEV: calibrated yes/no, 0-5 and multiple-choice answers at `/percept/vlm-jev`. A second `llama-server` on the same weights plus an adapter. |
| `jev.url`, `jev.llama_port` | `http://127.0.0.1:7502`, `7501` | The decision wrapper and its `llama-server`. |
| `jev.dir` | empty | Required when enabled: folder with `adapter/adapter.gguf` and `decision.json`. |
| `jev.ctx_size`, `jev.parallel` | `4096`, `1` | Server sizing. |
