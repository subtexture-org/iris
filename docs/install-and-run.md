# Install and run Iris

## Requirements

| Need | For |
|---|---|
| Python 3.13 or later | everything |
| [uv](https://docs.astral.sh/uv/) | installing and running |
| Mac with Apple Silicon | the MLX models: captions (`/see`, `/vl`), embeddings, segmentation, `/generate_text`, `/compose` |
| 18 to 24 GB of unified memory | the default model set, resident (see `tier` in the configuration doc); 16 GB is workable at `tier: medium` |
| macOS 15 and `swiftc` (Xcode command line tools) | the Apple Vision routes (`/percept/aesthetics`, `ocr`, `labels`, `featureprint`); the Swift helper is compiled on first start |
| `lsof` | `iris` and `irisd` find processes by the port they listen on; it ships with macOS |

What works without MLX or Apple Silicon: the door itself and everything it only
relays. That is `/percept/vlm` to a hosted or self-run caption server,
`/percept/segment|embed|pose|depth` to remote percept nodes,
`/percept/face`, `/percept/dino`, `/gliner2-*` (CPU, `gliner` extra), `/render`,
`/upscale` and `/gen` through Arke. Iris is developed and tested on macOS only; a
remote-only install on another OS is not something this project checks. See the
remote-only setup in [the configuration doc](configuration.md).

## Install

```bash
git clone https://github.com/repolex-ai/iris.git
cd iris
uv sync
```

`uv sync` installs the core dependencies, including `mlx-vlm`, `mlx-lm`,
`mlx-embeddings`, `torch` and the web stack, and the `pytest` dev group.

Optional extras, each added with `--extra <name>` (combine them in one command):

| Extra | Adds | Used by |
|---|---|---|
| `segment` | SAM3 (`mlx-sam3`) and OpenCV | `/segment` and `/percept/segment` in local mode |
| `pose` | `onnxruntime`, `rtmlib` | `/see_pose` and `/percept/pose` in local mode |
| `aes` | `transformers`, `einops`, `timm` | `/aes` |
| `gliner` | `gliner2` | `/gliner2-decide`, `/gliner2-extract` |
| `siglip2` | `transformers`, `sentencepiece` | `/percept/siglip2` |

```bash
uv sync --extra pose --extra gliner
```

Two routes need a step that an extra cannot do:

- `/percept/iqa` needs `pyiqa`, installed without its dependency list (which would
  replace OpenCV):

  ```bash
  uv pip install --no-deps pyiqa==0.1.17 addict==2.4.0 facexlib==0.3.0 filterpy==2.0.0
  ```

- `/percept/embed-8b` needs an MLX copy of the model, made once from the official
  weights (about 16 GB to download, about 9 GB kept), then named in `embed8b.weights`:

  ```bash
  python -m mlx_embeddings.convert --hf-path Qwen/Qwen3-VL-Embedding-8B \
      --mlx-path ~/.cache/iris-models/Qwen3-VL-Embedding-8B-8bit -q --q-bits 8
  ```

The `segment` extra depends on `mlx-sam3`, which is not on PyPI. uv installs it from
git, pinned to one commit of `github.com/subtexture-org/mlx_sam3` (`[tool.uv.sources]`
in `pyproject.toml`). SAM3 and its weights are under Meta's SAM License; the
weights download from Hugging Face (`mlx-community/sam3-image`) on first use. Without the extra, `/segment`
fails when it first loads SAM3.

Model weights are fetched from Hugging Face on first use or at first start and cached
under `~/.cache/huggingface`. RTMW pose weights go to `~/.cache/rtmlib`.

## Start and stop the whole rig

`iris` is the door. It manages the whole rig: itself, `irisd`, every enabled sidecar,
and Arke when `render.ensure_arke_cmd` is set.

```bash
uv run iris daemon run                  # foreground, logs also on the terminal
uv run iris daemon start                # detached; returns when /iris/health answers
uv run iris daemon stop [--door-only]
uv run iris daemon restart [--door-only]
uv run iris daemon status [--json]
uv run iris controls [--json]           # what can be switched, and how each stands
uv run iris set <id> <value>            # change one control; on or off for a toggle
uv run iris set <id> --default          # put it back to what the config files say
uv run iris config show [--json]        # the config in effect and which file set what
uv run iris config check [--json]       # problems in the config; exit 1 on an error
uv run iris set models.restart on       # restart the model process
```

`controls` and `set` talk to the running door; see "Controls" in the
[HTTP API](http-api.md). They send the token given with `--token` or in
`SUBTEXTURE_TOKEN`. With neither, they ask `git lex identity token --owner` for the
machine owner's token, so the person who owns the machine types `iris set <id> <value>`
and nothing else. git-lex refuses that inside an agent's session; a read then uses
the session's own token, and a change is refused. In enforced mode `set` needs the
machine owner's token. `set` exits 0 when the
change was taken, 1 when it was refused, and 3 when the door is not running.

`iris start`, `iris stop`, `iris restart` and `iris status` are the same commands
without `daemon`; `iris start` detaches exactly as `iris daemon start` does, and so does
Arke's `arke start`. The examples here use the `daemon` verbs. After `uv sync` the `iris` and `irisd` scripts are also in
`.venv/bin/`.

- **`start`** runs the door detached and waits up to `server.start_timeout_s` (90 s)
  for `GET /iris/health` to answer. It exits 0 when it does, and 1, with the tail of
  the log, when the door exits first or does not answer in time. If the door is
  already up it says so and exits 0. If the port is held by something that does not
  answer `/iris/health`, it exits 1.
- **At boot** the door starts, in this order, a managed Arke (if configured), `irisd`
  (if `mlx.managed` is true and its port is silent), and each enabled sidecar. Each
  step is best effort; a failure is logged and the door keeps serving. The models
  take about a minute to load, and health shows `ready` false until they have.
- **`stop`** stops the door, then the sidecars, `irisd` and a managed Arke, in that
  order. Each gets a SIGTERM and a drain period (the door 5 s, `irisd` and Arke up
  to 150 s so an in-flight request can finish), then SIGKILL. `--door-only` stops or
  restarts only the door and leaves the loaded models and Arke running, which is the
  right choice after a change to door code or to door-side configuration.
- **`restart`** is `stop` then `start`.
- **`status`** prints one line per component (door, `irisd`, Arke, each enabled
  sidecar) built from `GET /iris/health`. It exits 0 when the door reports `ok` and 1
  otherwise. `--json` prints the `/iris/health` body, or
  `{"ok": false, "service": "iris", "port": 7406, "down": ["iris"]}` when the door is
  not answering.
- Wrong arguments print the usage text and exit 2. `--door-only` is accepted only by
  `stop` and `restart`, and `--json` only by `status`.

Nothing restarts a component that dies. The door watches `irisd` and a managed Arke
every 15 seconds. After two consecutive misses it marks them `down` in the health
body, prints a banner to its log every minute, and (with `server.notify: true`, on
macOS) posts a notification when it goes down and when it returns. Putting the
component back is your decision: `irisd start`, or `iris restart`.

## Run the model process alone

`irisd` is the MLX process. Cycle it on its own to change `tier` or a model without
interrupting renders or relays in the door.

```bash
uv run irisd start       # foreground; logs to the terminal and to irisd.log
uv run irisd stop        # SIGTERM, waits up to 150 s for the port to free
uv run irisd restart     # stop, then start in this terminal
uv run irisd status      # READY or LOADING, pid, tier, per-model state
```

`irisd start` stays in the foreground. The door spawns a missing `irisd` only at its
own boot, so after `irisd stop` start it again yourself. `irisd` binds `mlx.port`
(7500) on `127.0.0.1` only, whatever `server.host` is. It is not meant to be called
directly, and it does no authentication.

## Where files go

State lives under `<state>`, which is `$SUBTEXTURE_STATE_DIR`, else
`$XDG_STATE_HOME/subtexture`, else `~/.local/state/subtexture`.

| Path | What |
|---|---|
| `<state>/run/<name>.pid` | pid files: `iris` (the door), `irisd` (written when the door starts it), `arke`, and one per sidecar (`iris-vlm-local`, `iris-vlm-jev`, `iris-vlm-jev-llama`, `iris-video-embed`, `iris-apple-vision`, `iris-gliner`). A pid file is a hint: a pid is only signalled after its port or command line is checked. |
| `<state>/logs/iris.log` | the door |
| `<state>/logs/irisd.log` | the model process |
| `<state>/logs/iris-<sidecar>.log` | each sidecar (same names as above) |
| `<state>/iris/memlog.csv` | memory samples, one row per `memlog.interval_s` |

Logs are line-flushed so the last line survives a kill for memory. Each is capped at
`server.log_max_mb` (50 MB) with `server.log_keep` (1) old files, so the worst case on
disk is 100 MB per log. Lines in the door and `irisd` logs start with a local
timestamp. `GET /meminfo` returns a live memory snapshot (MLX unified memory plus the
system view); `?append=true&note=<tag>` also writes a row to the CSV.

Configuration and secrets are under `~/.config/subtexture/` (see the configuration
doc). `irisd` also writes a 1x1 placeholder image to `~/.config/iris/dummy.png` on
first start, because `mlx_vlm` requires an image argument even for text-only work.

## Health

```bash
curl http://127.0.0.1:7406/iris/health
```

`GET /iris/health` reads only memory (a background poller probes `irisd` and the
sidecars every 10 seconds), so it answers in milliseconds whatever the models are
doing. It always answers 200 with a body; read `ok`, not the status code. It needs no
token in either auth mode.

| Field | Meaning |
|---|---|
| `ok` | true when `irisd` answers, every model it should hold is loaded (unless models are off on purpose), every enabled sidecar is up, and no alarm is standing |
| `down` | present when `ok` is false: the names of what is failing (`irisd`, `models`, `arke`, or a sidecar name) |
| `service`, `role`, `version`, `port`, `startedAt` | `"iris"`, `"door"`, package version, door port, start time (UTC) |
| `authMode` | `permissive` or `enforced`, the current auth mode (see the configuration doc) |
| `authModeError` | present only when the auth mode setting is malformed; the door then behaves as enforced |
| `config_source` | the override file in use followed by `(over iris.default.yml)`, or the packaged default alone |
| `configuredCapabilities` | the kinds of work this config can serve once the processes behind it are up. Each name is the key `last2h.byKind` uses for the same work, for example `percept/embed`, `percept/face`, `gliner2-extract`, `render`, `see`; `gen` stands for every `gen/<kind>`. It is computed from config alone and does not say that the backend is reachable. `percept/depth` is listed while a remote percept node is known, and `percept/segment`, `percept/embed` and `percept/pose` while a node or a local model is. |
| `ready` | `{sam3, vl, embed, text}`: which MLX models are resident in `irisd` |
| `local_models_load_at_boot` | the config value of the same name, as the running `irisd` started with it; when false, `ready` stays false and that is not a fault |
| `sidecars` | one entry per probed process: `irisd`, `vlm.local`, `vlm.jev`, `video_embed`, `apple_vision`, `gliner`, `embed8b`, `siglip2`, `iqa`, `face`, `dino`. Each has `enabled` and `url`; an enabled one also has `up`, `status`, `ms`, `age_s`, and `busy` (accepted the connection but is working), `loading` (answers but its model is not loaded) or `error`. A helper that names what it runs in its health answer also has `model`, and `provider` and `backend` when it sends them |
| `upstreamLastAnswer` | for each enabled process: `status` (`up`, `busy`, `loading`, `down`), `ok`, `detail`, and the time of the probe |
| `percept` | the percept node roster: each remote node and whether it is ready |
| `last2h` | request counts over the last two hours, see below |

`last2h` has `processed` (responses with a status below 500), `failed` (responses
with status 500 or above; a request is counted in one or the other, never both),
`meanMs`, `p95Ms`, `maxMs` (timings over both), `byKind` (the same counts per route family, for example
`percept/vlm`, `render`, `gen/ltx`, `see`), and 24 five-minute buckets:
`bucketSeconds`, `bucketStartEpoch`, `processedBuckets`, `failedBuckets` (oldest
first). `GET` requests and requests refused by the auth gate are not counted.

`GET /health` answers the same question with a live probe of `irisd` instead of the
poller's last reading. It adds `alarm` (text, when something is down), `tier`,
`models` (the model ids), `mlx` (`url`, `up`, `busy`, `age_s`) and, when `gen.url` is
set, a `gen` summary of which kinds have a server up. It waits at most half a second
on a busy `irisd`. `irisd` has its own `GET /health` on port 7500, which is what the
door probes.

```bash
curl http://127.0.0.1:7406/iris/whoami
```

`GET /iris/whoami` says who the door takes the caller to be:
`{"identity": "subtexture", "caller": null, "actor": null, "service": "iris",
"authMode": "permissive"}`. With a valid token, `caller` is the token's address,
`actor` names the service when a service token was used, and `username`, `squad`,
`genesis`, `scope` and `expires` are added. A token that is not accepted gets 401 in
either mode.
