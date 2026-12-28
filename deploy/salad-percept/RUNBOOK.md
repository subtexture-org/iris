# percept on SaladCloud — build, deploy, verify

Iris's small gazes (segment = SAM3, pose = RTMW, embed = Qwen3-VL-Embedding-2B, depth =
Depth Anything V2 Base) on a 12 GB CUDA card, reached over the tailnet, in the salad-forge v2.2 node shape.
The Mac keeps captions and compose. Read arke/deploy/salad/RUNBOOK.md first — every
trap there (quota, pending groups, merge-patch env replacement, TS_DEBUG_MTU, kaniko
rules) applies here unchanged.

## What is in the image

| piece | source | VRAM |
|---|---|---|
| SAM3 image model | `sam3.pt` — facebook/sam3 (gated) or a mirror with the same sha256; `fetch-models.sh` refuses any other bytes | 3.4 GB |
| RTMW-x-l whole-body pose + YOLOX-m | rtmlib's own download, cached at build | < 1 GB |
| Qwen3-VL-Embedding-2B (bf16) | Qwen/Qwen3-VL-Embedding-2B | 4.0 GB |
| Depth Anything V2 Base (fp16) | depth-anything/Depth-Anything-V2-Base-hf, fetched at build | < 0.5 GB |

All four models fit on a 12 GB card (~9.7 GB VRAM resident, ~17.5 GB container image
including the `runpod/pytorch` base). `/embed` accepts up to 32,768 tokens (overridable
via `EMBED_MAX_LENGTH`) and reports `input_tokens` and `truncated` on every answer.
Model work runs on a worker thread while `/healthz` runs on the event loop so a busy
node continues answering health probes.

Compared against the Mac's 8-bit MLX models on the same inputs: embed cosine ~0.998
(0.995 on a 128 px image), pose keypoints mean 0.6 px off, segment boxes IoU 0.96–0.998.
The embed path is a transliteration of `mlx_embeddings`' `qwen3_vl` so vectors share
one embedding space — do not alter the pooling or template.

## Build (RunPod pod, bare kaniko)

1. Pod: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, a GPU with **CUDA 12.x on
   the host** — pass `allowedCudaVersions: ["12.4","12.6","12.8","12.9"]` on the REST
   create (hosts on CUDA 13.0 drivers can fail `cuInit` with this base image). 150 GB disk.
2. Ship this directory to `/workspace/ctx` (the ssh proxy needs a PTY; pipe a
   base64 heredoc through `ssh -tt`, `stty -echo` first for anything large).
3. `HF_TOKEN=<token> CTX=/workspace/ctx ./fetch-models.sh` — Qwen, rtmlib, then
   SAM3 with the sha256 check. `hf download` 1.30 treats `--exclude` patterns as
   filenames; the script does not use it.
4. Test before building: `pip install` the Dockerfile's list, start
   `uvicorn app:app --port 7862` with `SAM3_CHECKPOINT`, `HF_HOME`, `HF_HUB_OFFLINE=1`,
   `XDG_CACHE_HOME` pointed at the ctx models, and verify `/pose`, `/embed`, `/segment`
   and `/depth` against the local answers above. Port 7861 is taken by the base image's nginx.
5. `/kaniko/executor … --no-push --tar-path=/workspace/percept-v1.tar` (build-tar
   shape, ~25 min), then `crane push` with a docker config written from a base64
   heredoc — `crane auth login --password-stdin` through the PTY proxy mangles the
   token (401 "incorrect username or password" with a token that works from the Mac).
   Log to `/proc/1/fd/1` as well as a file.
6. Tag: `<account>/<repo>:percept-v1.1` — a second tag in the one private repo the
   free plan allows (tags are unlimited; repos are not).
7. **Two pythons.** The runpod base has `/usr/bin/python3` and `/usr/local/bin/python`
   (the one with torch). A bare `pip` in a build step installed everything on the
   wrong one; v1 booted, joined the tailnet, and died at "No module named uvicorn"
   on every node — invisible on Salad, which shows no container logs. Found by
   running the image as a RunPod pod (`registry` = a saved Docker Hub credential id)
   and reading `stream-pod-logs`. Every pip/python in the Dockerfile and entrypoint
   is now `/usr/local/bin/python -m …`. `Dockerfile.layered` puts the fix on top of
   v1 as one ~2 GB layer.
8. Salad group RAM: 24 GB (`resources.memory` 24576). At 12 GB the models' CPU-side
   load could be killed before reaching the card.

## Build, one file at a time (no pod, ~10 s)

When only `app.py` or `nginx.conf` changes, do not rebuild: put the file on as one
layer from the Mac, at the path the image expects (`/app/percept/app.py`,
`/etc/nginx/percept.conf`).

    mkdir -p stage/app/percept && cp app.py stage/app/percept/ && chmod 644 stage/app/percept/app.py
    (cd stage && tar --format=ustar --uid 0 --gid 0 -cf ../layer.tar app)
    crane auth login index.docker.io -u "$DOCKERHUB_USER" --password-stdin < "$DOCKERHUB_PUSH_TOKEN_FILE"
    crane append -b "$BASE_IMAGE" -f layer.tar -t "$NEW_IMAGE"
    crane config "$NEW_IMAGE" | jq .config.Entrypoint   # ["/entrypoint.sh"]

`crane append` keeps the base image's config (entrypoint, env) and pushes only the
new layer. Verify the result live before retiring the old group: create the new group
alongside, wait for its node's `/healthz` 200, call `/pose`, `/embed`, `/segment` and
`/depth` on that node directly, then delete the old group.

## Deploy

`deploy-salad.sh` — 12 GB classes (RTX 3060 12 GB by default), low priority,
env `TS_AUTHKEY` (a tailnet key tagged `tag:percept`),
`TS_TAG=tag:percept`, `PERCEPT_API_AUTH` (`user:pass`, matching `percept.api_auth_file` in Iris),
`TS_DEBUG_MTU=1150`. Tailscale side: `tag:percept` in `tagOwners` and a grant
`autogroup:member → tag:percept tcp:8000`; nothing grants `src: tag:percept`.

Iris side: `percept:` block in config (`enabled`, `mode: "nodes"`, `tag`, `port`, `bin`,
`api_auth_file`, `timeout_s`, `refresh_s`). In `nodes` mode `/percept/segment`,
`/percept/embed`, `/percept/pose` and `/percept/depth` route exclusively to these
nodes (no node ready → 503 `backend_down`, never a fallback to local models), while the
direct `/segment`, `/embed` and `/see_pose` routes always use `irisd`.

## Operational notes

- Salad counts replica quota across all container groups, running or stopped. Roll a
  change by creating the new group alongside at 1 replica, verifying a live node,
  deleting the old group, and scaling up.
- A fresh host pulls the ~17.5 GB image in 45–75 min; reallocating an instance that is
  still downloading restarts that pull from zero.
- **Every route lives in two files:** `app.py` serves it and `nginx.conf` allowlists it
  (`location = /...`); nginx answers 404 `{"detail":"not found"}` for anything not listed.

## Verify

- `curl http://<node>:8000/healthz` → `{"ok":true,"ready":{"pose":true,"sam3":true,"embed":true,"depth":true},"queue":{…}}`
- `curl -u iris:<secret> -F image=@x.png -F prompts=woman http://<node>:8000/segment`
- `curl -u iris:<secret> -F text=@long.txt http://<node>:8000/embed` → the vector plus
  `input_tokens` and `truncated`; check `truncated` before trusting a long embedding
- `curl -s localhost:7406/percept/health` → the node under `ready`, with its queues
- `curl -F image=@x.png localhost:7406/percept/pose` — answered by the node, with
  `model`, `precision`, `provider` in the body; the local `/see_pose` is untouched.
- Only `/segment`, `/embed`, `/pose`, `/depth` (POST, auth) and `/healthz` (GET) exist
  on :8000; everything else is 404.

## The Qwen 8B embedder node

The same image serves a node that holds only Qwen3-VL-Embedding-8B, set by environment:

| env | value |
|---|---|
| `PERCEPT_MODELS` | `embed` (only this gaze loads; the others answer 404) |
| `EMBED_MODEL` | `Qwen/Qwen3-VL-Embedding-8B` |
| `EMBED_QUANT` | `int8` (bitsandbytes 8-bit trunk, vision tower in bf16: fits a 12 GB card) |
| `PERCEPT_ROLE` | `qwen-8b-embedder` (the `role` in `/healthz`) |
| `TS_HOST_PREFIX` | `embed8b` (Iris tells this kind apart by hostname; it keeps `tag:percept`) |
| `PYTHONPATH` | `/app/pylib` (bitsandbytes, added as its own layer) |
| `HF_HUB_OFFLINE` / `HF_HUB_ENABLE_HF_TRANSFER` | `0` / `0`: the weights (~17 GB) download from the Hub at boot |

Build it with no build pod: on top of the percept tag, append one layer holding the
bitsandbytes wheel unpacked under `/app/pylib` and one holding `app.py` and
`entrypoint.sh`, then set the env with `crane mutate --env …`.

Deploy it as its own Salad group (one RTX 3060, low priority) with `deploy-salad.sh`'s
shape, but with TCP probes on port 8000 instead of `/healthz`: the boot download takes
longer than an HTTP startup probe allows, and `/healthz` stays 503 until the model is
hot. Iris routes by `/healthz`, so a loading node is never handed work.

In Iris, `/percept/embed-8b` goes to a ready `embed8b-…` node first and to this machine's
`embed8b` sidecar when none can take it. Percept gazes never go to an `embed8b-…` node,
and the percept healer leaves them alone.
