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

The first three hot: 9.2 GB used on the card, 16 s from process start (measured before
/depth was added in c9bec1c). Image: ~17.5 GB (the runpod/pytorch base is most of it).
`percept-v1.7` (2026-09-16) is the first image that carries /depth: the new app.py,
nginx.conf and the Depth Anything V2 Base weights in the offline HF cache, layered on
percept-v1.6 with crane; depth's card and boot cost are unmeasured. `percept-v1.8`
(2026-09-20) is v1.7 + app.py only: the /embed input cap rose from 8192 tokens to the
model's documented 32768 and every /embed answer now carries `input_tokens` and
`truncated`, because the old cap cut anything past roughly 7,500 words and said
nothing. `EMBED_MAX_LENGTH` overrides the cap without a rebuild.
`percept-v1.9` (2026-10-08) is v1.8 + app.py only, to meet Pan's perception contract
(pan/docs/2026_10_08_PAN_PERCEPTION_CONTRACT.md): a model failure answers 500 and an
undecodable image 422 on all four routes, where they used to answer 200 with an empty
body that read as "found nothing"; /pose always sends `keypoints` (`[]` = nobody).
`percept-v1.10` (2026-10-14) is v1.9 + app.py + nginx.conf: model work runs on a worker
thread instead of the web loop, and /healthz runs on the loop, so a busy node still
answers its health check (on v1.9 one gaze froze the whole server and Iris read busy
as dead); nginx worker_connections 64 → 512, which ran out under Pan's load. Group
`percept-j`.

Verified against the Mac's own answers for the same image (2026-09-04, RunPod 3090):
embed cosine 0.998 (0.995 on a 128 px image), pose keypoints mean 0.6 px off, segment
boxes IoU 0.96–0.998. The embed path is a transliteration of mlx_embeddings' qwen3_vl
so the vectors land in the Pool's existing space — do not "improve" it.

## Build (RunPod pod, bare kaniko)

1. Pod: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, a GPU with **CUDA 12.x on
   the host** — pass `allowedCudaVersions: ["12.4","12.6","12.8","12.9"]` on the REST
   create (the MCP tool cannot). 2026-09-04: two community 4090 hosts on driver
   580.178 / CUDA 13.0 failed `cuInit` outright (error 999); a secure US-NC-1 4090
   never left "creating". A community 3090 on driver 550 worked. 150 GB disk.
2. Ship this directory to `/workspace/ctx` (the ssh proxy needs a PTY; pipe a
   base64 heredoc through `ssh -tt`, `stty -echo` first for anything large).
3. `HF_TOKEN=<token> CTX=/workspace/ctx ./fetch-models.sh` — Qwen, rtmlib, then
   SAM3 with the sha256 check. `hf download` 1.30 treats `--exclude` patterns as
   filenames; the script does not use it.
4. Test before building: `pip install` the Dockerfile's list, start
   `uvicorn app:app --port 7862` with `SAM3_CHECKPOINT`, `HF_HOME`, `HF_HUB_OFFLINE=1`,
   `XDG_CACHE_HOME` pointed at the ctx models, and run the three gazes against the
   Mac's answers (the compare script lives in the day-25 session scratch; rebuild it
   from the table above if lost). Port 7861 is taken by the base image's nginx.
5. `/kaniko/executor … --no-push --tar-path=/workspace/percept-v1.tar` (build-tar
   shape, ~25 min), then `crane push` with a docker config written from a base64
   heredoc — `crane auth login --password-stdin` through the PTY proxy mangles the
   token (401 "incorrect username or password" with a token that works from the Mac).
   Log to `/proc/1/fd/1` as well as a file.
6. Tag: `goodlux/salad-forge:percept-v1.1` — a second tag in the one private repo the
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
    crane auth login index.docker.io -u goodlux --password-stdin < ~/.config/arke/dockerhub-push.token
    crane append -b docker.io/goodlux/salad-forge:percept-v1.4 -f layer.tar -t docker.io/goodlux/salad-forge:percept-v1.5
    crane config docker.io/goodlux/salad-forge:percept-v1.5 | jq .config.Entrypoint   # ["/entrypoint.sh"]

`crane append` keeps the base image's config (entrypoint, env) and pushes only the
new layer. v1.4 and v1.5 (2026-09-05) were built this way. Verify the result LIVE
before the old group goes: create the new group alongside, wait for its node's
/healthz 200, call /pose, /embed and /segment on that node directly and check the
answer (and that /see_pose is a 404), then delete the old.

## Deploy

`deploy-salad.sh` — 12 GB classes only (3060 12GB is the workhorse), low priority,
env `TS_AUTHKEY` (tag:percept key, `~/.config/arke/ts-authkey-percept`),
`TS_TAG=tag:percept`, `PERCEPT_API_AUTH` (`~/.config/arke/percept-api-auth`),
`TS_DEBUG_MTU=1150`. Tailscale side: `tag:percept` in tagOwners and a grant
`autogroup:member → tag:percept tcp:8000`; nothing grants `src: tag:percept`.

Iris side: `percept:` block in iris.yml (`enabled`, `tag`, `port`, `bin`,
`api_auth`, `timeout_s`, `refresh_s`, `max_queue`). The nodes are reachable ONLY at
the door's `/percept/segment`, `/percept/embed`, `/percept/pose`, `/percept/depth`;
`/percept/health`
shows the roster and each ready node's per-model queue. The local `/segment`,
`/embed`, `/see_pose` never use them (2026-09-05). No node ready → 503
`backend_down`, never a fallback to the Mac. First caller: Pan.

## Live state (2026-09-20)

Group `percept-h`, image `percept-v1.8`, RTX 3060 12 GB only, 24 GB RAM, 1 replica,
priority low. `percept-g` (v1.7) stopped the same day after the roll, kept for
rollback. Measured on the 3060 after the roll: a 32,166-token text embeds whole in
10.5 s, a longer one stops at exactly 32,768 and reports `truncated`; all four models
plus a full-length embedding fit the 12 GB card. The quota is 10
replicas across ALL groups (forge-3090 holds 8), so a roll goes: old group → 1 replica,
new group at 1, verify, delete old, new group → 2. A fresh host pulls the 17.5 GB image in
45–75 min; reallocating a "downloading" instance restarts that from zero, so leave it
alone under 75 min. The route on the node is `/pose`; `/see_pose` is gone.

**A route lives in two files.** `app.py` serves it and `nginx.conf` allowlists it
(`location = /...`); nginx answers 404 `{"detail":"not found"}` for anything not
listed. v1.4 renamed the route in app.py only and shipped a node whose /pose was a
404 (found by calling the node directly — always do that before the old group goes).

## Verify

- `curl http://<node>:8000/healthz` → `{"ok":true,"ready":{"pose":true,"sam3":true,"embed":true,"depth":true},"queue":{…}}`
- `curl -u iris:<secret> -F image=@x.png -F prompts=woman http://<node>:8000/segment`
- `curl -u iris:<secret> -F text=@long.txt http://<node>:8000/embed` → the vector plus
  `input_tokens` and `truncated`; check `truncated` before trusting a long embedding
- `curl -s localhost:1215/percept/health` → the node under `ready`, with its queues
- `curl -F image=@x.png localhost:1215/percept/pose` — answered by the node, with
  `model`, `precision`, `provider` in the body; the local `/see_pose` is untouched.
- Only `/segment`, `/embed`, `/pose`, `/depth` (POST, auth) and `/healthz` (GET) exist
  on :8000; everything else is 404.
