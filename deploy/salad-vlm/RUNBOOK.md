# salad-vlm on SaladCloud — Qwen 3.8 27B FP8 on RTX 5090 (32 GB)

> **RETIRED 2026-09-18 — captions run from `../salad-vlm-llama` now**, the same model
> as Q6_K weights under llama.cpp. FP8 under vLLM takes 28.9 GiB of the card's 31.8 and
> leaves a 2048-token window that must hold the image, the prompt AND the answer, so
> long answers were cut off mid-JSON with no error. llama.cpp books the same 8-bit KV
> cache at roughly a fifth the memory per token, which ends that. This directory and
> its stopped group are kept for rollback; group and image names below are historical.

Build, deploy and verify the `vlm-b` group: Qwen/Qwen3.8-27B-FP8 served by vLLM on an
RTX 5090, reached over the tailnet (`tag:vlm`), relayed by the Iris web server's
`/percept/vlm` (src/iris/vlm.py). Read arke/deploy/salad/RUNBOOK.md first — every trap
there (quota, groups that never start, merge-patch env replacement, TS_DEBUG_MTU,
kaniko rules) applies here unchanged.

## 1. What runs on the node

| piece | setting |
|---|---|
| model | `Qwen/Qwen3.8-27B-FP8`, fetched at boot into `/app/models/qwen3.8-27b-fp8` (81 files, 27 GB) |
| engine | vLLM, `--attention-backend TRITON_ATTN`, `--kv-cache-dtype fp8`, `--reasoning-parser qwen3`, eager mode |
| card | RTX 5090 32 GB, Salad class `851399fb-7329-4195-a042-d6514b28cf33` (Blackwell, sm_120); the entrypoint refuses anything under `MIN_VRAM_MIB` |
| listeners | `:8000` nginx allowlist (Basic auth from `VLM_API_AUTH`) → `:8001` vLLM on loopback |
| tailnet | `tag:vlm`, hostname `salad-vlm-<machine id>` |

Measured on a datacenter Blackwell card (RunPod RTX PRO 6000, 2026-09-16), from vLLM's
own accounting: the loaded model takes **28.54 GiB**; with `MAX_NUM_SEQS=2`,
`MAX_MODEL_LEN=2048` and `--max-num-batched-tokens 2048` the working memory is
0.41 GiB. A 5090 has 31.84 GiB, so `GPU_MEMORY_UTILIZATION=0.95` leaves about 1 GiB of
KV cache: two captions in flight. At the earlier defaults (8192 batched tokens, four
sequences, 0.90) the same card was 0.2 GiB short of serving one request, which is what
"Engine core initialization failed" meant on every Salad node before that.

## 2. Images

Tags live in the one private Docker Hub repo `goodlux/salad-forge`:

- `vlm-v1.2` — the full build (`Dockerfile.full` on a RunPod pod with
  `build-pod-kaniko.sh`; base == the pod's own image, RUNBOOK rule 1).
- `vlm-v1.6` — v1.5 plus the boot log: the entrypoint tees everything to `/var/log/vlm.log`
  and nginx serves it at `/vlm.log` behind the API password (Salad shows logs only in its portal).
- `vlm-v1.5` — v1.2 plus the current `entrypoint.sh` (the v1.3/v1.4 entrypoint passed
  `--limit-mm-per-prompt` with a stray brace and restart-looped). **This is the deploy
  default.** ~15 GB; weights are fetched at boot.
- `vlm-v2.0` — 40 GB with the weights baked in. **Do not use it**: it could not finish
  pulling inside Salad's startup window, nor in 1 h 50 on a datacenter host.

An entrypoint-only change is one layer on the previous tag, built from the Mac in
seconds (`Dockerfile` here builds the same layer on a pod, for when crane is not at hand):

    mkdir -p stage && cp entrypoint.sh stage/ && chmod 755 stage/entrypoint.sh
    (cd stage && tar --format=ustar --uid 0 --gid 0 -cf ../layer.tar entrypoint.sh)
    crane auth login index.docker.io -u goodlux --password-stdin < ~/.config/arke/dockerhub-push.token
    crane append -b docker.io/goodlux/salad-forge:vlm-v1.5 -f layer.tar -t docker.io/goodlux/salad-forge:vlm-v1.6

Prove a new tag on a RunPod pod before Salad sees it: `runpodctl pod create` with the
image, the real `TS_AUTHKEY`, `VLM_API_AUTH` from `~/.config/arke/vlm-api-auth`, a
`--terminate-after` an hour out, and a watcher that keeps every log poll in a file
(RunPod's log endpoint returns only the newest hundred lines, and vLLM's traceback
pushes the engine's root-cause line out of it). A Blackwell card is required: vLLM
refuses the fp8 KV cache on Ampere.

## 3. Deploy

Credentials come from `~/.config/arke/` and nowhere else:

```bash
SALAD_API_KEY=$(cat ~/.config/arke/salad-api-key) \
DOCKERHUB_TOKEN=$(cat ~/.config/arke/dockerhub.token) \
TS_AUTHKEY=$(cat ~/.config/arke/ts-authkey-vlm) \
VLM_API_AUTH=$(cat ~/.config/arke/vlm-api-auth) \
REPLICAS=1 PRIORITY=low ./deploy-salad.sh
```

What the script sets, and why:

- group `vlm-b` (deleted group names stay reserved on Salad — roll to `vlm-c`), one
  replica, 8 vCPU, 32 GB RAM, 4 GB shm, 100 GB disk, US only, started explicitly
  (a created group never starts itself).
- env: `GPU_MEMORY_UTILIZATION=0.95`, `MAX_MODEL_LEN=2048`, `MAX_NUM_SEQS=2`,
  `VLLM_EXTRA_ARGS="--max-num-batched-tokens 2048"`, `ENFORCE_EAGER=1`,
  `LIMIT_MM_PER_PROMPT={"image": 1}`, `MM_PROCESSOR_KWARGS={"max_pixels": 1003520}`,
  `TS_DEBUG_MTU=1150`, the WSL2 pin-memory and FlashInfer-off variables (Salad hosts
  are Windows machines running WSL2; FlashInfer's JIT check fails on sm_120).
- probes: liveness `/healthz` from 180 s; startup `/healthz` with a 1200 s delay,
  120 s period, 20 failures. Salad caps each of those at exactly that, so 60 minutes
  is the widest window there is — and it starts when the container starts, after the
  image pull, so it only has to cover the weight fetch and vLLM's start.
- `api_auth` in `~/.config/iris/iris.yml` under `vlm:` must equal `VLM_API_AUTH`, or
  every relayed request is a 401 from the node's nginx.

## 4. Verify

```bash
tailscale status | grep salad-vlm-                       # the node, online
curl http://<node-ip>:8000/healthz                       # 200 once vLLM serves
curl -u "$VLM_API_AUTH" http://<node-ip>:8000/vlm.log   # the node's boot and vLLM log
curl -s -u iris:<secret> http://<node-ip>:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen/qwen3.8-27b","messages":[{"role":"user","content":"Describe your capabilities in one sentence."}],"max_tokens":60,"chat_template_kwargs":{"enable_thinking":false}}'
curl -s localhost:1215/percept/health | jq .vlm          # the roster the Iris web server sees
curl -si localhost:1215/percept/vlm -H 'Content-Type: application/json' -d '{…the same body…}'
```

The relayed answer carries `X-Iris-Backend: salad-vlm-<id>` and `X-Iris-Latency-Ms`;
the body is vLLM's own, untouched. An image caption of a 768×512 PNG took 3.4 s cold
and 1.8 s warm direct to the node, 1.6 s through the relay (2026-09-16, PRO 6000).
