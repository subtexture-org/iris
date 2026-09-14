# salad-vlm on SaladCloud — Qwen 3.8 27B FP8 on RTX 5090 (32GB)

Runbook for building, deploying, and verifying the `salad-vlm` worker fleet.
Target hardware: NVIDIA GeForce RTX 5090 32GB (Blackwell `sm_120`), native FP8, connected directly over Tailscale WireGuard (`tag:vlm`).

---

## 1. Architecture & Specs

| Component | Setting |
|---|---|
| **Model** | `Qwen/Qwen3.8-27B-FP8` (Vision Tower + Vision Projector / `mmproj` intact) |
| **Inference Engine** | `vLLM` with Blackwell `sm_120` support |
| **Attention Backend** | `TRITON_ATTN` / `b12x` |
| **Speculative Decoding** | Built-in MTP (`num_speculative_tokens: 3`) |
| **Hardware** | RTX 5090 32GB (`851399fb-7329-4195-a042-d6514b28cf33`) |
| **VRAM Footprint** | ~26.5 GB weights + KV cache in FP8 |
| **Tailnet Tag** | `tag:vlm` |
| **Listener Ports** | `8000` (Nginx allowlist + Basic auth), `8001` (vLLM loopback) |

---

## 2. Building the Image (RunPod Build Pod)

Because Blackwell `sm_120` requires CUDA 12.8+ and torch compiled for compute capability 12.0, build the base image on a RunPod instance with CUDA 12.8:

1. **Start RunPod Pod:**
   * Template: `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`
   * GPU: Any CUDA 12.8-capable host with 100GB+ disk.
2. **Transfer Context:**
   ```bash
   scp -r deploy/salad-vlm user@<runpod-ip>:/workspace/ctx
   ```
3. **Build & Push Image with Kaniko / Docker:**
   ```bash
   cd /workspace/ctx
   docker build -t goodlux/salad-forge:vlm-v1.0 .
   docker push goodlux/salad-forge:vlm-v1.0
   ```
4. **Tag Standard:**
   `docker.io/goodlux/salad-forge:vlm-v1.0`

---

## 3. Deployment to SaladCloud

Run `deploy-salad.sh` with credentials sourced from `~/.config/arke/`:

```bash
SALAD_API_KEY=$(cat ~/.config/arke/salad-api-key) \
SALAD_ORG=repolex-ai \
SALAD_PROJECT=m3rc-magic \
DOCKERHUB_USER=goodlux \
DOCKERHUB_TOKEN=$(cat ~/.config/arke/dockerhub-push.token) \
TS_AUTHKEY=$(cat ~/.config/arke/ts-authkey-vlm) \
VLM_API_AUTH=$(cat ~/.config/arke/vlm-api-auth) \
GROUP_NAME=salad-vlm \
IMAGE=docker.io/goodlux/salad-forge:vlm-v1.0 \
REPLICAS=2 \
./deploy-salad.sh
```

### Critical Salad Constraints:
* **MTU:** `TS_DEBUG_MTU=1150` is hardcoded in the deploy script. Do NOT remove it.
* **WSL2 Pinned Memory:** Salad nodes run on Windows host machines via WSL2. To avoid `RuntimeError: UVA is not available` on vLLM, `VLLM_WSL2_ENABLE_PIN_MEMORY=1` and `VLLM_USE_V2_MODEL_RUNNER=0` are mandatory.
* **Blackwell FlashInfer Workaround:** On compute capability `sm_120` (RTX 5090), FlashInfer JIT checks fail (`RuntimeError: FlashInfer requires GPUs with sm75 or higher`). Disable FlashInfer via `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_USE_FLASHINFER=0`, and force `VLLM_ATTENTION_BACKEND=TRITON_ATTN`.
* **Startup Probe Window:** The container startup probe must accommodate weight download over residential WAN. Set `initial_delay_seconds: 1200`, `period_seconds: 120`, and `failure_threshold: 20` (60-minute window).
* **GPU Memory Utilization Margin:** On RTX 5090 (31.84 GiB), host display driver / PyTorch context consumes ~1.64 GiB leaving ~30.20 GiB free at startup. Setting `GPU_MEMORY_UTILIZATION: "0.93"` (29.61 GiB requested) leaves a 590 MiB startup safety margin while reserving 880 MiB for FP8 KV cache above the 28.75 GiB model weights.
* **Replica Quota:** Salad org quota counts replicas across ALL groups. Ensure render groups (`forge-3090-batch`) or test groups leave headroom for 2 replicas.

---

## 4. Verification

1. **Tailscale Node Check:**
   ```bash
   tailscale status --json | jq -r '.Peer[] | select(.Tags[]? == "tag:vlm") | "\(.HostName) \(.TailscaleIPs[0]) \(.Online)"'
   ```
2. **Node Healthz Check:**
   ```bash
   curl http://<node-ip>:8000/healthz
   # Returns HTTP 200 once vLLM is loaded and accepting requests
   ```
3. **Direct Chat Completion Test:**
   ```bash
   curl -s -u iris:<secret> http://<node-ip>:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen/qwen3.8-27b",
       "messages": [{"role": "user", "content": "Hello, describe your capabilities."}],
       "max_tokens": 100
     }'
   ```
4. **Door Passthrough Test:**
   ```bash
   curl -s http://127.0.0.1:1215/percept/vlm \
     -H "Content-Type: application/json" \
     -d '{
       "model": "qwen/qwen3.8-27b",
       "messages": [{"role": "user", "content": "Hello via Iris door."}]
     }'
   ```
   Inspect headers with `-i` to verify:
   * `X-Iris-Backend: salad-vlm-...`
   * `X-Iris-Device: NVIDIA GeForce RTX 5090`
   * `X-Iris-Precision: FP8`
   * `X-Iris-Latency-Ms: ...`
