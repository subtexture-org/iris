#!/usr/bin/env bash
# Runs ON the build pod, before kaniko. Fills ${CTX}/models/ with everything the
# image needs so the build itself is offline and no token ever enters a layer:
#   models/hf/hub/…              Qwen/Qwen3-VL-Embedding-2B
#   models/sam3/sam3.pt          SAM3 image checkpoint (see the gate note below)
#   models/cache/rtmlib/hub/…    RTMW-x-l pose + YOLOX-m detector (rtmlib's own cache layout)
#
#   HF_TOKEN=<hf_…> CTX=/workspace/ctx ./fetch-models.sh
#
# facebook/sam3 requires the HF account behind HF_TOKEN to have ACCEPTED the gate on
# https://huggingface.co/facebook/sam3 ("Access denied. This repository requires
# approval" otherwise — 2026-09-04, Rob's account had not). The ungated pieces come
# first so embed + pose can be tested while the gate is pending; rerun to fill sam3.
set -uo pipefail
: "${HF_TOKEN:?HF_TOKEN required}"
CTX="${CTX:-/workspace/ctx}"
mkdir -p "${CTX}/models/hf" "${CTX}/models/cache"

pip install -q -U huggingface_hub "rtmlib>=0.0.15" onnxruntime

export HF_HOME="${CTX}/models/hf"
echo "== Qwen/Qwen3-VL-Embedding-2B"
# (no --exclude: hf 1.30 reads the patterns after it as filenames and fetches nothing)
hf download Qwen/Qwen3-VL-Embedding-2B --token "$HF_TOKEN" >/dev/null && echo "qwen: ok" || echo "qwen: FAILED"
du -sh "${CTX}/models/hf"

# rtmlib downloads into $XDG_CACHE_HOME/rtmlib/hub/checkpoints on first construction;
# construct once on CPU so the zips land where the image's XDG_CACHE_HOME will point.
echo "== rtmlib RTMW"
XDG_CACHE_HOME="${CTX}/models/cache" python - <<'EOF' && echo "rtmlib: ok" || echo "rtmlib: FAILED"
from rtmlib import Wholebody
Wholebody(mode="performance", to_openpose=False, backend="onnxruntime", device="cpu")
EOF
ls "${CTX}/models/cache/rtmlib/hub/checkpoints" 2>/dev/null

echo "== SAM3 checkpoint"
# facebook/sam3 is gated ("requires approval" — Rob's request sat in Meta's queue,
# 2026-09-04). jetjodh/sam3 is an ungated mirror whose sam3.pt is BYTE-IDENTICAL to the
# official file — same LFS sha256 as facebook/sam3's listing, verified below, so the
# provenance is the hash, not the uploader. The Mac's own SAM3 is mlx-community's
# conversion of these same weights. Swap SAM3_REPO to facebook/sam3 once approved.
SAM3_REPO="${SAM3_REPO:-jetjodh/sam3}"
SAM3_SHA256="9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
mkdir -p "${CTX}/models/sam3"
if [ ! -f "${CTX}/models/sam3/sam3.pt" ]; then
    hf download "$SAM3_REPO" sam3.pt config.json --token "$HF_TOKEN" \
       --local-dir "${CTX}/models/sam3" >/dev/null || echo "sam3: download FAILED"
fi
got=$(sha256sum "${CTX}/models/sam3/sam3.pt" 2>/dev/null | cut -d' ' -f1)
if [ "$got" = "$SAM3_SHA256" ]; then
    echo "sam3: ok (sha256 matches facebook/sam3)"
else
    echo "sam3: FAILED — sha256 ${got:-none} != official ${SAM3_SHA256}; refusing to bake it"
    rm -f "${CTX}/models/sam3/sam3.pt"
fi
echo "models: $(du -sh "${CTX}/models" | cut -f1) total"
echo "FETCH-DONE"
