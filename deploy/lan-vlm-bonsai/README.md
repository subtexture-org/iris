# Bonsai caption node on a local GPU box

The same caption server as `deploy/salad-vlm-bonsai`, run natively on a Linux machine
with an NVIDIA card (sm86/sm89, such as an RTX 3090 or 4090) and no Docker.

## Files on the box (`~/bonsai`)

- `llama/`: the prebuilt Bonsai llama-server bundle
  (`bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-*.tar.gz` from
  `sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF`), checked against that repo's SHA256SUMS
- `models/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` and `models/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`
- `api-auth`: one line, `user:pass`, the same password as the Salad caption group; mode 600

## Start

    bash run.sh                 # llama-server on 127.0.0.1:8001, gate on <tailnet ip>:8000

`gate.py` stands in for the Salad node's nginx: `GET /healthz` open, `POST
/v1/chat/completions` behind the password, everything else 404. Logs go to
`~/bonsai/llama.log` and `~/bonsai/gate.log`.

Stop with `pkill -f "[g]ate.py --listen"; pkill -f "[b]onsai/llama/bin/llama-server"`.

## Iris

Add the node to the caption roster by address:

    vlm:
      static_nodes: {gpu-box: "http://<tailnet ip>:8000"}

Iris probes it and sends captions to it like a Salad node; the Salad healer never touches it.
