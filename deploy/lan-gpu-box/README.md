# Caption and 8B embed nodes on a local GPU box

The Salad Bonsai caption server (`deploy/salad-vlm-bonsai`) and the Salad 8B embedder
(`deploy/salad-percept`, 8B only), run natively on a Linux machine with an NVIDIA card
(sm86/sm89, such as an RTX 3090 or 4090) and no Docker. On a 24 GB card both fit together:
Bonsai with 2 slots holds about 10 GB, the 8-bit 8B about 10 to 11 GB. With one Bonsai slot
(`PARALLEL=1 bash run.sh`) there is more room.

## Files on the box (`~/bonsai`)

- `llama/`: the prebuilt Bonsai llama-server bundle
  (`bonsai2-small-gpu-linux-x64-cuda12.4-sm86-sm89-*.tar.gz` from
  `sudoingx/Ternary-Bonsai-2-27B-PTQ1_0-MTP-GGUF`), checked against that repo's SHA256SUMS
- `models/Ternary-Bonsai-2-27B-PTQ1_0-mtp.gguf` and `models/Ternary-Bonsai-2-27B-mmproj-Q8_0.gguf`
- `api-auth`: one line, `user:pass`, the same password as the Salad caption group; mode 600

## Start

    bash run.sh                 # llama-server on 127.0.0.1:8001, gate on <tailnet ip>:8000

`gate.py` stands in for the Salad node's nginx: it serves only the paths it is given,
an open health check and password-protected POSTs, and answers 404 to everything else. Logs go to
`~/bonsai/llama.log` and `~/bonsai/gate.log`.

Stop with `pkill -f "[g]ate.py --listen .*:8000"; pkill -f "[b]onsai/llama/bin/llama-server"`.

## Iris

Add the node to the caption roster by address:

    vlm:
      static_nodes: {gpu-box: "http://<tailnet ip>:8000"}

Iris probes it and sends captions to it like a Salad node; the Salad healer never touches it.

## The 8B embedder (`~/embed8b`)

- `venv/`: Python 3.12 with torch 2.8 and torchvision 0.23 (both cu128; transformers needs
  torchvision for the video processor even for pictures), `transformers>=4.57,<5`, `qwen-vl-utils`,
  `accelerate`, `bitsandbytes 0.51.0`, `fastapi`, `uvicorn`, `python-multipart`
- `app.py`: a copy of `deploy/salad-percept/app.py`
- `api-auth`: one line, `user:pass`, the same password as the Salad percept group; mode 600

    bash run-embed8b.sh        # app on 127.0.0.1:7870, gate on <tailnet ip>:8010

The weights (about 17 GB) download into `~/embed8b/hf` on the first start. Add it to Iris
under `percept`; a name starting `embed8b-` makes it an 8B node:

    percept:
      static_nodes: {embed8b-gpu-box: "http://<tailnet ip>:8010"}

## Import mode: both on one box, switched by Arke

`import-mode.sh` runs the two together, Bonsai with one slot:

    bash import-mode.sh start    # starts whichever of the four processes is not listening
    bash import-mode.sh stop     # stops them by the ports they hold (8001 8000 7870 8010)
    bash import-mode.sh status

Both start scripts leave a process alone when its port is already listening, so `start`
is safe to run twice. To let Arke switch the box between this and its other work, add a
use with a probe on each gate:

    [machines.gpu-box.uses.import]
    label = "Import: captions and 8B embeddings"
    start = "bash ~/lan-gpu-box/import-mode.sh start"
    stop = "bash ~/lan-gpu-box/import-mode.sh stop"
    probe = ["http://<tailnet ip>:8000/healthz", "http://<tailnet ip>:8010/healthz"]

The gates answer `/healthz` without the password, so Arke can probe them.
