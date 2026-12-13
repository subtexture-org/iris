# Colab clip node

Runs ComfyUI with LTX-2.5 on a Google Colab GPU and joins it to your tailnet as a clip
server. Arke finds it by its tailnet hostname (it starts with `ltx-`) and sends clips to
it like any other clip server. No change to Arke's config is needed if your `gen.kinds.ltx`
block already has a `tailscale: {hostname_prefix: "ltx-", port: 8000}` server.

## What you need

- The `colab` CLI, signed in (`colab --auth=adc usage` prints your balance).
- A Hugging Face token for an account that accepted the LTX-2.5 licence, in a file.
- A tailnet auth key that may apply `tag:ltx`, in a file.
- Arke running, and something that reports queued clips (the supervisor reads
  `GET $HORAE/horae/health`, field `clips.queued`).

## Files

| File | Runs on | Does |
|---|---|---|
| `supervise.sh` | your machine | Waits for queued clips, asks Colab for a card, starts the node, stops it after `IDLE_MIN` idle minutes, repeats |
| `make_cell.py` | your machine | Builds the one kernel cell that carries the three files below and the two secrets to the VM |
| `setup.sh` | the VM | Installs ComfyUI, downloads the models, joins the tailnet, starts ComfyUI on port 8000 |
| `fetch_models.py` | the VM | Downloads model files from Hugging Face in parallel ranges |
| `delete_file.py` | the VM | Adds `POST /delete_file` to ComfyUI so callers can remove an upload or a finished clip |

## Run it

```bash
HF_TOKEN_FILE=~/path/to/hf-token TS_AUTHKEY_FILE=~/path/to/ts-authkey \
  nohup bash deploy/colab-comfy-ltx/supervise.sh >> ~/.local/state/iris/colab/supervise.log 2>&1 &
```

Settings (environment variables, all optional):

| Variable | Default | Meaning |
|---|---|---|
| `CARDS` | `G4;A100 --high-mem;A100;H100` | Cards to ask for, in order, separated by `;` |
| `IDLE_MIN` | `20` | Minutes with no clips before the card is stopped |
| `MAX_FAILS` | `3` | Setups in a row that never come up before the watcher gives up. If the kernel connection drops, setup runs again on the same card (twice at most); a setup that still fails is stopped and a new card is tried after a minute |
| `ADOPT` | empty | Name of a session that is already up as a clip server: the watcher takes it over instead of stopping it. Use after restarting the watcher. `ADOPT_LOG` is that session's cell log, if you have it |
| `HORAE` | `http://127.0.0.1:1220` | Where to read the count of queued clips |
| `ARKE` | `http://127.0.0.1:1216` | Where to read the clip servers |
| `STATE` | `~/.local/state/iris/colab` | Logs of each session's setup cell |
| `WEIGHTS` (in `setup.sh`) | by card | `bf16` on a card with 75 GB of VRAM or more, otherwise `int8` |

Stop everything: kill `supervise.sh` first, then `colab stop -s <session>` for each line of
`colab --auth=adc ls`. A card costs compute units for as long as its session exists.

## Which weights a card gets

| Card | VRAM | Weights | Measured render time, 12 s clip |
|---|---|---|---|
| A100 (plain) | 40 GB | int8 quantized | about 215 s |
| A100 `--high-mem` | 80 GB | bf16 full precision | about 225 s |
| G4 (RTX PRO 6000) | 96 GB | bf16 full precision | not measured |

The caller's workflow names the int8 files. In bf16 mode each int8 filename is a symlink to
its bf16 file, so the workflow is unchanged.

## Things Colab does that you have to work around

- `colab ssh` is refused (HTTP 403) on GPU runtimes. Everything runs through `colab exec`
  as a kernel cell.
- Colab ends a session whose kernel is idle, even while a background process is using the
  GPU. The cell built by `make_cell.py` stays running for as long as ComfyUI does.
- The kernel environment sets `UV_SYSTEM_PYTHON` and `PYTHONPATH`. `setup.sh` unsets both
  so the node's venv is its own.
- Colab does not allow a kernel network device, so the tailnet runs in userspace mode.
  Transfers between your machine and the VM can be slow. Give Arke room with
  `gen.forward_timeout_s: 900`.
- A request for a card that is not free fails at once; the supervisor keeps asking.
