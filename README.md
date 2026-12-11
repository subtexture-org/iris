# Iris

**An opinionated, on-device, MLX-first perception service for Apple Silicon.**

The seeing eye as a standalone service. Drop an image (or text, or a motion prompt)
and get back generic, application-agnostic facts — a caption, an embedding, regions,
a skeleton, a pose. Every agent can *perceive* without running a full application;
the result is yours to file wherever you keep your memory.

## Routes

| Route | In | Out |
|---|---|---|
| `GET  /iris/health`, `/health` | — | `{ok, configuredCapabilities, ready, sidecars, last2h, …}` |
| `GET  /iris/whoami` | — | `{identity, caller, actor, service, authMode}` |
| `POST /see` | image | `{caption, <model>Caption, sceneObjects?}` |
| `POST /see_embed` | image | `{<see fields>, vector:[…2048], dim}` |
| `POST /vl` | image + prompt | `{text, model}` |
| `POST /embed` | image \| text | `{vector:[…2048], dim}` |
| `POST /segment` | image + prompts | `{regions:[{prompt,score,bbox,polygon,…}]}` |
| `POST /see_pose` | image | `{skeleton_png_b64, keypoints?}` |
| `POST /aes` | image | `{score, scale, model}` |
| `POST /move` | text + frames | `{npz, frames_dir, n_frames, seconds}` |
| `POST /generate_text` | prompt | `{text}` |
| `POST /compose`, `/compose2` | brief JSON | `{prompt, loras, dims, compose_model}` |
| `POST /percept/{segment,embed,pose,depth}` | multipart image (+options) | backend answer unchanged (`percept.mode`: `local` or remote `nodes`) |
| `POST /percept/vlm` | OpenAI chat-completions JSON | caption backend answer unchanged (`vlm.local`, `tag:vlm` nodes, or `phala`) |
| `POST /percept/vlm-jev` | `{kind,state,question,options?}` | calibrated option probabilities from Bonsai-JEV |
| `POST /percept/video-embed` | multipart video (+text?) | `{vector:[…2048], dim, frames, …}` |
| `POST /percept/{aesthetics,ocr,labels,featureprint}` | multipart image (+options) | Apple Vision percepts on macOS 15+ |
| `POST /percept/{face,dino}` | multipart image | face / DINOv3 server answer unchanged |
| `GET  /percept/health` | — | perception roster, queues, and VLM backend status |
| `POST /gliner2-decide`, `/gliner2-extract` | JSON `{texts, tasks\|schemas, …}` | GLiNER2.5 classification / span & relation extraction |
| `POST /render`, `/upscale` | sdapi JSON | render bundle / upscaled PNG via the render server |
| `GET\|POST\|PUT\|DELETE /gen`, `/gen/{path}` | upstream body | queued generation relay (video clips) through Arke |

Image routes accept a multipart `image` upload (and in permissive auth mode, a
server-readable `image_path` form field).

## Models (MLX-first, on-device)

- **see / caption** and **generate_text / compose** — Qwen3.5-9B-MLX-8bit on `tier: max`,
  Qwen3.5-4B-MLX-8bit on `tier: medium` (mlx-vlm / mlx-lm; loaded at boot unless `models.load_at_boot: false`)
- **embed** — Qwen3-VL-Embedding-2B-8bit (mlx-embeddings, 2048-d, shared image/text/video space)
- **segment** — SAM3 (mlx; install `--extra segment`)
- **see_pose** — RTMW whole-body via rtmlib + onnxruntime (`--extra pose`), on-device CPU by default
- **aes** — ERNIE-Image-Aes via torch/MPS (`--extra aes`), loaded on demand
- **move** — HY-Motion-1.0-Lite in its own torch venv (`paths.hy_motion_spike`), driven by subprocess
- **`/percept/{segment,embed,pose,depth}`** — routed by `percept.mode`: `local` (default; uses `irisd` for segment, embed, pose) or `nodes` (remote CUDA nodes from `deploy/salad-percept`). The two modes never fall back to one another.

## Run

Iris runs as two processes so MLX model work (bound to one main thread in `irisd`)
never blocks HTTP relays or renders in the door (`iris`):

```bash
uv sync
uv run iris daemon start   # detached door on http://127.0.0.1:1215 — starts irisd (:1218),
                           # enabled sidecars and a managed Arke (:1216); `iris daemon run` stays in foreground.
                           # `iris daemon stop|restart|status [--json]` (or `iris start|stop|restart|status`).
uv run irisd start         # the model process alone (:1218) — cycle for a tier change
                           # without interrupting renders. Reached through the door.
```

## Config and state

The packaged `src/iris/iris.default.yml` is always the base layer. The **first**
override file found in this order is deep-merged onto it:

1. `$IRIS_CONFIG` (`.toml` or `.yml`)
2. `./iris.yml` in the working directory
3. `$SUBTEXTURE_CONFIG_DIR/iris/config.toml`
4. `~/.config/subtexture/iris/config.toml`
5. `~/.config/iris/config.toml`
6. `~/.config/iris/iris.yml`

For a minimal remote-only setup that loads no local weights, copy `config.example.toml`
to `~/.config/subtexture/iris/config.toml` and place API credentials under
`~/.config/subtexture/secrets/` (mode `0600`).

Logs and pid files live under `<state>/logs/` (`iris.log`, `irisd.log`,
`iris-<sidecar>.log`) and `<state>/run/`, where `<state>` is `$SUBTEXTURE_STATE_DIR`,
else `$XDG_STATE_HOME/subtexture`, else `~/.local/state/subtexture`. Memory samples
live at `<state>/iris/memlog.csv`.
