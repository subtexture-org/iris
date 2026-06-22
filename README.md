# OpenIris

**An opinionated, on-device, MLX-first perception service for Apple Silicon.**

The seeing eye as a standalone service. Drop an image (or text, or a motion prompt)
and get back generic, application-agnostic facts — a caption, an embedding, regions,
a skeleton, a pose. Every agent can *perceive* without running a full application;
the result is yours to file wherever you keep your memory.

Extracted from [CoPIA](https://github.com/shoresinger/copia)'s `Iris` (Day 66, 2026).
The "art director" half (turning perception into an application's domain objects)
stays in the consumer; OpenIris answers the generic question.

## The gazes

| Route | In | Out |
|---|---|---|
| `POST /see` | image | `{caption, <model>Caption, sceneObjects?}` |
| `POST /embed` | image \| text | `{vector:[…2048], dim}` |
| `POST /segment` | image + prompts | `{regions:[{prompt,score,bbox,polygon,…}]}` |
| `POST /move` | text + frames | `{npz, frames_dir, n_frames, seconds}` |
| `POST /see_pose` | image | `{skeleton_png_b64, keypoints?}` |
| `POST /generate_text` | prompt | `{text}` |
| `GET  /health` | — | `{ok, config_source, models}` |

Image routes accept EITHER a multipart `image` upload OR a server-readable
`image_path` form field.

## Models (mlx-first, on-device)

- **see / caption** — Qwen3-VL-8B-Instruct (mlx-vlm)
- **embed** — Qwen3-VL-Embedding-2B (mlx-embeddings, 2048-d, image↔text shared space)
- **segment** — SAM3 (mlx) — lazy; install `sam3` + `opencv-python` in the deploy env
- **move** — HY-Motion-1.0-Lite — runs in its OWN torch venv, driven by subprocess
- **generate_text** — Qwen3-8B (mlx-lm)

## Run

```bash
uv sync
uv run openiris            # serves on http://127.0.0.1:1215  (IRIS: i1 r2 i1 s5)
# or
uv run uvicorn openiris.server:app --port 1215
```

## Config

OpenIris reads its OWN config (never another app's). Lookup order:
`$OPENIRIS_CONFIG` → `./openiris.yml` → `~/.config/openiris/openiris.yml` →
the packaged `openiris.default.yml`. See that file for the shape.

## Why

Perception is 1:many — every agent should be able to drop a screenshot into its own
memory. A generative-design *application* is 1:1. You can't serve the first with
copies of the second. OpenIris is the perception substrate; the application is the
consumer. (See `docs/2026_06_17_OPENIRIS_AND_THE_THREE_ONTOLOGY_STACK.md` in CoPIA.)
