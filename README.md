# Iris

**An opinionated, on-device, MLX-first perception service for Apple Silicon.**

The seeing eye as a standalone service. Drop an image (or text, or a motion prompt)
and get back generic, application-agnostic facts — a caption, an embedding, regions,
a skeleton, a pose. Every agent can *perceive* without running a full application;
the result is yours to file wherever you keep your memory.

Extracted from [CoPIA](https://github.com/shoresinger/copia)'s `Iris` (Day 66, 2026).
The "art director" half (turning perception into an application's domain objects)
stays in the consumer; Iris answers the generic question.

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
| `POST /percept/{segment,embed,pose,depth}` | as the local route | the Salad perception node's answer, unchanged |
| `POST /percept/vlm` | an OpenAI-style chat-completions body | the backend's answer, unchanged (Salad `tag:vlm` node or Phala) |
| `POST /percept/bonsai` | an OpenAI-style chat-completions body | a Bonsai 2 27B node's answer, unchanged (Salad `salad-bonsai-*` nodes only) |
| `GET  /percept/health` | — | the perception node roster and queues, the vlm backends |

Image routes accept EITHER a multipart `image` upload OR a server-readable
`image_path` form field.

## Models (mlx-first, on-device)

- **see / caption** and **generate_text / compose** — Qwen3.5-9B-MLX-8bit on `tier: max`,
  Qwen3.5-4B-MLX-8bit on `tier: medium` (one model for both; mlx-vlm / mlx-lm)
- **embed** — Qwen3-VL-Embedding-2B-8bit (mlx-embeddings, 2048-d, image↔text shared space)
- **segment** — SAM3 (mlx) — lazy; install `sam3` + `opencv-python` in the deploy env
- **see_pose** — RTMW whole-body via rtmlib + onnxruntime, on-device, no forge
- **move** — HY-Motion-1.0-Lite — runs in its OWN torch venv, driven by subprocess
- The `/percept/*` routes run on Salad CUDA nodes instead (`deploy/salad-percept`,
  `deploy/salad-vlm`); the local routes never use them and they never use the Mac.

## Run

Two processes since 2026-09-01 — the models are bound to one main thread, so they
live in their own process and can no longer block a render (see `src/iris/door.py`
for the measurement that forced this).

```bash
uv sync
uv run iris start      # the DOOR on http://127.0.0.1:1215 (IRIS: i1 r2 i1 s5) —
                       # raises Arke (:1216) and irisd (:1218), serves renders itself,
                       # forwards every gaze to irisd. `iris stop|restart|status` = the whole rig.
uv run irisd start     # the MODEL process alone (:1218) — cycle this for a tier change
                       # without costing a second of render time. Reached only via the door.
```

## Config

Iris reads its OWN config (never another app's). Lookup order:
`$IRIS_CONFIG` → `./iris.yml` → `~/.config/iris/iris.yml` →
the packaged `iris.default.yml`. See that file for the shape.

## Why

Perception is 1:many — every agent should be able to drop a screenshot into its own
memory. A generative-design *application* is 1:1. You can't serve the first with
copies of the second. Iris is the perception substrate; the application is the
consumer. (See `docs/2026_06_17_IRIS_AND_THE_THREE_ONTOLOGY_STACK.md` in CoPIA.)
