# Iris

Iris is an HTTP service that looks at images for you. It captions them, turns them
into embedding vectors, finds and outlines objects, reads whole-body pose, scores
aesthetics, reads text, and writes image prompts. Most of it runs on your Mac through
MLX (Apple's machine-learning framework for Apple Silicon). Anything you would rather
not run locally can be sent to your own GPU machines or to a hosted API.

It is one part of the open-source Subtexture stack and has no application logic of its
own: every route takes bytes or text and returns plain JSON. What you do with the
result is up to the caller.

## Where it sits

```
callers ──> iris door :7406 ──> irisd :7500      MLX models, on this Mac
                           ├──> arke  :7407      render and video servers (separate project)
                           └──> sidecars/nodes   caption servers, Apple Vision, GLiNER,
                                                 face, DINO, video embed, remote percept nodes
```

- The **door** (`iris`, port 7406) is the one address callers use. It authenticates,
  routes and relays. It loads no model, so it never blocks.
- **irisd** (port 7500) holds the MLX models. It listens on loopback only and is
  reached through the door.
- **Arke** (port 7407) is a sibling service that fronts image and video render
  servers. Iris forwards `/render`, `/upscale` and `/gen` to it. Arke is installed
  separately, and Iris works without it if you do not render.

## Requirements

- For on-device models: a Mac with Apple Silicon and enough
  unified memory for the model tier you pick (about 18 GB resident at `tier: medium`,
  about 24 GB at `tier: max`).
- Python 3.13 or later, and [uv](https://docs.astral.sh/uv/).
- Apple Vision routes (`/percept/aesthetics`, `ocr`, `labels`, `featureprint`) need
  macOS 15 or later and the Xcode command line tools (`swiftc`).
- Without Apple Silicon, or with `local_models_load_at_boot: false`, the door still runs
  and relays to remote backends. See
  [Configuration](docs/configuration.md) for a remote-only setup. It is not
  tested off macOS.

## Install and start

Read this before the first start. The defaults load models at boot at `tier: max`,
about 24 GB resident plus the downloads. On a 16 to 24 GB Mac set `tier = "medium"` in
`~/.config/subtexture/iris/config.toml` first, or start from `config.example.toml`,
which loads no model (`local_models_load_at_boot = false`).
To keep only some models out of memory, list them in `local_models_skip`
(any of `vl`, `embed`, `sam3`, `text`); a skipped model loads on its first call.

```bash
git clone https://github.com/repolex-ai/iris.git
cd iris
uv sync                    # core install; add --extra pose, --extra aes, --extra gliner as needed
uv run iris daemon start   # detached; returns once the door answers
curl http://127.0.0.1:7406/iris/health
```

The first start downloads the model weights from Hugging Face, which can take several
minutes. `ready` in the health body turns all-true when the models are loaded.

On a plain `uv sync` install, without the `segment` extra, SAM3 cannot load. Boot logs
the failure and keeps going, but `ready.sam3` stays false, so `/iris/health` reports
`ok: false` with `down: ["models"]` while captions and embeddings work. Install with
`--extra segment`, or set `local_models_load_at_boot = false`, to get a green health body.

Then try an embedding. `/percept/*` is the backend-agnostic contract the rest of the stack
calls; it behaves the same with local models, remote nodes or a hosted API. The bare
routes (`/see`, `/vl`, `/embed`) reach the local model process directly.

```bash
curl -F image=@photo.jpg http://127.0.0.1:7406/percept/embed
```

Stop everything with `uv run iris daemon stop`.

## Documentation

- [Install and run](docs/install-and-run.md): requirements, extras, the
  `iris` and `irisd` commands, logs and pid files, health.
- [Configuration](docs/configuration.md): where config is read from, every
  key and its default, tiers, secrets, auth mode, and a remote-only setup.
- [HTTP API](docs/http-api.md): every route with its request, response and
  error shapes.
- [Video embeddings](docs/video-embed.md)
- [Apple Vision percepts](docs/apple-vision-percepts.md)
- [Generation routes (`/gen`)](docs/gen-routes.md)

`config.example.toml` at the repository root is a minimal configuration that loads no
local model. The packaged defaults, with a comment on every key, are in
`src/iris/iris.default.yml`.

## License

Apache-2.0. See `LICENSE`.
