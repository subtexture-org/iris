# POST /percept/video-embed — one vector per video, on the Mac

Embeds a video clip on this machine, so large video files never cross the network.
Videos have their own route and their own index; picture vectors come from
`/percept/embed-8b`, which may run on a remote node.

## Calling it

```bash
curl -F video=@clip.mp4 http://127.0.0.1:7406/percept/video-embed
```

| field | required | meaning |
|---|---|---|
| `video` | yes | the clip, as an upload; anything ffmpeg reads (mp4, mov, webm …) |
| `text` | no | text embedded jointly with the video, in the same single vector |
| `fps` | no | frames per second of video to look at (default 1) |
| `max_frames` | no | most frames, spread evenly over the clip (default 64) |

Answer:

```json
{"vector": [... 4096 floats, unit length ...], "dim": 4096, "frames": 6,
 "frame_times": [0.0, 1.208, ...], "duration_seconds": 6.0,
 "input_tokens": 1642, "truncated": false, "elapsed_seconds": 9.4,
 "model": "Qwen/Qwen3-VL-Embedding-8B", "precision": "8bit-mlx", "provider": "mac"}
```

| status | meaning | caller should |
|---|---|---|
| 200 | a real vector | store it |
| 422 | not a video ffmpeg can decode, or a still image | stop asking; images go to `/percept/embed-8b` |
| 500 | the model failed on a readable video | ask again later |
| 503 | disabled in iris.yml, still loading, or the server is down (`reason: backend_down`) | ask again later |

**Videos only.** Images and text go to `/percept/embed-8b`.

## The model

Qwen3-VL-Embedding-8B, as an 8-bit MLX copy on this machine (there is no published
one; `python -m iris.embed8b --make-weights <folder>` makes it), with the model's own
instruction ("Represent the user's input."), last-token pooling and unit length. A
text vector from the same model can search the video index.

The same clips through this server and through the 8B on a CUDA node (8-bit
bitsandbytes language model, bf16 vision tower, a different transformers release)
agree at cosine 0.94–0.99, so keep every video vector from one server: this one.

One copy of the weights serves this route and the picture-and-text route
(`/percept/embed-8b`, which tries an 8B node first and this machine when none can).

## How it looks at a video

Qwen3-VL-Embedding's own video defaults (QwenLM/Qwen3-VL-Embedding,
`src/models/qwen3_vl_embedding.py`):

- 1 frame per second, at most 64 frames, spread evenly over longer clips;
- about 7.9 megapixels across all frames together, so a longer clip gets more,
  smaller frames;
- each frame carries its time in the prompt (`<3.5 seconds>`), as the model was trained.

A 6–8 s clip takes 7–10 s with the 8B.

Phone clips stored sideways with a rotation tag are read upright.

## Where it runs

| piece | where |
|---|---|
| route | `POST /percept/video-embed` on Iris, port 7406, relayed verbatim (600 s timeout) |
| server | `iris/embed8b.py`, `POST /embed-video` (and `POST /embed` for pictures and text) on 127.0.0.1:7509; the video half is `iris/video_embed.py` |
| config | `embed8b` in iris.yml (`enabled`, `url`, `weights`, `model`, `precision`, `fps`, `max_frames`, `total_pixels`, `cache_limit_gb`) |
| lifecycle | `iris start` raises it, `iris stop` stops it; log `<state>/logs/iris-embed8b.log` |
| memory | about 9 GB of weights for the 8B |
| frames | ffmpeg / ffprobe from Homebrew |

## Why it needed its own code

`mlx_embeddings` 0.1.0 refuses video ("not supported by the custom MLX processor"). And
`mlx_vlm`'s position code treats a whole video as one block of tokens, while Qwen3-VL's
own code splits it per frame pair, because the timestamps sit between frames. Without
that split the model fails outright (`Cannot max reduce zero size array`). The code
brings in the transformers video processor and passes the frame grid one row per
frame pair. Matching the CUDA node's vectors on the same clips is what shows the split is right.
