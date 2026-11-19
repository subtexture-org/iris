# POST /percept/video-embed — one vector per video, on the Mac

*2026-11-13. Decided by goodlux: only videos need it, a 200 MB clip should not cross the
internet to be embedded, and the Salad perception image stays as it is.*

## Calling it

```bash
curl -F video=@clip.mp4 http://127.0.0.1:1215/percept/video-embed
```

| field | required | meaning |
|---|---|---|
| `video` | yes | the clip, as an upload; anything ffmpeg reads (mp4, mov, webm …) |
| `text` | no | text embedded jointly with the video, in the same single vector |
| `fps` | no | frames per second of video to look at (default 1) |
| `max_frames` | no | most frames, spread evenly over the clip (default 64) |

Answer:

```json
{"vector": [... 2048 floats, unit length ...], "dim": 2048, "frames": 12,
 "frame_times": [0.0, 1.0, ...], "duration_seconds": 12.042,
 "input_tokens": 3725, "truncated": false, "elapsed_seconds": 6.3,
 "model": "mlx-community/Qwen3-VL-Embedding-2B-8bit", "precision": "8bit-mlx", "provider": "mac"}
```

| status | meaning | caller should |
|---|---|---|
| 200 | a real vector | store it |
| 422 | not a video ffmpeg can decode, or a still image | stop asking; images go to `/percept/embed` |
| 500 | the model failed on a readable video | ask again later |
| 503 | disabled in iris.yml, still loading, or the server is down (`reason: backend_down`) | ask again later |

**Videos only.** Images and text keep going to `/percept/embed`.

## Same index as images and text

The model is Qwen3-VL-Embedding-2B, the same one behind `/embed` (Mac, 8-bit MLX) and
`/percept/embed` (Salad, bf16), with the same instruction ("Represent the user's
input."), last-token pooling and unit length. A video vector can be compared directly
with image and text vectors, so they all belong in the one `qwen3-vl-embedding-2b`
index.

Checked on 2026-11-13: the same frames through this server and through the bf16
PyTorch model (the Salad code path) agree at cosine **0.9989, 0.9987 and 0.9986** on
three clips. That matches the 0.998 measured for images between the Mac and Salad
on 2026-09-05.

Sanity check on three clips (text-to-video cosine):

| text | kitchen clip (4016) | honeycomb sphere clip (4021) | kitchen film, 193 s |
|---|---|---|---|
| "a woman in a rustic kitchen" | **0.640** | 0.263 | **0.635** |
| "a figure floating inside a glowing honeycomb sphere" | 0.189 | **0.503** | 0.246 |
| "a city street at night with cars" | 0.122 | 0.108 | 0.194 |

## How it looks at a video

Qwen3-VL-Embedding's own video defaults (QwenLM/Qwen3-VL-Embedding,
`src/models/qwen3_vl_embedding.py`):

- 1 frame per second, at most 64 frames, spread evenly over longer clips;
- about 7.9 megapixels across all frames together, so a longer clip gets more,
  smaller frames;
- each frame carries its time in the prompt (`<3.5 seconds>`), as the model was trained.

| clip | frames | frame size | tokens | time |
|---|---|---|---|---|
| 12 s, 1280×1728 | 12 | about 928×672 | 3,725 | 4–8 s |
| 193 s, 1280×1728, 100 MB | 64 | about 384×288 | 3,779 | 10.6 s |

Phone clips stored sideways with a rotation tag are read upright.

## Where it runs

| piece | where |
|---|---|
| route | `POST /percept/video-embed` on Iris, port 1215, relayed verbatim (600 s timeout) |
| server | `iris/video_embed.py`, `POST /embed` and `GET /health` on 127.0.0.1:1223 |
| config | `video_embed` in iris.yml (`enabled`, `url`, `model`, `fps`, `max_frames`, `total_pixels`, `cache_limit_gb`) |
| lifecycle | `iris start` raises it, `iris stop` stops it; log `~/.local/state/iris/video_embed.log` |
| memory | 5.6 GB footprint after a few clips (2.5 GB of weights) |
| frames | ffmpeg / ffprobe from Homebrew |

## Why it needed its own code

`mlx_embeddings` 0.1.0 refuses video ("not supported by the custom MLX processor"). And
`mlx_vlm`'s position code treats a whole video as one block of tokens, while Qwen3-VL's
own code splits it per frame pair, because the timestamps sit between frames. Without
that split the model fails outright (`Cannot max reduce zero size array`). The server
brings in the transformers video processor and passes the frame grid one row per
frame pair. The cosine check above is what shows the split is right.
