# POST /percept/video-embed — one vector per video, from the 8B embedder

Embeds a whole video clip with Qwen3-VL-Embedding-8B on an 8B embedder node, in the
same space as `/percept/embed-8b`.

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
 "input_tokens": 1640, "truncated": false, "elapsed_seconds": 1.9,
 "model": "Qwen/Qwen3-VL-Embedding-8B", "precision": "int8-bnb-cuda", "provider": "gpu-box"}
```

| status | meaning | caller should |
|---|---|---|
| 200 | a real vector | store it |
| 422 | not a video ffmpeg can decode, or a still image | stop asking; images go to `/percept/embed-8b` |
| 500 | the model failed on a readable video | ask again later |
| 503 | no 8B embedder node is up, or percept is disabled (`reason: backend_down`) | ask again later |

**Videos only.** Images and text go to `/percept/embed-8b`. There is no fallback to
another model: any other vector would land in the wrong index.

## Same index as 8B images and text

The node uses the same model, instruction ("Represent the user's input."), last-token
pooling and unit length as its `/embed`, so a video vector can be compared directly
with 8B image and text vectors and belongs in the same index. A clip made from one
still picture scores about 0.91 cosine against that picture's image vector; an
unrelated clip scores about 0.10.

## How it looks at a video

Qwen3-VL-Embedding's own video defaults (QwenLM/Qwen3-VL-Embedding,
`src/models/qwen3_vl_embedding.py`):

- 1 frame per second, at most 64 frames, spread evenly over longer clips;
- about 7.9 megapixels across all frames together, so a longer clip gets more,
  smaller frames;
- each frame carries its time in the prompt (`<3.5 seconds>`), as the model was trained.

Phone clips stored sideways with a rotation tag are read upright (ffmpeg decodes them).

## Where it runs

| piece | where |
|---|---|
| route | `POST /percept/video-embed` on Iris, port 7406, relayed verbatim to an 8B node |
| node | `POST /embed-video` on the percept app (`deploy/salad-percept/app.py`) loaded as an 8B embedder: a Salad `embed8b-…` node, or a fixed node named `embed8b-…` in `percept.static_nodes` (see `deploy/lan-gpu-box`) |
| frames | ffmpeg / ffprobe on the node |

`iris/video_embed.py` is the older 2B server for the Mac; the route no longer uses it.
