# Four percepts from Apple's on-device Vision, on the Mac

*2026-11-17. Decided by goodlux: Pan should get these from Iris, with no second install.
Findings and test images from w4r3z-pan.*

All four take one image as a multipart upload named `image`, on Iris, port 1215. Nothing
leaves the Mac, and there are no model files: the models ship with macOS.

```bash
curl -F image=@picture.png http://127.0.0.1:1215/percept/aesthetics
curl -F image=@picture.png http://127.0.0.1:1215/percept/ocr
curl -F image=@picture.png -F confidence=0.3 http://127.0.0.1:1215/percept/labels
curl -F image=@picture.png http://127.0.0.1:1215/percept/featureprint
```

| route | Apple request | what comes back | time, warm |
|---|---|---|---|
| `POST /percept/aesthetics` | `CalculateImageAestheticsScoresRequest` | `overall_score` (-1 to 1), `is_utility` | 0.03–0.09 s |
| `POST /percept/ocr` | `RecognizeTextRequest` | `lines`: `text`, `confidence`, `box` | 0.3 s |
| `POST /percept/labels` | `ClassifyImageRequest` | `labels`: `label`, `confidence` | 0.05 s |
| `POST /percept/featureprint` | `GenerateImageFeaturePrintRequest` | `vector` (768 floats), `dim` | 0.05 s |

## In every answer

| field | meaning |
|---|---|
| `model` | one fixed name per percept: `apple-vision-aesthetics`, `apple-vision-text`, `apple-vision-labels`, `apple-vision-featureprint` |
| `revision` | Apple's revision of the request (today 1, 3, 2 and 2 in that order) |
| `os_version` | the macOS that ran it, e.g. `Version 27.0.1 (Build 26A434)` |
| `provider` | `mac` |
| `image_width`, `image_height` | the image's size in pixels |
| `elapsed_seconds` | time on the Vision server |

Apple changes these models with macOS, so the same `revision` on two macOS versions is
not promised to be the same model. Anything stored should keep `model`, `revision` and
`os_version` together.

## Aesthetics

```json
{"overall_score": 0.31494140625, "is_utility": true, "revision": 1, "...": "..."}
```

`is_utility` is true for screenshots, documents, receipts and diagrams. On many of
those the score is exactly 0. That 0 is not a judgement, so read the flag as its own
fact and do not fold it into the score.

## Text (OCR)

```json
{"lines": [{"text": "Sels", "confidence": 1,
            "box": {"x": 0.1187, "y": 0.1, "width": 0.0208, "height": 0.0104}}],
 "line_count": 47, "box_origin": "top-left",
 "box_units": "fraction of image width and height", "revision": 3, "...": "..."}
```

Keep `confidence`. A render that only imitates writing comes back as nonsense lines,
and confidence is the only filter: on one test image 36 of 47 lines were at 0.5 or above.

`box` is measured from the image's top-left corner, as fractions of its width and
height. (Apple measures from the bottom-left; the server turns it over.)

| optional field | effect | when absent |
|---|---|---|
| `level` | `accurate` or `fast` | `accurate` |
| `languages` | comma-separated, e.g. `en-US,zh-Hans` | Apple's default |
| `detect_language` | `true` / `false` | Apple's default |
| `language_correction` | `true` / `false` | Apple's default |

Only `level: accurate` with everything else absent has been tested.

## Labels

```json
{"labels": [{"label": "consumer_electronics", "confidence": 0.7463},
            {"label": "machine", "confidence": 0.7463}],
 "confidence": 0.3, "labels_possible": 1303, "revision": 2, "...": "..."}
```

Apple scores a fixed list of 1,303 labels. The answer holds those at or above the
`confidence` field (server default 0.3), highest first, and echoes the threshold it
used. `confidence=0` returns all 1,303. The labels are hit and miss; treat them as hints.

## Feature print

```json
{"vector": [0.0234, 0.0182, "... 768 numbers"], "dim": 768, "revision": 2, "...": "..."}
```

The floats are exactly as Apple returns them (in practice within 0.001 of unit length,
which Apple does not promise). It compares images with images only. It is **not** in
`/percept/embed`'s space, so it needs an index of its own.

## Status codes

| status | meaning | caller should |
|---|---|---|
| 200 | a real answer | store it |
| 422 | not an image Vision can open, or a bad field | stop asking |
| 500 | Vision failed on a readable image | ask again later |
| 503 | disabled in iris.yml, still loading, or the server is down (`reason: backend_down`) | ask again later |

## Where it runs

| piece | where |
|---|---|
| routes | the four above on Iris, port 1215, relayed verbatim (120 s timeout) |
| server | `iris/apple_vision.py`, `POST /aesthetics`, `/ocr`, `/labels`, `/featureprint` and `GET /health` on 127.0.0.1:1224 |
| Swift program | `iris/apple_vision.swift`, compiled by the server with `swiftc -O` into `~/.iris/bin/apple_vision` when the source is newer than the binary |
| config | `apple_vision` in iris.yml (`enabled`, `url`) |
| lifecycle | `iris start` raises it, `iris stop` stops it; log `~/.local/state/iris/apple_vision.log` |
| needs | macOS 15 or later, and `swiftc` (Xcode or the command line tools) |

The server keeps one copy of the Swift program running and gives it one image at a
time. It reads a small card of text through all four requests at start, because the
text model can take about 46 s to load the first time; the routes answer 503 until that
is done.

If the Swift program dies, `/health` on port 1224 turns `ok: false` and the four routes
answer 503 until someone runs `iris stop` and `iris start`. Nothing restarts it.

## Why Swift

These four are the Swift-only Vision requests of macOS 15. The reference was
[repolex-ai/vision-api](https://github.com/repolex-ai/vision-api) (Swift + Vapor, MIT),
which serves aesthetics, labels and text over HTTP but has no per-line confidence, no
boxes and no feature print, and brings a web framework to build. The Swift here is one
file with no packages; HTTP stays in Python, like every other Iris server.

## Checked against

Five 1536×1536 PNGs from Pan's store, same Mac (M2 Ultra, macOS 27.0.1), compared with
w4r3z-pan's own test script built from source:

| image | aesthetics | utility | text lines (at ≥ 0.5) | top labels |
|---|---|---|---|---|
| `wshfhv2r` | 0.5625 | no | 0 | machine 0.3219, computer_monitor 0.3213 |
| `uhnan6gw` | 0 | yes | 52 (52) | document 0.9146, screenshot 0.9146 |
| `zxgisfxx` | 0 | yes | 27 (25) | document 0.9243, screenshot 0.9243 |
| `ibr7r6wh` | 0.31494140625 | yes | 47 (36) | consumer_electronics 0.7463, people 0.6572 |
| `ih4so4u5` | 0.56201171875 | yes | 16 (15) | consumer_electronics 0.8772, adult 0.7485 |

Every number matches that script's output, and two runs give the same answer.
