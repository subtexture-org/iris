"""apple_vision — Apple's on-device Vision requests as four percepts, on the Mac.

    .venv/bin/python -m iris.apple_vision      # serves on apple_vision.url (127.0.0.1:7504)

Relayed by the door (port 7406) at POST /percept/aesthetics, /percept/ocr,
/percept/labels and /percept/featureprint. Raised by `iris start`, stopped by
`iris stop`; log <state>/logs/iris-apple-vision.log.

    POST /aesthetics    image                 -> overall_score (-1..1), is_utility
    POST /ocr           image [+ options]     -> lines: text, confidence, box
    POST /labels        image [+ confidence]  -> labels at or above the threshold
    POST /featureprint  image                 -> vector (768 floats), dim
    GET  /health

Every answer also carries `model` (one fixed name per percept), `revision` (Apple's
request revision), `os_version` and `provider: "mac"`. Apple ships these models with
macOS, so the same revision on two macOS versions is not promised to be the same
model; `revision` and `os_version` are there so a caller can record which ran. Pan
keys its indexes on `model` and stores the other two as provenance. The same revision
on macOS 15 and on a newer macOS was checked to agree (feature print cosine 0.9998+,
aesthetics within 0.005, identical text), so one server on either can serve.

The Vision requests are the Swift-only API of macOS 15+, so the work is done by a small
Swift program, apple_vision.swift, next to this file. This server compiles it with
`swiftc -O` into ~/.iris/bin/apple_vision when the source is newer than the binary,
keeps ONE copy running, and talks to it in JSON lines, one image at a time. It stays up
because the text model takes about 46 s to load after start and 0.3 s after that; the
server reads one image through all four requests at start, and answers 503 until that
is done.

If the Swift program dies, /health turns ok:false and every route answers 503 until a
human runs `iris stop` and `iris start`. Nothing restarts it.

Typical warm latencies on Apple Silicon (M2 Ultra), 1536x1536 PNGs: aesthetics
0.03 s, text 0.3 s, labels 0.05 s, feature print 0.03 s.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import config

DEFAULT_URL = "http://127.0.0.1:7504"
SOURCE = Path(__file__).with_name("apple_vision.swift")
BINARY = Path("~/.iris/bin/apple_vision").expanduser()
DEFAULT_LABEL_CONFIDENCE = 0.3
MODELS = {
    "aesthetics": "apple-vision-aesthetics",
    "ocr": "apple-vision-text",
    "labels": "apple-vision-labels",
    "featureprint": "apple-vision-featureprint",
}


def settings() -> dict:
    s = dict(config.get("apple_vision", default=None) or {})
    u = urlparse(str(s.get("url") or DEFAULT_URL))
    return {"enabled": bool(s.get("enabled")), "host": u.hostname or "127.0.0.1",
            "port": int(u.port or 7504)}


class Unreadable(Exception):
    """The upload is not an image Vision can open."""


class HelperDown(Exception):
    """The Swift program is not running."""


def build() -> None:
    """Compile apple_vision.swift when the binary is missing or older than the source."""
    if BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime:
        return
    BINARY.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    r = subprocess.run(["swiftc", "-O", str(SOURCE), "-o", str(BINARY)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"swiftc failed: {r.stderr.strip()[-600:]}")
    print(f"iris.apple_vision: compiled {SOURCE.name} in {time.time() - t0:.1f} s", file=sys.stderr)


def _warm_png() -> bytes:
    """A white card with a line of text on it, for loading the models at start. The text
    matters: with nothing to read, Vision never loads the model that reads."""
    import io

    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (768, 256), "white")
    ImageDraw.Draw(im).text((40, 90), "Iris reads this at start", fill="black",
                            font=ImageFont.load_default(size=56))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


class Helper:
    """The one running copy of the Swift program."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error: str | None = None
        self.proc: subprocess.Popen | None = None
        self.warm_seconds: float | None = None
        threading.Thread(target=self._start, daemon=True).start()

    def _start(self) -> None:
        try:
            build()
            self.proc = subprocess.Popen([str(BINARY)], stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE, text=True, bufsize=1)
            t0 = time.time()
            with tempfile.NamedTemporaryFile(suffix=".png", prefix="iris-vision-warm-") as tmp:
                tmp.write(_warm_png())
                tmp.flush()
                for op in MODELS:
                    self.ask({"op": op, "path": tmp.name})
            self.warm_seconds = round(time.time() - t0, 1)
            self.ready.set()
            print(f"iris.apple_vision: models loaded in {self.warm_seconds} s", file=sys.stderr)
        except Exception as e:                        # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            print(f"iris.apple_vision: FAILED to start: {self.error}", file=sys.stderr)

    def ask(self, req: dict) -> dict:
        with self.lock:
            p = self.proc
            if p is None or p.poll() is not None:
                self.error = self.error or f"the Swift program exited (code {p.poll() if p else None})"
                raise HelperDown(self.error)
            try:
                p.stdin.write(json.dumps(req) + "\n")
                p.stdin.flush()
                line = p.stdout.readline()
            except OSError as e:
                line = ""
                self.error = f"the Swift program's pipe broke ({e})"
            if not line:
                self.error = self.error or f"the Swift program exited (code {p.poll()})"
                print(f"iris.apple_vision: {self.error} on {req.get('op')}", file=sys.stderr)
                raise HelperDown(self.error)
        out = json.loads(line)
        if not out.pop("ok"):
            if out.get("unreadable"):
                raise Unreadable(out["error"])
            raise RuntimeError(out["error"])
        return out

    @property
    def ok(self) -> bool:
        return self.ready.is_set() and self.error is None


def _revision(text: str) -> int | str:
    """Apple's revision as a number ("revision3" -> 3); the raw text if it is not that shape."""
    m = re.fullmatch(r"revision(\d+)", text)
    return int(m.group(1)) if m else text


def _app():
    helper = Helper()
    app = FastAPI(title="apple-vision", description="Apple's on-device Vision requests")

    @app.get("/health")
    def health():
        return {"ok": helper.ok, "role": "apple-vision", "loaded": helper.ready.is_set(),
                "error": helper.error, "warm_seconds": helper.warm_seconds, "models": MODELS}

    async def run(op: str, image: UploadFile, extra: dict | None = None) -> dict:
        if not helper.ok:
            raise HTTPException(503, "apple-vision: " + (f"down: {helper.error}" if helper.error
                                                         else "models still loading"))
        suffix = os.path.splitext(image.filename or "")[1] or ".img"
        t0 = time.time()
        with tempfile.NamedTemporaryFile(suffix=suffix, prefix="iris-vision-") as tmp:
            while chunk := await image.read(8 << 20):
                tmp.write(chunk)
            tmp.flush()
            try:
                out = await run_in_threadpool(helper.ask, {"op": op, "path": tmp.name} | (extra or {}))
            except Unreadable as e:
                raise HTTPException(422, f"apple-vision: {e}")
            except HelperDown as e:
                raise HTTPException(503, f"apple-vision: down: {e}")
            except Exception as e:                    # noqa: BLE001
                print(f"iris.apple_vision: {op} failed on {image.filename!r}: {e}", file=sys.stderr)
                raise HTTPException(500, f"apple-vision: {op} failed ({str(e)[:200]})")
        out["revision"] = _revision(out["revision"])
        out |= {"elapsed_seconds": round(time.time() - t0, 3), "model": MODELS[op], "provider": "mac"}
        print(f"iris.apple_vision: {op} {image.filename!r} {out['elapsed_seconds']} s", file=sys.stderr)
        return out

    @app.post("/aesthetics")
    async def aesthetics(image: UploadFile = File(...)):
        return await run("aesthetics", image)

    @app.post("/ocr")
    async def ocr(image: UploadFile = File(...), languages: str | None = Form(None),
                  detect_language: bool | None = Form(None),
                  language_correction: bool | None = Form(None), level: str | None = Form(None)):
        if level not in (None, "accurate", "fast"):
            raise HTTPException(422, "apple-vision: level must be accurate or fast")
        extra: dict = {}
        if languages:
            extra["languages"] = [x.strip() for x in languages.split(",") if x.strip()]
        if detect_language is not None:
            extra["detect_language"] = detect_language
        if language_correction is not None:
            extra["language_correction"] = language_correction
        if level:
            extra["level"] = level
        out = await run("ocr", image, extra)
        return out | {"box_origin": "top-left", "box_units": "fraction of image width and height"}

    @app.post("/labels")
    async def labels(image: UploadFile = File(...), confidence: float | None = Form(None)):
        threshold = DEFAULT_LABEL_CONFIDENCE if confidence is None else confidence
        out = await run("labels", image)
        every = out["labels"]
        out["labels"] = [x for x in every if x["confidence"] >= threshold]
        return out | {"confidence": threshold, "labels_possible": len(every)}

    @app.post("/featureprint")
    async def featureprint(image: UploadFile = File(...)):
        return await run("featureprint", image)

    return app


def main(argv: list[str]) -> None:
    del argv
    s = settings()
    import uvicorn
    print(f"iris.apple_vision: POST /aesthetics /ocr /labels /featureprint on "
          f"http://{s['host']}:{s['port']}", file=sys.stderr)
    uvicorn.run(_app(), host=s["host"], port=s["port"], log_level="warning")


if __name__ == "__main__":
    main(sys.argv[1:])
