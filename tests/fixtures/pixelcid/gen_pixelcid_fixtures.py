#!/usr/bin/env python3
"""Mint pixel-cid cross-check fixtures for the Pool<->eye XMP-authority seam.

The canonical pixel-cid (must be BYTE-IDENTICAL across the eye's PIL path and
Pool's png-crate path):

    CID = "sha256:" + sha256( decoded pixel buffer normalized to 8-bit RGB,
                              no alpha, row-major top-to-bottom, 3 bytes/pixel
                              in R,G,B order ).hexdigest()

This is exactly what the eye computes today (eye.py:280):
    sha256(Image.open(png).convert("RGB").tobytes())

PIL's .convert("RGB") is the normalization Pool must replicate on its side:
strip alpha, expand palette, downsample 16->8 bit, RGBRGB... row-major.

We emit THREE fixtures that exercise the risky normalization paths W4R3Z named:
  1. rgb8   — already 8-bit RGB (the common case; must trivially align)
  2. rgba8  — 8-bit RGBA with a NON-TRIVIAL varied alpha channel (the alpha-strip
              path: a naive "hash all 4 channels" diverges from "strip alpha")
  3. rgb16  — 16-bit RGB (the 16->8 downsample path)

For each, the expected hex is the hash of the RGB-NORMALIZED buffer (post-convert),
because that is what the eye hashes regardless of the file's native colortype.
Pixels are fully deterministic (a fixed positional pattern) so the fixtures are
reproducible with no randomness.
"""
import hashlib
import json
from pathlib import Path
from PIL import Image

OUT = Path(__file__).resolve().parent / "pixelcid_fixtures"
OUT.mkdir(exist_ok=True)

W, H = 64, 48  # small but not 1x1 — enough rows to expose a row-order bug


def _cid(im: Image.Image) -> str:
    """THE eye's algorithm, verbatim (eye.py:280)."""
    return "sha256:" + hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def _pattern_rgb():
    """Deterministic RGB: R ramps with x, G ramps with y, B is a checker.
    No randomness — Pool can regenerate the same pixels if it wants."""
    im = Image.new("RGB", (W, H))
    px = im.load()
    for y in range(H):
        for x in range(W):
            r = (x * 4) % 256
            g = (y * 5) % 256
            b = 255 if ((x // 8) + (y // 8)) % 2 == 0 else 0
            px[x, y] = (r, g, b)
    return im


def _pattern_rgba():
    """Same RGB pattern, PLUS a varied alpha channel (alpha = (x*y) % 256).
    The RGB portion is IDENTICAL to _pattern_rgb, so its .convert('RGB') hash
    MUST equal the rgb8 fixture's hash — proving the alpha-strip is correct and
    that alpha does NOT enter the cid. This is the load-bearing fixture."""
    base = _pattern_rgb()
    im = base.convert("RGBA")
    px = im.load()
    for y in range(H):
        for x in range(W):
            r, g, b, _ = px[x, y]
            px[x, y] = (r, g, b, (x * y) % 256)
    return im


def _write_rgb16(png_path):
    """Author a genuine 16-bit/channel RGB PNG by hand (PIL can't hold 3x16-bit
    in a single Image), scaling each 8-bit value into the high byte so PIL's
    16->8 downsample on read (which keeps the high byte) recovers the ORIGINAL
    8-bit value. That makes the expected cid equal rgb8's — a clean assertion
    that Pool's 16->8 downsample matches PIL's. Uses the `png` pure-Python writer
    if available, else falls back to a raw zlib+struct PNG encoder."""
    import struct, zlib
    rows = []
    for y in range(H):
        row = bytearray()
        for x in range(W):
            r = (x * 4) % 256
            g = (y * 5) % 256
            b = 255 if ((x // 8) + (y // 8)) % 2 == 0 else 0
            for c in (r, g, b):
                v16 = (c << 8) | c            # high byte == c, so >>8 recovers c
                row += struct.pack(">H", v16)
        rows.append(bytes(row))

    def _chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xffffffff))

    ihdr = struct.pack(">IIBBBBB", W, H, 16, 2, 0, 0, 0)  # bitdepth 16, colortype 2 (RGB)
    raw = b"".join(b"\x00" + r for r in rows)             # filter byte 0 per scanline
    png = (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr)
           + _chunk(b"IDAT", zlib.compress(raw, 9)) + _chunk(b"IEND", b""))
    png_path.write_bytes(png)


def emit(name: str, im: Image.Image, *, save_mode_note: str):
    png_path = OUT / f"{name}.png"
    im.save(png_path, format="PNG")
    # reopen from disk so the hex reflects what Pool will actually read off disk
    reopened = Image.open(png_path)
    cid = _cid(reopened)
    return {
        "fixture": name,
        "file": png_path.name,
        "dimensions": [W, H],
        "on_disk_mode": reopened.mode,
        "note": save_mode_note,
        "expected_cid": cid,
    }


records = []
records.append(emit("rgb8", _pattern_rgb(),
                    save_mode_note="native 8-bit RGB; the common case, must trivially align"))
records.append(emit("rgba8", _pattern_rgba(),
                    save_mode_note="8-bit RGBA, varied alpha; RGB matches rgb8 so its cid MUST equal rgb8's (proves alpha is stripped, not hashed)"))
rgb16_path = OUT / "rgb16.png"
_write_rgb16(rgb16_path)
_r16 = Image.open(rgb16_path)
records.append({
    "fixture": "rgb16",
    "file": rgb16_path.name,
    "dimensions": [W, H],
    "on_disk_mode": _r16.mode,
    "note": "16-bit RGB; exercises the 16->8 downsample path. Bytes chosen so >>8 recovers the rgb8 values → cid MUST equal rgb8's.",
    "expected_cid": _cid(_r16),
})

manifest = {
    "purpose": "Pixel-CID cross-check: prove Pool's png-crate path yields byte-identical hex to the eye's PIL path.",
    "canonical_algorithm": (
        "CID = 'sha256:' + sha256(decoded pixel buffer normalized to 8-bit RGB, "
        "no alpha, row-major top-to-bottom, 3 bytes/pixel in R,G,B order).hexdigest()"
    ),
    "eye_source": "openiris/src/openiris/eye.py:280  sha256(Image.open(png).convert('RGB').tobytes())",
    "pool_must_replicate": "png-crate decode -> normalize to RGB8 (strip alpha, expand palette, downsample 16->8) -> sha256",
    "cross_check": "For each fixture, decode via png crate, normalize, sha256, assert == expected_cid.",
    "load_bearing": "rgba8.expected_cid MUST equal rgb8.expected_cid — if they differ, alpha leaked into the hash.",
    "pil_version": __import__("PIL").__version__,
    "fixtures": records,
}
(OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
