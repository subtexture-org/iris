#!/usr/bin/env python3
"""Fetch the model files over several connections each, and never lose what arrived.

usage: fetch_models.py MANIFEST
MANIFEST has one file per line: dest|url|bytes (dest relative to MODELS_DIR).

Each file is fetched as RANGES byte ranges in parallel into one preallocated file.
A range that breaks is retried from where it stopped, with backoff; the container
does not exit on a dropped connection. Progress for each range is kept next to the
file (<dest>.ranges), so a restart of this script within the same container resumes.

Hugging Face answers a model URL with a redirect to a signed CDN address. The signed
address is fetched without the token (the CDN rejects a second credential) and is
resolved again when it expires (HTTP 403).

Log lines, all prefixed "fetch:", one per minute while downloading:
    fetch: 12.3 of 45.5 GB, 38.2 MB/s over the last minute, about 15 min left
and one when each file starts and finishes. Exit 0 when every file has its exact
size; exit 3 if FETCH_DEADLINE_MIN passes first, with a line saying how far it got.

Environment: MODELS_DIR, HF_TOKEN, RANGES (default 8), FETCH_DEADLINE_MIN (default 180).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

MODELS_DIR = os.environ.get("MODELS_DIR", "/app/ComfyUI/models")
TOKEN = os.environ.get("HF_TOKEN", "")
RANGES = int(os.environ.get("RANGES", "8"))
DEADLINE = time.time() + 60 * int(os.environ.get("FETCH_DEADLINE_MIN", "180"))
CHUNK = 1 << 20


def log(msg: str) -> None:
    print(f"fetch: {msg}", flush=True)


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None


_opener = urllib.request.build_opener(NoRedirect)


def signed_url(url: str) -> str:
    """The CDN address the model URL redirects to (or the URL itself if it does not)."""
    req = urllib.request.Request(url, method="HEAD",
                                 headers={"Authorization": f"Bearer {TOKEN}"} if TOKEN else {})
    try:
        with _opener.open(req, timeout=60) as r:
            return url if r.status == 200 else r.headers.get("Location", url)
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            return urllib.parse.urljoin(url, e.headers["Location"])
        raise


class File:
    def __init__(self, dest: str, url: str, size: int):
        self.dest, self.url, self.size = dest, url, size
        self.path = os.path.join(MODELS_DIR, dest)
        self.state_path = self.path + ".ranges"
        self.lock = threading.Lock()
        self.cdn = None
        step = -(-size // RANGES)
        self.ranges = [[i, min(i + step, size), 0] for i in range(0, size, step)]  # start, end, done
        if os.path.exists(self.state_path) and os.path.exists(self.path):
            try:
                saved = json.load(open(self.state_path))
                if [r[:2] for r in saved] == [r[:2] for r in self.ranges]:
                    self.ranges = saved
            except Exception:
                pass

    def done_bytes(self) -> int:
        with self.lock:
            return sum(r[2] for r in self.ranges)

    def save(self) -> None:
        with self.lock:
            tmp = self.state_path + ".tmp"
            json.dump(self.ranges, open(tmp, "w"))
            os.replace(tmp, self.state_path)

    def url_now(self, refresh: bool = False) -> str:
        with self.lock:
            if self.cdn is None or refresh:
                self.cdn = signed_url(self.url)
            return self.cdn

    def worker(self, idx: int, errors: list) -> None:
        r = self.ranges[idx]
        delay = 5
        refresh = False
        with open(self.path, "r+b") as f:
            while r[2] < r[1] - r[0]:
                if time.time() > DEADLINE:
                    return
                start = r[0] + r[2]
                try:
                    req = urllib.request.Request(self.url_now(refresh),
                                                 headers={"Range": f"bytes={start}-{r[1] - 1}"})
                    refresh = False
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        if resp.status != 206:
                            raise IOError(f"expected 206 for a range, got {resp.status}")
                        f.seek(start)
                        while True:
                            buf = resp.read(CHUNK)
                            if not buf:
                                break
                            f.write(buf)
                            with self.lock:
                                r[2] += len(buf)
                    delay = 5
                except urllib.error.HTTPError as e:
                    refresh = e.code in (401, 403, 410)   # the signed address expired
                    errors.append(f"{self.dest} part {idx + 1}: HTTP {e.code}")
                    time.sleep(delay); delay = min(delay * 2, 120)
                except Exception as e:                    # noqa: BLE001  dropped connection
                    errors.append(f"{self.dest} part {idx + 1}: {type(e).__name__}: {str(e)[:80]}")
                    time.sleep(delay); delay = min(delay * 2, 120)
                finally:
                    f.flush()
                    self.save()


def main() -> int:
    files = []
    for line in open(sys.argv[1]):
        line = line.strip()
        if line:
            dest, url, size = line.split("|")
            files.append(File(dest, url, int(size)))
    total = sum(f.size for f in files)
    have = 0
    todo = []
    for f in files:
        if os.path.exists(f.path) and os.path.getsize(f.path) == f.size and not os.path.exists(f.state_path):
            have += f.size
            log(f"{f.dest} already present")
        else:
            todo.append(f)
    if not todo:
        log(f"all {len(files)} files present")
        return 0

    need = sum(f.size - f.done_bytes() for f in todo)
    st = os.statvfs(MODELS_DIR)
    free = st.f_bavail * st.f_frsize
    log(f"{len(todo)} files to fetch, {need / 1e9:.1f} GB still needed, {free / 1e9:.1f} GB free on disk, "
        f"{RANGES} connections per file, deadline {int((DEADLINE - time.time()) / 60)} min")
    if free < need + 1e9:
        log(f"STOP: not enough disk: need {need / 1e9:.1f} GB plus 1 GB room, have {free / 1e9:.1f} GB")
        return 4

    errors: list = []
    t0 = time.time()
    last_t, last_b = t0, have + sum(f.done_bytes() for f in todo)
    for f in todo:
        os.makedirs(os.path.dirname(f.path), exist_ok=True)
        if not os.path.exists(f.path):
            with open(f.path, "wb") as fh:
                fh.truncate(f.size)
        f.save()
        log(f"{f.dest} started ({f.size / 1e9:.1f} GB)")
        threads = [threading.Thread(target=f.worker, args=(i, errors), daemon=True)
                   for i in range(len(f.ranges))]
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            time.sleep(1)
            now = time.time()
            if now - last_t >= 60:
                got = have + sum(x.done_bytes() for x in todo)
                rate = (got - last_b) / (now - last_t)
                left = (total - got) / rate / 60 if rate > 0 else float("inf")
                eta = f"about {left:.0f} min left" if left != float("inf") else "no progress this minute"
                log(f"{got / 1e9:.1f} of {total / 1e9:.1f} GB, {rate / 1e6:.1f} MB/s over the last minute, {eta}")
                if errors:
                    log(f"{len(errors)} connection retries this minute, last: {errors[-1]}")
                    errors.clear()
                last_t, last_b = now, got
        if f.done_bytes() != f.size:
            got = have + sum(x.done_bytes() for x in todo)
            log(f"STOP: deadline of {os.environ.get('FETCH_DEADLINE_MIN', '180')} min reached at "
                f"{got / 1e9:.1f} of {total / 1e9:.1f} GB; this machine's connection is too slow")
            return 3
        os.remove(f.state_path)
        log(f"{f.dest} done")
    log(f"all files fetched in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
