#!/usr/bin/env python3
"""Smoke test for the sidecar /preview endpoint (PR reference).

Generates a synthetic frame, POSTs it with a depth list, and asserts the
contract: one JPEG per requested depth, each decodable, SBS-shaped
(width == 2 x height within rounding). Run against a sidecar that carries
the /preview patch:

    SBS_TOKEN_FILE=/path/to/token python3 preview_smoke.py [base_url]
"""
import io
import os
import subprocess
import sys
import tempfile
import urllib.request
import uuid

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8760"
TOKEN = os.environ.get("SBS_SIDECAR_TOKEN", "")
if not TOKEN:
    _tf = os.environ.get("SBS_TOKEN_FILE", "")
    if _tf and os.path.exists(_tf):
        with open(_tf) as f:
            TOKEN = f.read().strip()
if not TOKEN:
    sys.exit("no token: set SBS_SIDECAR_TOKEN or SBS_TOKEN_FILE")

frame = tempfile.mktemp(suffix=".png")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
                "-i", "testsrc2=size=640x360:rate=24", "-frames:v", "1",
                frame], check=True, timeout=60)
depths = "0,10,20,30,40"
boundary = uuid.uuid4().hex
with open(frame, "rb") as f:
    data = f.read()
body = (
    f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
    f"filename=\"frame.png\"\r\nContent-Type: image/png\r\n\r\n"
).encode() + data + (
    f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"depths\""
    f"\r\n\r\n{depths}\r\n--{boundary}--\r\n"
).encode()
req = urllib.request.Request(
    BASE + "/preview", data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}",
             "X-Sbs-Token": TOKEN})
import json
from PIL import Image
resp = json.loads(urllib.request.urlopen(req, timeout=300).read())
imgs = resp.get("images", [])
want = len([d for d in depths.split(",") if d.strip()])
assert len(imgs) == want, f"expected {want} images, got {len(imgs)}"
for i, im in enumerate(imgs):
    raw = __import__("base64").b64decode(im["jpeg"])
    w, h = Image.open(io.BytesIO(raw)).size
    assert w == 2 * h or abs(w - 2 * h) <= 2, f"image {i} not SBS: {w}x{h}"
    print(f"  depth {im['depth']}: {w}x{h} {len(raw)} bytes")
os.unlink(frame)
print(f"SMOKE OK: {want} SBS previews, all decodable")