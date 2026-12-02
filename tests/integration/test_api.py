"""Seconds-long CPU check of the HTTP contract against the public fixtures.

    ../../../../.venv/bin/python -I test_api.py
"""
import json, os, sys
import numpy as np
import _bootstrap  # noqa: F401  (puts the project root on sys.path)
FIX = _bootstrap.FIXTURES  # face images are personal data and are not in the repo
if not _bootstrap.fixtures_available():
    raise SystemExit("SKIP  no face images at %s -- set YUZ_FIXTURES to a folder of your own" % FIX)
from fastapi.testclient import TestClient
import app as A

def read(n): return open(os.path.join(FIX, n), "rb").read()

with TestClient(A.app) as c:
    h = c.get("/v1/health").json()
    assert h["ok"] and h["embedding_size"] == 512 and h["runner"] == "onnx-cpu"
    d = c.post("/v1/detect", files={"image": ("a.jpg", read("ap1.jpg"))}).json()
    assert len(d["faces"]) == 1 and len(d["faces"][0]["kps"]) == 5
    e = c.post("/v1/embed", files={"image": ("a.jpg", read("ap1.jpg"))},
               data={"kps": json.dumps(d["faces"][0]["kps"])}).json()["embedding"]
    a = c.post("/v1/analyze", files={"image": ("a.jpg", read("ap1.jpg"))}).json()["faces"][0]["embedding"]
    assert abs(np.dot(e, a) - 1) < 1e-5 and abs(np.linalg.norm(e) - 1) < 1e-4
    b = c.post("/v1/analyze", files={"image": ("b.jpg", read("ap2.jpg"))}).json()["faces"][0]["embedding"]
    x = c.post("/v1/analyze", files={"image": ("c.jpg", read("abd1.jpg"))}).json()["faces"][0]["embedding"]
    same, diff = float(np.dot(a, b)), float(np.dot(a, x))
    assert same > 0.5 > 0.3 > diff, (same, diff)
    assert c.post("/v1/detect", files={"image": ("x", b"nope")}).status_code == 400
    assert c.post("/v1/embed", files={"image": ("a.jpg", read("ap1.jpg"))}, data={"kps": "[[1,2]]"}).status_code == 422
    r = c.options("/v1/detect", headers={"Origin": "http://127.0.0.1:4173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://127.0.0.1:4173"
print("TEST OK  same %.3f diff %.3f" % (same, diff))
