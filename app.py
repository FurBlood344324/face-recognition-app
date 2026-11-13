"""yuz-uniface-api: the page's detect/embed stages as an HTTP service.

The contract (see README, GET /openapi.json) is what the browser client and, later, an NPU
camera share. This file is only the reference implementation: FastAPI + uniface on
ONNX Runtime. A camera that cannot run Python implements the same four routes natively.

Runs on facecore (numpy + OpenCV + ONNX Runtime; Python 3.8 ok), not on uniface.
Stateless on purpose: the gallery, thresholds and door policy stay in the client. The
service turns pixels into faces and 512-d vectors, nothing else, so moving it onto a camera
moves only the network, never the policy.
"""
from __future__ import annotations

import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import gst_tls

gst_tls.preload()       # must run before cv2/numpy (lifespan imports ORT/TRT): see gst_tls.py

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Response
from fastapi.middleware.cors import CORSMiddleware

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import source  # noqa: E402
# static-shape ONNX pair (yuz npuprep --export); copy this folder to the box next to the service
MODELS = Path(os.environ.get("YUZ_MODELS", str(HERE.parents[1] / "models" / "uniface-static")))

API_VERSION = "1"
MAX_BYTES = 16 * 1024 * 1024
STATE: dict = {}

# Where the network can run behind this API. Only the CPU runner exists; an NPU runner is
# one more entry whose `ready` flips to True (yuzlib/engines/runner.py is the seam).
RUNNERS = {
    "onnx-cpu": {"label": "ONNX Runtime CPU", "ready": True},
    "tensorrt": {"label": "NVIDIA TensorRT (Jetson)", "ready": True, "note": "YUZ_RUNNER=tensorrt, engines/ from build_engines.sh"},
    "rknn": {"label": "Rockchip NPU (RKNN)", "ready": False},
    "hailo": {"label": "Hailo NPU", "ready": False},
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    from facecore.engine import FaceEngine, OrtRunner

    kind = os.environ.get("YUZ_RUNNER", "onnx")          # onnx | tensorrt
    if kind == "tensorrt":
        from facecore.trt import TrtRunner
        prec = os.environ.get("YUZ_PRECISION", "fp16")
        eng_dir = Path(os.environ.get("YUZ_ENGINES", str(HERE / "engines")))
        det = TrtRunner(str(eng_dir / ("retinaface_mnet_v2.%s.engine" % prec)))
        rec = TrtRunner(str(eng_dir / ("arcface_mnet.%s.engine" % prec)))
        STATE["providers"] = {"det": ["TensorRT-" + prec], "rec": ["TensorRT-" + prec]}
        STATE["runner"] = "tensorrt-" + prec
    else:
        providers = os.environ.get("YUZ_PROVIDERS", "CPUExecutionProvider").split(",")
        det = OrtRunner(str(MODELS / "retinaface_mnet_v2.static.onnx"), providers)
        rec = OrtRunner(str(MODELS / "arcface_mnet.static.onnx"), providers)
        STATE["providers"] = {"det": det.session.get_providers(), "rec": rec.session.get_providers()}
        STATE["runner"] = "onnx-cpu"
    STATE["engine"] = FaceEngine(det, rec)
    yield
    STATE.clear()


app = FastAPI(title="yuz-uniface-api", version=API_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # the client page is served from some localhost port; a camera deployment sets YUZ_ORIGINS
    allow_origin_regex=os.environ.get("YUZ_ORIGINS", r"https?://(localhost|127\.0\.0\.1)(:\d+)?"),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def corp(request, call_next):
    resp = await call_next(request)
    # the client page is cross-origin isolated (COEP require-corp); it may read this origin
    resp.headers["Cross-Origin-Resource-Policy"] = "cross-origin"
    return resp


def _decode(data: bytes) -> np.ndarray:
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than %d MB" % (MAX_BYTES >> 20))
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "not a decodable image")
    return img


def _check_kps(kps):
    pts = np.asarray(kps, dtype=np.float32)
    if pts.shape != (5, 2):
        raise HTTPException(422, "kps must be 5 points [[x,y]*5], got shape %s" % (pts.shape,))
    return pts


@app.get("/v1/health")
def health():
    eng = STATE["engine"]
    return {
        "ok": True,
        "api": API_VERSION,
        "engine_id": eng.engine_id,
        "embedding_size": 512,
        "runner": STATE["runner"],
        "providers": STATE["providers"],
        "runners": RUNNERS,
    }


@app.post("/v1/detect")
def detect(image: UploadFile = File(...), threshold: float = Form(0.5)):
    img = _decode(image.file.read())
    t0 = time.perf_counter()
    faces = STATE["engine"].detect(img, threshold)
    return {"width": img.shape[1], "height": img.shape[0], "faces": faces,
            "ms": (time.perf_counter() - t0) * 1000.0}


@app.post("/v1/embed")
def embed(image: UploadFile = File(...), kps: str = Form(...)):
    img = _decode(image.file.read())
    try:
        pts = _check_kps(json.loads(kps))
    except ValueError:
        raise HTTPException(422, "kps is not JSON")
    t0 = time.perf_counter()
    return {"embedding": STATE["engine"].embed(img, pts).tolist(), "ms": (time.perf_counter() - t0) * 1000.0}


@app.post("/v1/analyze")
def analyze(image: UploadFile = File(...), threshold: float = Form(0.5)):
    """detect + embed every face in one round trip (what a camera loop wants)."""
    img = _decode(image.file.read())
    faces, ms = STATE["engine"].analyze(img, threshold)
    return {"width": img.shape[1], "height": img.shape[0], "faces": faces, "ms": ms}


# ---- camera sources (RTSP pulled by the service, frames polled by the page) ----
SOURCES = source.load()


@app.get("/v1/sources")
def sources():
    """names and status only; URLs (credentials) never leave sources.json.

    `decoder` (opencv | gst) and `age_ms` (newest frame's age, null before the first frame)
    are additive: the fields a client already reads are unchanged.
    """
    return {"sources": [dict({"name": n, "ok": bool(s.jpeg), "error": s.error, "size": s.size}, **s.status())
                        for n, s in SOURCES.items()]}


@app.get("/v1/sources/{name}/frame")
def source_frame(name: str):
    s = SOURCES.get(name)
    if s is None:
        raise HTTPException(404, "unknown source")
    s.touch()
    deadline = time.time() + 6.0          # first request: wait for the stream to open
    jpeg, fid, size = s.latest()
    while jpeg is None and time.time() < deadline:
        time.sleep(0.05)
        jpeg, fid, size = s.latest()
    if jpeg is None:
        raise HTTPException(503, s.error or "no frame yet")
    return Response(jpeg, media_type="image/jpeg",
                    headers={"X-Frame-Id": str(fid), "Cache-Control": "no-store"})


# ---- the client page, served by the same process (same origin: no CORS, no mixed content) ----
# deploy.sh copies yuz-uniface-client to ./client; without it the service is API-only.
CLIENT = Path(os.environ.get("YUZ_CLIENT", str(HERE / "client")))
if (CLIENT / "index.html").is_file():
    from fastapi.staticfiles import StaticFiles
    app.mount("/", StaticFiles(directory=str(CLIENT), html=True), name="client")
