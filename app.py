"""face-recognition-app: the page's detect/embed stages as an HTTP service.

The contract (see README, GET /openapi.json) is what the browser client and, later, an NPU
camera share. This file is only the reference implementation: FastAPI + uniface on
ONNX Runtime. A camera that cannot run Python implements the same four routes natively.

Runs on facecore (numpy + OpenCV + ONNX Runtime; Python 3.8 ok), not on uniface.
Near-stateless on purpose: door lists stay in the client, matching runs in the page. There are
three persistent exceptions, all box-local. The recognition zone (log 0340) is door geometry, not
identity, and every client must see the same one (zone.json). The gallery (log 0348) is identity
data - vectors - so the BOX is its ONLY storage (gallery.json, 0o600, log 0349): the page keeps
nothing, pulls on every connect and pushes every mutation (a stale tab cannot flatten a newer
enrollment - the server rejects it). The metrics log (log 0343)
+ its debug frames (log 0346, metrics/frames/) are the
page's own decision record - what the operator measures "how correct is this system" with - and
carries identity names, so it stays on the box (metrics/, never deployed or synced). The
service turns pixels into faces and 512-d vectors, nothing else, so moving it onto a camera
moves only the network, never the gallery.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import socket
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import gst_tls

gst_tls.preload()       # must run before cv2/numpy (lifespan imports ORT/TRT): see gst_tls.py

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile, Response
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import source  # noqa: E402
import wire  # noqa: E402
import config as cfgmod  # noqa: E402
# static-shape ONNX pair (yuz npuprep --export). An appliance install puts models/ next to
# app.py; a dev checkout keeps them in the repo's shared models/uniface-static.
_MODELS_DEFAULT = HERE / "models"
if not _MODELS_DEFAULT.is_dir():
    _MODELS_DEFAULT = HERE.parents[1] / "models" / "uniface-static"
MODELS = cfgmod.as_path("FRA_MODELS", "models", str(_MODELS_DEFAULT))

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

    kind = cfgmod.cfg("FRA_RUNNER", "runner", "onnx")   # onnx | tensorrt
    wide = None                                          # optional 640x384 detector for wide frames
    if kind == "tensorrt":
        from facecore.trt import TrtRunner
        prec = cfgmod.cfg("FRA_PRECISION", "precision", "fp16")
        eng_dir = cfgmod.as_path("FRA_ENGINES", "engines", str(cfgmod.data_home() / "engines"))
        det = TrtRunner(str(eng_dir / ("retinaface_mnet_v2.%s.engine" % prec)))
        rec = TrtRunner(str(eng_dir / ("arcface_mnet.%s.engine" % prec)))
        # optional: built by build_engines.sh WIDE=1; absent means the square detector serves every frame
        wide_path = eng_dir / ("retinaface_mnet_v2_640x384.%s.engine" % prec)
        if wide_path.is_file():
            wide = TrtRunner(str(wide_path))
        STATE["providers"] = {"det": ["TensorRT-" + prec], "rec": ["TensorRT-" + prec]}
        STATE["runner"] = "tensorrt-" + prec
    else:
        providers = cfgmod.cfg("FRA_PROVIDERS", "providers", "CPUExecutionProvider").split(",")
        det = OrtRunner(str(MODELS / "retinaface_mnet_v2.static.onnx"), providers)
        rec = OrtRunner(str(MODELS / "arcface_mnet.static.onnx"), providers)
        wide_path = MODELS / "retinaface_mnet_v2_640x384.static.onnx"
        if wide_path.is_file():
            wide = OrtRunner(str(wide_path), providers)
        STATE["providers"] = {"det": det.session.get_providers(), "rec": rec.session.get_providers()}
        STATE["runner"] = "onnx-cpu"
    STATE["engine"] = FaceEngine(det, rec, det_wide_runner=wide)
    # liveness scorer (log 0353): a disabled switch or a missing engine means analyze omits `pad`
    pad_env = cfgmod.cfg("FRA_PAD", "pad", "")  # "0"=off, "1"/""=default engine, else a path
    if cfgmod.cfg("FRA_PAD_ENABLED", "pad_enabled", True, cast=bool) and pad_env != "0":
        pad_path = Path(pad_env) if pad_env not in ("", "1") else (cfgmod.data_home() / "pad" / "antispoof_mn3.fp16.engine")
        if pad_path.is_file():
            try:
                from pad import PadRunner
                STATE["pad"] = PadRunner(str(pad_path))
            except Exception as e:  # never block the door on the liveness model
                print("pad disabled (load failed):", e, flush=True)
    yield
    STATE.clear()


app = FastAPI(title="face-recognition-app", version=API_VERSION, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    # the client page is served from some localhost port; a camera deployment sets YUZ_ORIGINS
    allow_origin_regex=cfgmod.cfg("FRA_ORIGINS", "origins", r"https?://(localhost|127\.0\.0\.1)(:\d+)?"),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Frame-Id"],     # a cross-origin page matches a result to its frame by this id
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
        "pad": STATE.get("pad") is not None,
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
    pad = STATE.get("pad")
    if pad is not None:
        for f in faces:  # p_live per face (log 0353); None only when the crop is unusable
            f["pad"] = pad.score(img, f["bbox"])
    return {"width": img.shape[1], "height": img.shape[0], "faces": faces, "ms": ms}


# ---- camera sources (RTSP pulled by the service, frames polled by the page) ----
SOURCES = source.load()


@app.get("/v1/sources")
def sources():
    """names, status and role only; URLs (credentials) never leave sources.json.

    `decoder` (opencv | gst) and `age_ms` (newest frame's age, null before the first frame)
    are additive: the fields a client already reads are unchanged. `role` (recognition | recorder)
    is additive too: the page builds its two camera lists from it (0328: the two panes never
    borrow each other's cameras).
    """
    return {"sources": [dict({"name": n, "ok": s.frame is not None, "error": s.error, "size": s.size, "role": s.role}, **s.status())
                        for n, s in SOURCES.items()]}


def _source(name):
    s = SOURCES.get(name)
    if s is None:
        raise HTTPException(404, "unknown source")
    s.touch()
    return s


def _tight(request):
    """Small kernel send buffer for a long-lived response (best effort, a miss changes nothing else).

    "Latest wins" only works if old pictures wait in OUR queue: the kernel autotunes the send buffer up to
    megabytes, and on a weak link that is seconds of stale frames already beyond reach. 32 KB (x2 by the
    kernel) bounds it to ~0.2 s at 3 Mbit/s, so a stalled link blocks the sender and the next frame is the newest.
    """
    try:
        request._send.__self__.transport.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 32768)
    except Exception:
        pass


def _jpeg_params(q, w):
    return min(max(q, 10), 95), min(max(w, 0), 4096)


@app.get("/v1/sources/{name}/frame")
def source_frame(name: str, q: int = source.JPEG_Q, w: int = 0):
    """The newest frame as one JPEG. `q` (10-95) and `w` (width in px, 0 = full) are opt-in: the bare route is q92, full size."""
    s = _source(name)
    q, w = _jpeg_params(q, w)
    deadline = time.time() + 6.0          # first request: wait for the stream to open
    got = s.jpeg_for(q, w)
    while got is None and time.time() < deadline:
        time.sleep(0.05)
        got = s.jpeg_for(q, w)
    if got is None:
        raise HTTPException(503, s.error or "no frame yet")
    return Response(got[0], media_type="image/jpeg",
                    headers={"X-Frame-Id": str(got[1]), "Cache-Control": "no-store"})


def _result(fid, size, faces, ms, waited, ts):
    return {"frame_id": fid, "width": size[0], "height": size[1], "faces": faces, "ms": ms,
            "waited_ms": waited, "ts": ts}


def _json(r):
    # same bytes JSONResponse would render, minus FastAPI's per-float jsonable_encoder walk (~1.3 ms per face)
    return json.dumps(r, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":")).encode("utf-8")


@app.post("/v1/sources/{name}/analyze")
def source_analyze(name: str, after: int = 0, threshold: float = 0.5, fmt: str = "json"):
    """Analyse the source's own newest frame: no upload, no frame GET for the analysis.

    `after` = the last frame id the caller has seen. A frame newer than that is analysed at once;
    otherwise this waits up to ~150 ms for one, then analyses the newest regardless (the caller
    dedupes on `frame_id`). Concurrent requests are handed different frames (see Source.take_newer).
    Coordinates are in the pixels `/frame` serves for the same `frame_id`. The engine path is the one
    `/v1/analyze` uses (the TensorRT runners hold their own lock).
    `fmt=bin` answers in the compact binary of wire.py (embedding as float16); the default is the JSON.
    """
    s = _source(name)
    got = s.take_newer(after)
    if got is None:
        raise HTTPException(503, s.error or "no frame yet (the stream is opening, retry in a second)")
    frame, fid, size, waited, ts = got
    faces, ms = STATE["engine"].analyze(frame, threshold)
    r = _result(fid, size, faces, ms, waited, ts)
    if fmt == "bin":
        return Response(wire.pack_result(r), media_type="application/octet-stream")
    return Response(_json(r), media_type="application/json")


@app.get("/v1/sources/{name}/stream")
async def source_stream(name: str, request: Request, threshold: float = 0.5, fmt: str = "bin"):
    """Continuous analysis of the newest frame, pushed as small results over ONE long-lived response.

    No request per frame, so the rate does not depend on the round-trip time; a slow link only costs the
    results it could not carry: a result still waiting to be sent is replaced by a newer one (latest wins).
    `fmt=bin` (default): wire.py messages (u32 length + result); `fmt=json`: one JSON object per line.
    A plain WebSocket would do the same job but the Jetson venv has no websocket library.
    """
    s = _source(name)
    _tight(request)
    loop = asyncio.get_running_loop()
    ready, stop, box = asyncio.Event(), threading.Event(), {}

    def put(msg):                     # runs on the event loop
        box["msg"] = msg
        ready.set()

    def work():
        after = 0
        while not stop.is_set():
            s.touch()
            got = s.take_newer(after, wait_s=0.5, claim_s=0)
            if got is None:
                stop.wait(0.2)
                continue
            frame, fid, size, waited, ts = got
            if fid <= after:
                continue
            after = fid
            faces, ms = STATE["engine"].analyze(frame, threshold)
            r = _result(fid, size, faces, ms, waited, ts)
            msg = wire.message(wire.pack_result(r)) if fmt == "bin" else _json(r) + b"\n"
            loop.call_soon_threadsafe(put, msg)

    threading.Thread(target=work, daemon=True).start()

    async def gen():
        try:
            while True:
                await ready.wait()
                ready.clear()
                yield box.pop("msg")
        finally:
            stop.set()                # the client went away: the worker ends after its current frame

    return StreamingResponse(gen(), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


@app.get("/v1/sources/{name}/video")
async def source_video(name: str, request: Request, q: int = 80, w: int = 0, fps: float = 25.0):
    """The picture as ONE long-lived response of JPEGs (wire.py `video` messages), paced at `fps`.

    The display channel: `q`, `w`, `fps` are what the client turns down on a weak link (it reconnects with
    new values); analysis never waits for it. When the link is slower than the frame rate the next frame
    sent is the newest one, not the next in line.
    """
    s = _source(name)
    _tight(request)
    q, w = _jpeg_params(q, w)
    gap = 1.0 / min(max(fps, 1.0), 30.0)
    loop = asyncio.get_running_loop()

    async def gen():
        after, due = 0, time.time()
        while True:
            s.touch()
            got = await loop.run_in_executor(None, s.wait_jpeg, after, q, w)
            if got is None:
                await asyncio.sleep(0.05)
                continue
            data, fid, ts, _ = got
            after = fid
            yield wire.message(wire.pack_video(fid, ts, data))
            due = max(due + gap, time.time() - gap)       # keep the pace, never try to catch up after a stall
            await asyncio.sleep(max(0.0, due - time.time()))

    return StreamingResponse(gen(), media_type="application/octet-stream", headers={"Cache-Control": "no-store"})


# ---- the recognition zone: the only client-shared setting this service stores ----
# The zone (polygon, filter switch, closeness threshold) is door policy, not identity: it must be
# the same on every client and survive a browser reset, so it lives here in one JSON file.
# The service stays stateless otherwise - no faces, no vectors, no gallery (log 0340).
ZONE_FILE = cfgmod.as_path("FRA_ZONE", "zone", str(cfgmod.data_home() / "zone.json"))


def _zone_read():
    try:
        z = json.loads(ZONE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None
    return z if isinstance(z, dict) else None


@app.get("/v1/zone")
def zone_get():
    """The saved recognition zone: {pts, on, minH}; pts is null when no polygon was saved."""
    z = _zone_read() or {}
    return {"pts": z.get("pts"), "on": bool(z.get("on")), "minH": z.get("minH", 12)}


@app.post("/v1/zone")
def zone_set(z: dict):
    """Save the zone: pts = >=3 [x,y] pairs normalised 0-1 (null = no polygon), on = filter switch,
    minH = 1-80 (face-box height as % of frame height). Written atomically - a reader never sees
    a half-written zone."""
    pts = z.get("pts")
    if pts is not None and (
        not isinstance(pts, list) or len(pts) < 3
        or not all(isinstance(p, (list, tuple)) and len(p) == 2
                   and all(isinstance(v, (int, float)) and 0.0 <= float(v) <= 1.0 for v in p) for p in pts)
    ):
        raise HTTPException(422, "pts must be >=3 [x,y] pairs in 0-1")
    try:
        min_h = int(z.get("minH", 12))
    except Exception:
        raise HTTPException(422, "minH must be an integer 1-80")
    if not 1 <= min_h <= 80:
        raise HTTPException(422, "minH must be 1-80")
    payload = {"pts": pts, "on": bool(z.get("on")), "minH": min_h}
    tmp = ZONE_FILE.with_name(ZONE_FILE.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(ZONE_FILE)
    return {"ok": True, **payload}


# ---- the gallery store: the box is the single source of truth (log 0348) ----
# The page keeps its IndexedDB working copy and pushes every save; on connect it pulls and the
# newer version wins (LWW), so an enrollment done while offline revives at the next connect.
# Vectors are identity data: gallery.json stays on the box (0o600, never deployed or synced).
GALLERY_FILE = cfgmod.as_path("FRA_GALLERY", "gallery", str(cfgmod.data_home() / "gallery.json"))
GALLERY_LOCK = threading.Lock()
GALLERY_MAX_B = 16 * 1024 * 1024
_SET_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _gallery_read():
    try:
        g = json.loads(GALLERY_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return g if isinstance(g, dict) and isinstance(g.get("sets"), dict) else {}


@app.get("/v1/gallery")
def gallery_get(engine_set: str = Query("", alias="set")):
    """The stored gallery payload for one engine set (?set=, e.g. retinaface-arcface), or null."""
    if not _SET_RE.match(engine_set or ""):
        raise HTTPException(422, "set must be an engine-set name")
    entry = _gallery_read().get("sets", {}).get(engine_set)
    return {"ok": True, "payload": entry.get("payload") if isinstance(entry, dict) else None}


@app.post("/v1/gallery")
def gallery_put(row: dict = Body(...)):
    """Store one engine set's gallery: {set, version, payload}. LWW by version - an incoming
    version not newer than the stored one is a no-op (kept), so a stale device cannot flatten a
    newer enrollment. The payload is stored verbatim; the service never reads vectors.
    Atomic write (tmp + replace), 0o600: identity data stays box-local."""
    set_name = row.get("set")
    if not isinstance(set_name, str) or not _SET_RE.match(set_name):
        raise HTTPException(422, "set must be an engine-set name")
    version = row.get("version")
    if not isinstance(version, int) or version < 0:
        raise HTTPException(422, "version must be a millisecond timestamp")
    payload = row.get("payload")
    if not isinstance(payload, dict):
        raise HTTPException(422, "payload must be a JSON object")
    try:
        line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except ValueError as e:
        raise HTTPException(422, "payload is not serialisable JSON (%s)" % str(e)[:80])
    n_b = len(line.encode("utf-8"))
    if n_b > GALLERY_MAX_B:
        ids = payload.get("ids") or []
        tpl = sum(len(i.get("templates") or []) for i in ids if isinstance(i, dict))
        store_b = len(json.dumps(payload.get("store"), ensure_ascii=False).encode("utf-8")) if payload.get("store") is not None else 0
        print("gallery 413: set=%s size=%d bytes · %d ids · %d templates · store=%d bytes"
              % (set_name, n_b, len(ids), tpl, store_b), flush=True)
        raise HTTPException(413, "gallery payload over %d bytes (was %d)" % (GALLERY_MAX_B, n_b))
    with GALLERY_LOCK:
        sets = _gallery_read().get("sets", {})
        entry = sets.get(set_name)
        if isinstance(entry, dict) and entry.get("version", 0) >= version:
            return {"ok": True, "kept": entry.get("version", 0)}
        sets[set_name] = {"version": version, "payload": payload}
        tmp = GALLERY_FILE.with_name(GALLERY_FILE.name + ".tmp")
        tmp.write_text(json.dumps({"sets": sets}, ensure_ascii=False), encoding="utf-8")
        os.chmod(str(tmp), 0o600)
        tmp.replace(GALLERY_FILE)
    return {"ok": True, "version": version}


# ---- recognition metrics: the page's decision rows, appended as JSONL (log 0343) ----
# The third persistent exception (zone, gallery, metrics). The page records every door-gate
# decision (plus, behind its own switch, every voting frame) so real traffic can answer "how
# correct is this system". The rows carry identity names: they stay ON THE BOX (metrics/ is never
# deployed, synced or reported); while the page records nothing, this service writes nothing.
METRICS_DIR = cfgmod.as_path("FRA_METRICS_DIR", "metrics_dir", str(cfgmod.data_home() / "metrics"))
METRICS_LOCK = threading.Lock()
METRICS_MAX_B = 16 * 1024


@app.post("/v1/metrics")
def metrics_add(row: dict = Body(...)):
    """Append one JSON line to metrics/metrics-YYYY-MM-DD.jsonl (the box's local date).

    `row` is stored verbatim; the service neither reads nor interprets it (analysis is jq/python on
    the box). A non-dict is 422, a row over METRICS_MAX_B is 413 - a client that grows a row
    beyond that has a bug, not a bigger metric.
    """
    if not isinstance(row, dict):
        raise HTTPException(422, "row must be a JSON object")
    try:
        line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    except ValueError as e:
        raise HTTPException(422, "row is not serialisable JSON (%s)" % str(e)[:80])
    if len(line.encode("utf-8")) > METRICS_MAX_B:
        raise HTTPException(413, "row over %d bytes" % METRICS_MAX_B)
    try:
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        with METRICS_LOCK:
            # 0o600: the rows carry identity names - the day file is never group/world readable
            fd = os.open(str(METRICS_DIR / ("metrics-%s.jsonl" % time.strftime("%Y-%m-%d"))),
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    except OSError:
        raise HTTPException(500, "metrics write failed")
    return {"ok": True, "day": time.strftime("%Y-%m-%d")}


@app.post("/v1/metrics/frame")
async def metrics_frame(image: UploadFile = File(...), ref: str = Form(""),
                        name: str = Form(""), cam: str = Form("")):
    """Debug frame: while the page's 'metrik kaydı' switch is on, each voting frame is posted here
    too (log 0346). Written under metrics/frames/GÜN/f<ref>.jpg, 0o600 - these are identity
    images, they stay ON THE BOX and never enter the JSONL; the join is ref = the vote row's ts
    (digits only: a client value is never a path). Not a JPEG or over 1 MB is rejected."""
    if not (ref and ref.isdigit() and len(ref) <= 16):
        raise HTTPException(422, "ref must be the vote row's millisecond ts")
    data = await image.read()
    if len(data) > 1024 * 1024:
        raise HTTPException(413, "frame over 1 MB")
    if not data.startswith(b"\xff\xd8"):
        raise HTTPException(422, "not a JPEG")
    try:
        d = METRICS_DIR / "frames" / time.strftime("%Y-%m-%d")
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(str(d), 0o700)
        fd = os.open(str(d / ("f%s.jpg" % ref)), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
    except OSError:
        raise HTTPException(500, "frame write failed")
    return {"ok": True, "day": time.strftime("%Y-%m-%d")}


# ---- the client page, served by the same process (same origin: no CORS, no mixed content) ----
# deploy.sh copies yuz-uniface-client to ./client; without it the service is API-only.
CLIENT = cfgmod.as_path("FRA_CLIENT", "client", str(HERE / "client"))
if (CLIENT / "index.html").is_file():
    from fastapi.staticfiles import StaticFiles

    class _Fresh(StaticFiles):
        """Assets revalidate every load (ETag keeps a no-change load a cheap 304); the DOCUMENT is
        never stored at all: a rapid F5 in Chrome serves even a no-cache document from memory
        (seen live during the gallery commissioning, log 0349) - no-store closes that hole, so a
        plain reload always runs the deployed page."""
        async def get_response(self, path, scope):
            r = await super().get_response(path, scope)
            if path in ("", ".", "index.html"):
                r.headers["Cache-Control"] = "no-store, max-age=0"
            else:
                r.headers["Cache-Control"] = "no-cache"
            return r

    app.mount("/", _Fresh(directory=str(CLIENT), html=True), name="client")
