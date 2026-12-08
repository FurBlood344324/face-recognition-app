"""Camera routes: /v1/sources and the per-source frame, analyze, stream and video endpoints.

Split out of app.py, which had grown to 620 lines and five unrelated groups of routes. The
routes are unchanged -- same paths, same responses -- only the module moved. STATE, _decode and
the config helpers come from app.py through a late import, so this module can be imported
before app.py has finished initialising (the engine does not exist until lifespan runs).

Registered by app.py with app.include_router(sources.router).
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

import padcap
import source
import wire

router = APIRouter()


def _state():
    """The live application state, resolved late: app.py imports this module at import time."""
    import app
    return app.STATE


def _decode(data):
    import app
    return app._decode(data)


def _add_pad(frame, faces):
    """the liveness score /v1/analyze gives: without it the door's liveness gate has no evidence (log 0378)"""
    import app
    return app.add_pad(frame, faces)


# ---- camera sources (RTSP pulled by the service, frames polled by the page) ----
SOURCES = source.load()


@router.get("/v1/sources")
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


@router.get("/v1/sources/{name}/frame")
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


@router.post("/v1/sources/{name}/analyze")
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
    faces, ms = _state()["engine"].analyze(frame, threshold)
    _add_pad(frame, faces)
    padcap.maybe_save(frame, faces, name, fid, ts)
    r = _result(fid, size, faces, ms, waited, ts)
    if fmt == "bin":
        return Response(wire.pack_result(r), media_type="application/octet-stream")
    return Response(_json(r), media_type="application/json")


@router.get("/v1/sources/{name}/stream")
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
            faces, ms = _state()["engine"].analyze(frame, threshold)
            _add_pad(frame, faces)
            padcap.maybe_save(frame, faces, name, fid, ts)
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


@router.get("/v1/sources/{name}/video")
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


