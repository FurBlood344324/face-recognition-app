"""Lossless PAD capture: the face crop the liveness model actually scored, saved as PNG (log 0409).

Why: the debug frames (metrics/frames/, log 0346) are the browser's preview picture, JPEG twice
(the /video rung at q80, then q0.90 on save). Two mild JPEG passes erase the screen texture the PAD
model keys on: a phone frame scored 0.005 live re-scores ~0.99 from its debug JPEG. So any offline
replay (low light, compression sweep) needs the RAW decoded frame, and only the service has it.

Off by default and timed: POST /v1/padcap {"minutes": N} turns it on for N minutes (max 240),
0 turns it off; a restart is always off. While on, each analysed camera frame with a scored face
is saved (rate-capped per camera) as metrics/pad/GÜN/<cam>_<run>_<fid>_<i>.png - the face box plus a
50% margin each side, so a darkening or a JPEG sweep can be applied around the face - and one row
per crop goes to metrics/pad/GÜN/index.jsonl: {cam, fid, ts, i, box (the PAD box inside the crop),
pad}. The vote row's (cam, fid) joins it to the door decision. These are identity images: 0o600,
under metrics/ (never deployed, synced or reported), and a day budget stops the writes.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

MAX_MINUTES = 240
MARGIN = 0.5            # of the box side, each side
MAX_FPS = 8.0           # per camera; the door window is 5 s, so ~40 crops a visit
DAY_BUDGET_B = 1_500_000_000

_LOCK = threading.Lock()
# frame ids restart at 0 with every service start: the start time keeps a restart on the same day from
# overwriting that day's earlier crops (it happened once, 146 files, log 0411)
_RUN = "%x" % int(time.time())
_S = {"until": 0.0, "last": {}, "day": "", "bytes": 0, "saved": 0, "skipped_budget": 0}


def _root():
    import app
    return Path(app.METRICS_DIR) / "pad"


def set_minutes(minutes, now=None):
    now = time.time() if now is None else now
    m = max(0.0, min(float(minutes), MAX_MINUTES))
    with _LOCK:
        _S["until"] = now + m * 60.0 if m > 0 else 0.0
    return status(now)


def status(now=None):
    now = time.time() if now is None else now
    with _LOCK:
        left = max(0.0, _S["until"] - now)
        return {"on": left > 0, "seconds_left": int(left), "day": _S["day"], "bytes_today": _S["bytes"],
                "saved": _S["saved"], "skipped_budget": _S["skipped_budget"],
                "max_fps": MAX_FPS, "budget_b": DAY_BUDGET_B}


def crop_box(bbox, w, h, margin=MARGIN):
    """-> (crop rect in the frame, the PAD box inside the crop); integer pixels, clamped."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    cx1, cy1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
    cx2, cy2 = min(w, int(round(x2 + mx))), min(h, int(round(y2 + my)))
    inner = [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]
    return (cx1, cy1, cx2, cy2), [round(v, 2) for v in inner]


def _due(cam, now):
    """rate cap + on/off, under the lock; True claims the slot."""
    with _LOCK:
        if now >= _S["until"]:
            return False
        if now - _S["last"].get(cam, 0.0) < 1.0 / MAX_FPS:
            return False
        _S["last"][cam] = now
        return True


def maybe_save(frame, faces, cam, fid, ts, root=None, now=None):
    """Called after add_pad on a camera frame. Never raises: capture must not break the door."""
    now = time.time() if now is None else now
    try:
        if not faces or not _due(cam, now):
            return 0
        import cv2
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        d = Path(root) if root is not None else _root()
        d = d / day
        h, w = frame.shape[:2]
        rows, blobs = [], []
        for i, f in enumerate(faces):
            if f.get("pad") is None:
                continue
            (cx1, cy1, cx2, cy2), inner = crop_box(f["bbox"], w, h)
            ok, png = cv2.imencode(".png", frame[cy1:cy2, cx1:cx2], [cv2.IMWRITE_PNG_COMPRESSION, 1])
            if not ok:
                continue
            name = "%s_%s_%d_%d.png" % ("".join(c for c in str(cam) if c.isalnum() or c in "-_")[:32], _RUN, int(fid), i)
            blobs.append((name, png.tobytes()))
            rows.append({"cam": cam, "fid": int(fid), "ts": ts, "i": i, "file": name, "box": inner,
                         "crop": [cx1, cy1, cx2, cy2], "frame": [w, h], "pad": f["pad"]})
        if not blobs:
            return 0
        size = sum(len(b) for _, b in blobs)
        with _LOCK:
            if _S["day"] != day:
                _S["day"], _S["bytes"] = day, 0
            if _S["bytes"] + size > DAY_BUDGET_B:
                _S["skipped_budget"] += 1
                return 0
            _S["bytes"] += size
            _S["saved"] += len(blobs)
            d.mkdir(parents=True, exist_ok=True)
            os.chmod(str(d), 0o700)
            for name, b in blobs:
                fd = os.open(str(d / name), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(b)
            fd = os.open(str(d / "index.jsonl"), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        return len(blobs)
    except Exception:
        return 0
