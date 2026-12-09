"""padcap.py: off by default, timed, rate-capped, lossless, budgeted. No model, no camera."""
import json
import tempfile
from pathlib import Path

import _bootstrap  # noqa: F401
import padcap

try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP  cv2/numpy missing")
    raise SystemExit(0)

# crop box: 50% margin each side, clamped, PAD box re-expressed inside the crop
crop, inner = padcap.crop_box([100, 50, 140, 100], 640, 360)
assert crop == (80, 25, 160, 125), crop
assert inner == [20, 25, 60, 75], inner
crop, inner = padcap.crop_box([0, 0, 40, 40], 640, 360)   # at the corner: clamped, inner keeps the true box
assert crop[:2] == (0, 0) and inner[:2] == [0, 0]

rng = np.random.default_rng(1)
frame = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
faces = [{"bbox": [100, 50, 140, 100], "pad": 0.42}, {"bbox": [300, 100, 360, 170], "pad": None}]
T = 1_800_000_000.0

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    padcap._S.update({"until": 0.0, "last": {}, "day": "", "bytes": 0, "saved": 0, "skipped_budget": 0})
    assert padcap.maybe_save(frame, faces, "cam1", 7, 1, root=root, now=T) == 0          # off by default
    assert not padcap.status(now=T)["on"]
    padcap.set_minutes(1, now=T)
    assert padcap.status(now=T)["on"]
    assert padcap.maybe_save(frame, faces, "cam1", 7, 1, root=root, now=T) == 1          # pad=None face skipped
    assert padcap.maybe_save(frame, faces, "cam1", 8, 1, root=root, now=T + 0.01) == 0   # rate cap
    assert padcap.maybe_save(frame, faces, "cam2", 8, 1, root=root, now=T + 0.01) == 1   # cap is per camera
    # a restart resets the frame ids: the same (cam, fid) must not overwrite the earlier crop
    first_run = padcap._RUN
    padcap._RUN = first_run + "x"
    assert padcap.maybe_save(frame, faces, "cam1", 7, 1, root=root, now=T + 0.5) == 1
    padcap._RUN = first_run
    names = [json.loads(line)["file"] for line in open(next(root.iterdir()) / "index.jsonl")]
    assert len(names) == len(set(names)) == 3 and all((next(root.iterdir()) / n).exists() for n in names), names
    assert padcap.maybe_save(frame, faces, "cam1", 9, 1, root=root, now=T + 61) == 0     # timed off
    day = next(root.iterdir())
    assert oct(day.stat().st_mode & 0o777) == "0o700"
    rows = [json.loads(line) for line in open(day / "index.jsonl")]
    assert [(r["cam"], r["fid"], r["i"]) for r in rows] == [("cam1", 7, 0), ("cam2", 8, 0), ("cam1", 7, 0)]
    png = day / rows[0]["file"]
    assert oct(png.stat().st_mode & 0o777) == "0o600"
    back = cv2.imread(str(png))
    x1, y1, x2, y2 = rows[0]["crop"]
    assert np.array_equal(back, frame[y1:y2, x1:x2]), "PNG must be lossless"
    # budget: a full day stops the writes instead of filling the disk
    padcap._S["bytes"] = padcap.DAY_BUDGET_B
    padcap.set_minutes(1, now=T + 100)
    assert padcap.maybe_save(frame, faces, "cam1", 10, 1, root=root, now=T + 100) == 0
    assert padcap.status(now=T + 100)["skipped_budget"] == 1
    assert padcap.set_minutes(0, now=T + 100)["on"] is False
    assert padcap.set_minutes(10_000, now=T)["seconds_left"] == padcap.MAX_MINUTES * 60
    # a broken frame never raises into the door loop
    padcap.set_minutes(1, now=T + 200)
    assert padcap.maybe_save(None, faces, "cam1", 11, 1, root=root, now=T + 200) == 0
print("test_padcap ok: off by default, timed, per-camera cap, lossless, budgeted")
