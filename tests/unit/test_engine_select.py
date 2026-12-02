"""The detector selection rule, with a fake runner: no GPU, no ONNX, no face images.

    python3 test_engine_select.py          # any Python with numpy

RetinaFace's runner is one callable, so a stub that answers with the shapes the graph would produce
is enough to see which detector a frame reaches: the wide (640x384) one at an aspect ratio of 1.5
and up, the square one otherwise, and the square one always when no wide runner was supplied.
"""
import os

import numpy as np

import _bootstrap  # noqa: F401  (puts the project root on sys.path)

from facecore.engine import FaceEngine, WIDE_RATIO
from facecore.retinaface import anchors

CALLS = []


def stub(size):
    """(1,3,H,W) tensor -> [loc, conf, landmarks] cast to int32, the layout the real graph returns.

    Every output is labelled by the input height it was asked for, which is what the test reads back.
    """
    priors = anchors(*size)

    def runner(tensor):
        assert tensor.shape[2:] == (size[1], size[0]), (tensor.shape, size)
        CALLS.append(size)
        return [np.zeros((1, len(priors), 4), np.float32),
                np.zeros((1, len(priors), 2), np.float32),
                np.zeros((1, len(priors), 10), np.float32)]
    return runner


def rec_stub(tensor):
    return [np.ones((1, 512), np.float32) / 22.6]


def frame(w, h):
    return np.zeros((h, w, 3), np.uint8)


def which(engine, w, h):
    del CALLS[:]
    engine.detect(frame(w, h))
    assert len(CALLS) == 1, CALLS
    return CALLS[0]


eng = FaceEngine(stub((640, 640)), rec_stub, det_wide_runner=stub((640, 384)))

# a camera frame (16:9) and anything wider goes to the wide detector
assert which(eng, 640, 360) == (640, 384)
assert which(eng, 1280, 720) == (640, 384)
# exactly at the threshold counts as wide
assert which(eng, 3 * int(WIDE_RATIO * 100), 300) == (640, 384)
# square, portrait and just-under-threshold frames keep the square detector (a 384-high canvas would
# shrink the face by that much: scale = min(640/w, 384/h))
assert which(eng, 640, 640) == (640, 640)
assert which(eng, 480, 321) == (640, 640)
assert which(eng, 640, 480) == (640, 640)
assert which(eng, 640, 960) == (640, 640)
print("ok  wide rule: 16:9 and wider -> 640x384, square/portrait -> 640x640")

# no wide runner: every frame is the square one, and nothing raises
plain = FaceEngine(stub((640, 640)), rec_stub)
assert which(plain, 640, 360) == (640, 640)
assert which(plain, 1920, 1080) == (640, 640)
assert plain.engines == [{"size": [640, 640], "role": "default"}]
print("ok  no wide engine: single detector, unchanged")

# YUZ_DET_WIDE=0 keeps the wide runner unused (rollout switch)
os.environ["YUZ_DET_WIDE"] = "0"
off = FaceEngine(stub((640, 640)), rec_stub, det_wide_runner=stub((640, 384)))
assert which(off, 640, 360) == (640, 640)
assert [e["role"] for e in off.engines] == ["default"]
del os.environ["YUZ_DET_WIDE"]
print("ok  YUZ_DET_WIDE=0: wide detector loaded but unused")

# the prior count is the contract between the engine and the decode: 640x384 is 10080
assert len(anchors(640, 384)) == 10080 and len(anchors(640, 640)) == 16800
# and the anchors of a non-square canvas must be row-major (y outer, x inner): the graph flattens
# (H,W) that way, two min_sizes per cell, levels 8/16/32 laid end to end
w, h = 640, 384
a = anchors(w, h)
assert np.allclose(a[0, :2], [(0.5 * 8) / w, (0.5 * 8) / h]), a[0]
assert np.allclose(a[2, :2], [(1.5 * 8) / w, (0.5 * 8) / h]), a[2]   # next x, same y
assert np.allclose(a[160, :2], [(0.5 * 8) / w, (1.5 * 8) / h]), a[160]   # next y (80*2 per row)
assert np.allclose(a[7680, :2], [(0.5 * 16) / w, (0.5 * 16) / h]), a[7680]   # level 16 starts
print("ok  anchors: 10080 priors at 640x384, row-major")
print("TEST OK")
