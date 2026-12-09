"""PAD fusion + colourless gate (log 0411): min() of two models, IR/grey crop scores 0."""
import _bootstrap  # noqa: F401
import numpy as np
import pad

assert pad.fuse([0.9, 0.2]) == 0.2 and pad.fuse([0.4, 0.8]) == 0.4
assert pad.fuse([0.9, None]) is None, "an unusable second score must not silently pass as live"

grey = np.full((60, 60, 3), 120, np.uint8)
assert pad.chroma(grey) == 0.0
colour = grey.copy(); colour[..., 2] += 40            # red channel up: chroma 40
assert abs(pad.chroma(colour) - 40.0) < 1e-6


class Stub:   # stands in for a TRT engine: always "real"
    def __call__(self, x):
        return np.array([[0.99, 0.01]], np.float32)


class Low:
    def score(self, img, bbox):
        return 0.1


r = pad.PadRunner.__new__(pad.PadRunner)
r.run = Stub()
img = np.zeros((200, 200, 3), np.uint8); img[...] = (90, 110, 150)     # coloured scene
box = (50, 50, 150, 150)
assert r.score(img, box) > 0.9
r.second = Low()
assert r.score(img, box) == 0.1, "the second model can only lower the score"
r.second = None
assert pad.PadRunner.second is None
img[...] = 128                                                           # colourless scene (IR)
assert r.score(img, box) == 0.0, "a colourless crop is rejected before any model runs"
class Boom:
    def score(self, img, bbox):
        raise RuntimeError("engine gone")


img[...] = (90, 110, 150)
r.second = Boom()
assert r.score(img, box) is None, "a broken second model must fail closed, not fall back to MN3 alone"
r.second = None
print("test_pad_fusion ok: min fusion, None stays None, IR crop fails closed")
