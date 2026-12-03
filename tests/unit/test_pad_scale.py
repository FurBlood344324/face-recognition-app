"""pad.p_live is pure: no model. `python test_pad_scale.py`. Log 0378: the MN3 graph ends in Softmax,
so its output is already a distribution; a second softmax squeezed p into sigma(2p-1) in [0.269, 0.731]."""
import math

import _bootstrap  # noqa: F401  (puts the project root on sys.path)
import pad

for p in (0.0, 0.02, 0.5, 0.93, 1.0):
    assert abs(pad.p_live([p, 1 - p]) - p) < 1e-9, p              # probabilities pass through untouched
# fp16 engine: sum off by ~1e-3 is still a distribution
assert abs(pad.p_live([0.9995, 0.0015]) - 0.9995) < 1e-9
# logits (a graph exported without its Softmax) are still softmaxed, once
assert abs(pad.p_live([2.0, -1.0]) - 1 / (1 + math.exp(-3.0))) < 1e-9
# the old bug, reproduced as a number: softmax of a distribution [p, 1-p] = sigma(2p-1)
sq = pad._softmax(__import__("numpy").array([1.0, 0.0]))[0]
assert abs(sq - 0.7310585786) < 1e-9
print("test_pad_scale ok: probabilities pass through, logits softmaxed once")
