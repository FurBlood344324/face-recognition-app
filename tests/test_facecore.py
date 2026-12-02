"""facecore against uniface, on the public fixtures (needs uniface: run on the PC, not the box).

    ../../../.venv/bin/python -I test_facecore.py
"""
import os, sys
import cv2, numpy as np
import _bootstrap  # noqa: F401  (puts the project root on sys.path)
FIX = _bootstrap.FIXTURES  # face images are personal data and are not in the repo
if not _bootstrap.fixtures_available():
    raise SystemExit("SKIP  no face images at %s -- set YUZ_FIXTURES to a folder of your own" % FIX)
CPU = ["CPUExecutionProvider"]

try:
    from uniface.constants import ArcFaceWeights, RetinaFaceWeights
except ImportError:
    raise SystemExit("SKIP  the uniface package is not installed (this test compares facecore "
                     "against it; run it on the PC, not on the box)")
from uniface.model_store import verify_model_weights
from uniface.detection import RetinaFace
from uniface.recognition import ArcFace
from facecore.engine import FaceEngine, OrtRunner

det_p = verify_model_weights(RetinaFaceWeights.MNET_V2)
rec_p = verify_model_weights(ArcFaceWeights.MNET)
eng = FaceEngine(OrtRunner(det_p, CPU), OrtRunner(rec_p, CPU))
ref_det, ref_rec = RetinaFace(providers=CPU), ArcFace(providers=CPU)
embs = {}
for name in ("ap1.jpg", "ap2.jpg", "abd1.jpg"):
    img = cv2.imread(os.path.join(FIX, name))
    ref = ref_det.detect(img)
    mine = eng.detect(img)
    assert len(ref) == len(mine) == 1, (name, len(ref), len(mine))
    assert np.abs(np.array(mine[0]["bbox"]) - ref[0].bbox).max() < 1e-2, "bbox differs"
    assert np.abs(np.array(mine[0]["kps"]) - ref[0].landmarks).max() < 1e-2, "landmarks differ"
    e_ref = ref_rec.get_normalized_embedding(img, ref[0].landmarks)
    e = eng.embed(img, mine[0]["kps"])
    cos = float(np.dot(e, e_ref))
    assert cos > 0.9999, (name, cos)
    embs[name] = e
    print("ok  %-9s boxes/landmarks equal, embedding cos %.6f" % (name, cos))
same = float(np.dot(embs["ap1.jpg"], embs["ap2.jpg"])); diff = float(np.dot(embs["ap1.jpg"], embs["abd1.jpg"]))
assert same > 0.5 > 0.3 > diff
# py3.8 syntax guard: facecore must not use 3.9+ only syntax
import ast
for f in os.listdir(os.path.join(HERE, "facecore")):
    if f.endswith(".py"):
        ast.parse(open(os.path.join(HERE, "facecore", f)).read(), feature_version=(3, 8))
print("TEST OK  same %.3f diff %.3f; facecore parses as Python 3.8" % (same, diff))
