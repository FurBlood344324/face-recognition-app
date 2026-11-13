"""Per-stage timing of the face engine, no HTTP. Runs on the box or the PC.

    python bench.py IMAGE [runs] [provider,provider]
    YUZ_MODELS=./models .venv/bin/python bench.py fixture.jpg 30 CPUExecutionProvider
"""
import os, sys, time
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from facecore.engine import FaceEngine, OrtRunner
from facecore.retinaface import letterbox, MEAN
from facecore.align import align_face

MODELS = os.environ.get("YUZ_MODELS") or (os.path.join(HERE, "models") if os.path.isdir(os.path.join(HERE, "models"))
          else os.path.join(HERE, "..", "..", "models", "uniface-static"))
path = sys.argv[1]
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 30
providers = (sys.argv[3] if len(sys.argv) > 3 else "CPUExecutionProvider").split(",")
raw = open(path, "rb").read()
if providers[0] in ("tensorrt-fp16", "tensorrt-fp32"):
    from facecore.trt import TrtRunner
    prec = providers[0].split("-")[1]
    ED = os.environ.get("YUZ_ENGINES", os.path.join(HERE, "engines"))
    det = TrtRunner(os.path.join(ED, "retinaface_mnet_v2.%s.engine" % prec))
    rec = TrtRunner(os.path.join(ED, "arcface_mnet.%s.engine" % prec))
    print("runner", providers[0], "| cv2", cv2.__version__)
else:
    det = OrtRunner(os.path.join(MODELS, "retinaface_mnet_v2.static.onnx"), providers)
    rec = OrtRunner(os.path.join(MODELS, "arcface_mnet.static.onnx"), providers)
    print("providers", det.session.get_providers(), "| cv2", cv2.__version__, "| threads", cv2.getNumThreads())
eng = FaceEngine(det, rec)
if os.environ.get("YUZ_REF"):    # reference vector made on the PC (CPU, fp32): how far is this runner?
    import json
    ref = np.array(json.load(open(os.environ["YUZ_REF"])), dtype=np.float32)
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    fc = eng.detect(im)
    print("faces %d; cos vs PC fp32 reference: %.6f" % (len(fc), float(np.dot(eng.embed(im, fc[0]["kps"]), ref))))

def ms(): return time.perf_counter() * 1000.0
acc = {k: [] for k in ("decode", "det total", "  of it: net", "  of it: pre", "  of it: post", "align", "rec net", "total")}
for r in range(runs + 3):
    t0 = ms()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR); t1 = ms()
    faces = eng.detect(img); t2 = ms()                       # letterbox + tensor + net + post
    canvas, f = letterbox(img, (640, 640))
    tensor = np.ascontiguousarray((canvas.astype(np.float32) - MEAN).transpose(2, 0, 1)[None]); t3 = ms()
    det(tensor); t4 = ms()                                   # the network alone
    al = align_face(img, faces[0]["kps"]); t5 = ms()
    eng.rec.embed_aligned(al); t6 = ms()
    if r < 3: continue                                       # warm-up
    pre, net, total_det = t3 - t2, t4 - t3, t2 - t1
    acc["decode"].append(t1 - t0); acc["det total"].append(total_det)
    acc["  of it: net"].append(net); acc["  of it: pre"].append(pre)
    acc["  of it: post"].append(max(0.0, total_det - pre - net))
    acc["align"].append(t5 - t4); acc["rec net"].append(t6 - t5)
    acc["total"].append((t1 - t0) + total_det + (t5 - t4) + (t6 - t5))
print("image %dx%d, %d faces, %d runs (ms, median / p95)" % (img.shape[1], img.shape[0], len(faces), runs))
for k, v in acc.items():
    print("  %-14s %7.1f / %7.1f" % (k, np.median(v), np.percentile(v, 95)))
