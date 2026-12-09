"""Presentation-attack (liveness) scoring: MobileNetV3-large, CelebA-Spoof (log 0353).

2-class single-image classifier over the face crop -> p_live = P(face is a real person).
Source: kprokofi/light-weight-face-anti-spoofing (MIT), snapshot "anti-spoof-mn3.onnx"
(Google Drive, Oct 2020; upconverted to a TRT fp16 engine on the box, ~2.1 ms/frame).
README metrics: CelebA-Spoof AUC 0.998 / ACER 3.8% - but the paper number never gates our
door: the threshold is measured on THIS rig's frames (scripts/pad_probe.py over
metrics/frames/). Threshold 0.50 since 2026-11-30 (log 0353). The "0.73 live vs 0.27-0.31
photo" separation quoted there was a double-softmax artifact (log 0378): sigma(2p-1) squeezes
every p into 0.269..0.731. 0.5 maps to 0.5 on both scales, so no door decision changed.

Contract, from the upstream demo pipeline (demo_tools/wrapers.py + configs/config.py):
  input  (1,3,128,128) float32: crop the detector box EXACTLY (no extra margin),
         resize 128x128 INTER_CUBIC, BGR->RGB, /255, (x-mean)/std with
         mean [0.5931,0.4690,0.4229], std [0.2471,0.2214,0.2157]
  output (1,2) [real, spoof]. The exported graph ENDS in Softmax (node Softmax_440): the
         output is already a probability. p_live() softmaxes only when it is not one
         (a logits-exported engine), never twice.

Dead-end lesson (log 0353): MiniVision's Silent-Face-Anti-Spoofing open weights
(2.7_80x80_MiniFASNetV2 + V1SE, sha-verified, upstream pipeline reproduced bit-for-bit)
emit input-independent logits - constant p=[0.000,0.005,0.994] on their own sample
images. The open weights are non-functional; only the closed APK model works. Do not
retry that repo; MN3 is the adopted path.
"""
import numpy as np

INPUT_SIZE = 128
MEAN = np.array([0.5931, 0.4690, 0.4229]).reshape(3, 1, 1)
STD = np.array([0.2471, 0.2214, 0.2157]).reshape(3, 1, 1)


def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def p_live(out):
    """(2,) model output -> P(real). Already a distribution (in [0,1], sums to 1) -> taken as is;
    otherwise treated as logits. Softmax twice would squeeze p into sigma(2p-1) (log 0378)."""
    out = np.asarray(out, dtype=np.float64).reshape(-1)
    if out.min() >= 0.0 and out.max() <= 1.0 and abs(out.sum() - 1.0) < 1e-2:   # fp16 engine: sum ~1 +- 1e-3
        return float(out[0])
    return float(_softmax(out)[0])


# Colourless crop (night IR / black-and-white mode): the door rejects it (decision 2026-12-09, log 0411).
# chroma = mean(max-min over B,G,R) of the face core. Daylight real faces measured 8.7..37 (p5 26),
# a printed A4 ~12, a true IR frame ~0-2, so 4 only catches a really colourless picture.
MIN_CHROMA = 4.0


def chroma(face_bgr):
    """mean channel spread of the central half of a BGR crop (0 = grey). None for an empty crop."""
    h, w = face_bgr.shape[:2]
    c = face_bgr[h // 4:max(h // 4 + 1, 3 * h // 4), w // 4:max(w // 4 + 1, 3 * w // 4)].astype(np.int16)
    if c.size == 0:
        return None
    return float((c.max(2) - c.min(2)).mean())


class FacenoxRunner:
    """Second liveness model (facenox MiniFASNetV2-SE, Apache-2.0, log 0411), 128x128.
    Contract (upstream src/inference/preprocess.py): 1.5x square crop around the box (reflect-101),
    letterbox to 128, /255, BGR as is; output [real, spoof] logits. Run as a fp32 TRT engine (ORT CPU
    sessions crash on Jetson, log 0352)."""

    def __init__(self, path, expand=1.5):
        if str(path).endswith(".engine"):
            from facecore.trt import TrtRunner
            r = TrtRunner(str(path))
            self.run = lambda x: np.asarray(r(x)[0])
        else:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.intra_op_num_threads = so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            self.run = lambda x: sess.run([], {sess.get_inputs()[0].name: x})[0]
        self.expand = expand

    def score(self, img, bbox):
        import cv2
        x1, y1, x2, y2 = [float(v) for v in bbox]
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 8:
            return None
        m = max(w, h)
        size = int(m * self.expand)
        x, y = int(x1 + w / 2 - size / 2), int(y1 + h / 2 - size / 2)
        H, W = img.shape[:2]
        c = img[max(0, y):min(H, y + size), max(0, x):min(W, x + size)]
        if c.size == 0:
            return None
        c = cv2.copyMakeBorder(c, max(0, -y), max(0, y + size - H), max(0, -x), max(0, x + size - W),
                               cv2.BORDER_REFLECT_101)
        r = 128.0 / max(c.shape[:2])
        c = cv2.resize(c, (int(c.shape[1] * r), int(c.shape[0] * r)),
                       interpolation=cv2.INTER_LANCZOS4 if r > 1 else cv2.INTER_AREA)
        dw, dh = 128 - c.shape[1], 128 - c.shape[0]
        c = cv2.copyMakeBorder(c, dh // 2, dh - dh // 2, dw // 2, dw - dw // 2, cv2.BORDER_REFLECT_101)
        lg = np.asarray(self.run((c.transpose(2, 0, 1).astype(np.float32) / 255.0)[None])).reshape(-1)
        if lg.size != 2:
            return None
        return float(1.0 / (1.0 + np.exp(-(lg[0] - lg[1]))))


def fuse(scores):
    """Per-frame fusion of the liveness models: the LOWEST score wins (a spoof only has to fool one
    model to pass under max/mean, both have to be fooled under min). One None -> None (unusable)."""
    if any(s is None for s in scores):
        return None
    return min(scores)


class PadRunner:
    def __init__(self, path):
        if str(path).endswith(".engine"):
            from facecore.trt import TrtRunner
            self.run = TrtRunner(str(path))
        else:
            import onnxruntime as ort
            # Jetson lesson (log 0352): without explicit thread counts ORT tries to pin
            # CPU affinity and dies on pthread_setaffinity_np.
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            self.run = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            self.run = (lambda x, s=self.run: s.run(None, {s.get_inputs()[0].name: x}))

    second = None   # optional FacenoxRunner, set by the app when its engine is present
    _second_warned = False

    def score(self, img_bgr, bbox):
        """-> p_live in [0,1], or None when the crop is unusable (never guesses, never throws).
        A colourless crop (night IR) scores 0.0 and a second model, when loaded, can only lower the
        score (fuse = min)."""
        import cv2
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        face = img_bgr[y1:y2, x1:x2]
        ch = chroma(face)
        if ch is not None and ch < MIN_CHROMA:
            return 0.0
        x = cv2.resize(face, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((x.transpose(2, 0, 1)[None] - MEAN) / STD).astype(np.float32)
        out = np.asarray(self.run(x)).reshape(-1)
        if out.size != 2:
            return None
        p = p_live(out)
        if self.second is not None:
            try:
                p = fuse([p, self.second.score(img_bgr, bbox)])
            except Exception as e:
                # fail closed: falling back to MN3 alone would silently drop the fusion (MN3 alone lets
                # phone frames through, log 0411); None makes the door deny `no_liveness` and say so
                if not self._second_warned:
                    self._second_warned = True
                    print("pad: second model failed, scoring None (fail closed):", repr(e), flush=True)
                return None
        return p
