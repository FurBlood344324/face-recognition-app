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

    def score(self, img_bgr, bbox):
        """-> p_live in [0,1], or None when the crop is unusable (never guesses, never throws)."""
        import cv2
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            return None
        face = img_bgr[y1:y2, x1:x2]
        x = cv2.resize(face, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
        x = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = ((x.transpose(2, 0, 1)[None] - MEAN) / STD).astype(np.float32)
        out = np.asarray(self.run(x)).reshape(-1)
        if out.size != 2:
            return None
        return p_live(out)
