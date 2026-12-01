import os
import time

from .arcface import ArcFace
from .retinaface import RetinaFace

ENGINE_ID = "uniface:retinaface-mnet_v2+arcface-mnet"   # same weights, same vector space as the uniface engine

# A 16:9 frame letterboxed onto 640x640 leaves 44% of the canvas as padding: at or above this
# aspect ratio the second detector (640x384 for a camera frame) does the same work on real pixels.
WIDE_RATIO = 1.5


class OrtRunner:
    """ONNX Runtime session behind the runner call (CPU, CUDA or TensorRT providers)."""

    def __init__(self, path, providers=None):
        import onnxruntime as ort
        # Jetson modes switch cores off; ORT pins threads by index and aborts on an offline core
        # unless the count is explicit. Count only the cores this process may use.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("FRA_THREADS") or os.environ.get("YUZ_THREADS")
                                        or len(os.sched_getaffinity(0)))
        self.session = ort.InferenceSession(path, opts, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def __call__(self, tensor):
        return self.session.run(self.output_names, {self.input_name: tensor})


class FaceEngine:
    engine_id = ENGINE_ID

    def __init__(self, det_runner, rec_runner, det_size=(640, 640), threshold=0.5,
                 det_wide_runner=None, wide_size=(640, 384), wide_ratio=WIDE_RATIO):
        """`det_wide_runner` is optional: without it every frame goes to the square detector.

        YUZ_DET_WIDE=0 drops it even when supplied (a rollout switch, no other behaviour change).
        """
        self.det = RetinaFace(det_runner, size=det_size, threshold=threshold)
        if det_wide_runner is not None and os.environ.get("FRA_DET_WIDE", os.environ.get("YUZ_DET_WIDE", "1")) != "0":
            self.det_wide = RetinaFace(det_wide_runner, size=wide_size, threshold=threshold)
        else:
            self.det_wide = None
        self.wide_ratio = wide_ratio
        self.rec = ArcFace(rec_runner)

    def detector(self, img):
        """The detector for this frame: the wide one for frames at least `wide_ratio` as wide as tall."""
        w, h = img.shape[1], img.shape[0]
        if self.det_wide is not None and h > 0 and w >= self.wide_ratio * h:
            return self.det_wide
        return self.det

    @property
    def engines(self):
        """[{size, role}] — what is loaded, for a health/summary line."""
        out = [{"size": list(self.det.size), "role": "default"}]
        if self.det_wide is not None:
            out.append({"size": list(self.det_wide.size), "role": "wide"})
        return out

    def detect(self, img, threshold=None):
        return self.detector(img).detect(img, threshold)

    def embed(self, img, kps):
        return self.rec.embed(img, kps)

    def analyze(self, img, threshold=None):
        t0 = time.perf_counter()
        faces = self.detector(img).detect(img, threshold)
        for f in faces:
            f["embedding"] = self.rec.embed(img, f["kps"]).tolist()
        return faces, (time.perf_counter() - t0) * 1000.0
