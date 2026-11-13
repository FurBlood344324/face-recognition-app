import time

from .arcface import ArcFace
from .retinaface import RetinaFace

ENGINE_ID = "uniface:retinaface-mnet_v2+arcface-mnet"   # same weights, same vector space as the uniface engine


class OrtRunner:
    """ONNX Runtime session behind the runner call (CPU, CUDA or TensorRT providers)."""

    def __init__(self, path, providers=None):
        import os
        import onnxruntime as ort
        # Jetson modes switch cores off; ORT pins threads by index and aborts on an offline core
        # unless the count is explicit. Count only the cores this process may use.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.environ.get("YUZ_THREADS") or len(os.sched_getaffinity(0)))
        self.session = ort.InferenceSession(path, opts, providers=providers or ["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def __call__(self, tensor):
        return self.session.run(self.output_names, {self.input_name: tensor})


class FaceEngine:
    engine_id = ENGINE_ID

    def __init__(self, det_runner, rec_runner, det_size=(640, 640), threshold=0.5):
        self.det = RetinaFace(det_runner, size=det_size, threshold=threshold)
        self.rec = ArcFace(rec_runner)

    def detect(self, img, threshold=None):
        return self.det.detect(img, threshold)

    def embed(self, img, kps):
        return self.rec.embed(img, kps)

    def analyze(self, img, threshold=None):
        t0 = time.perf_counter()
        faces = self.det.detect(img, threshold)
        for f in faces:
            f["embedding"] = self.rec.embed(img, f["kps"]).tolist()
        return faces, (time.perf_counter() - t0) * 1000.0
