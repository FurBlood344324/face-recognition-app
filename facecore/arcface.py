import cv2
import numpy as np

from .align import align_face


class ArcFace:
    """runner: tensor (1,3,112,112) float32 -> [embedding]. Mean/std 127.5, RGB, as uniface's MNET."""

    def __init__(self, runner, size=112):
        self.runner, self.size = runner, size

    def preprocess(self, aligned_bgr):
        img = cv2.resize(aligned_bgr, (self.size, self.size))
        blob = cv2.dnn.blobFromImage(img, scalefactor=1.0 / 127.5, size=(self.size, self.size),
                                     mean=(127.5, 127.5, 127.5), swapRB=True)
        return np.ascontiguousarray(blob, dtype=np.float32)

    def embed_aligned(self, aligned_bgr):
        v = np.asarray(self.runner(self.preprocess(aligned_bgr))[0], dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(v))
        if n == 0.0:
            raise ValueError("zero-norm vector: no embedding was produced")
        return v / n

    def embed(self, image_bgr, kps):
        return self.embed_aligned(align_face(image_bgr, kps, self.size))
