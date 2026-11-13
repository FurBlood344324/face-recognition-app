"""facecore: RetinaFace MNET_V2 + ArcFace MNET without the uniface dependency.

Only numpy + OpenCV, Python 3.8 compatible (a Jetson on JetPack 5 has 3.8; uniface needs 3.11).
The network is one callable (tensor -> list of raw outputs), so ONNX Runtime, TensorRT or an NPU
plug in the same way (see yuzlib/engines/runner.py). Pre/post-processing is a port of uniface's
(MIT) and is tested against it: staj/yuz/projects/yuz-uniface-api/test_facecore.py.
"""
from .engine import FaceEngine  # noqa: F401
