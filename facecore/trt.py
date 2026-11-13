"""TensorRT runner: engine file -> the same callable as OrtRunner (tensor -> list of arrays).

No pycuda: device memory goes through libcudart with ctypes, so the only dependencies are the
system's `tensorrt` (JetPack) and numpy. Batch 1, static shapes (the engines come from the static
ONNX pair, build_engines.sh). One runner = one engine = one execution context; not thread-safe,
callers serialise (the API holds a lock).
"""
import ctypes
import threading

import numpy as np

_cudart = None


def _rt():
    global _cudart
    if _cudart is None:
        for name in ("libcudart.so", "libcudart.so.11.0", "/usr/local/cuda/lib64/libcudart.so"):
            try:
                _cudart = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if _cudart is None:
            raise RuntimeError("libcudart not found (CUDA toolkit of JetPack)")
    return _cudart


def _check(code, what):
    if code != 0:
        raise RuntimeError("%s failed (cuda error %d)" % (what, code))


class TrtRunner:
    H2D, D2H = 1, 2

    def __init__(self, engine_path):
        import tensorrt as trt
        self._lock = threading.Lock()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("could not load %s (built on another device or TensorRT version?)" % engine_path)
        self.context = self.engine.create_execution_context()
        rt = _rt()
        self.names, self.is_input, self.shapes, self.dtypes, self.dptr = [], [], [], [], []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            if any(d < 0 for d in shape):
                raise RuntimeError("binding %s has a dynamic shape %s: use the static ONNX" % (
                    self.engine.get_binding_name(i), shape))
            # trt.nptype() of TensorRT 8.5 uses np.bool, gone in numpy 1.24: map the types ourselves
            dt = np.dtype({trt.DataType.FLOAT: np.float32, trt.DataType.HALF: np.float16,
                           trt.DataType.INT32: np.int32, trt.DataType.INT8: np.int8,
                           trt.DataType.BOOL: np.bool_}[self.engine.get_binding_dtype(i)])
            ptr = ctypes.c_void_p()
            _check(rt.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(int(np.prod(shape)) * dt.itemsize)), "cudaMalloc")
            self.names.append(self.engine.get_binding_name(i))
            self.is_input.append(self.engine.binding_is_input(i))
            self.shapes.append(shape); self.dtypes.append(dt); self.dptr.append(ptr)
        self.in_idx = [i for i, v in enumerate(self.is_input) if v]
        self.out_idx = [i for i, v in enumerate(self.is_input) if not v]
        if len(self.in_idx) != 1:
            raise RuntimeError("expected one input binding, found %d" % len(self.in_idx))
        self.input_shape = self.shapes[self.in_idx[0]]
        self.precision = "fp16" if "fp16" in engine_path else "fp32"

    def __call__(self, tensor):
        rt = _rt()
        i = self.in_idx[0]
        x = np.ascontiguousarray(tensor, dtype=self.dtypes[i])
        if x.shape != self.shapes[i]:
            raise ValueError("input shape %s, engine wants %s" % (x.shape, self.shapes[i]))
        with self._lock:
            _check(rt.cudaMemcpy(self.dptr[i], x.ctypes.data_as(ctypes.c_void_p),
                                 ctypes.c_size_t(x.nbytes), self.H2D), "cudaMemcpy H2D")
            if not self.context.execute_v2([p.value for p in self.dptr]):
                raise RuntimeError("TensorRT execute_v2 returned False")
            outs = []
            for j in self.out_idx:
                y = np.empty(self.shapes[j], dtype=self.dtypes[j])
                _check(rt.cudaMemcpy(y.ctypes.data_as(ctypes.c_void_p), self.dptr[j],
                                     ctypes.c_size_t(y.nbytes), self.D2H), "cudaMemcpy D2H")
                outs.append(y)
        return outs

    def close(self):
        rt = _rt()
        for p in self.dptr:
            rt.cudaFree(p)
        self.dptr = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
