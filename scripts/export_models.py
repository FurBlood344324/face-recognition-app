#!/usr/bin/env python3
"""Produce the two static-shape ONNX models the service loads.

`deploy.sh`, `build_engines.sh` and `app.py` expect exactly:

    models/retinaface_mnet_v2.static.onnx   (1,3,640,640) -> loc/conf/landmarks
    models/arcface_mnet.static.onnx         (1,3,112,112) -> 512-d embedding

The shipped uniface weights are exported with dynamic dimensions; a converter
(and the TensorRT build) wants the input pinned. Pinning it and letting ONNX
Runtime fold what became constant is the whole job -- this file is the minimum
extracted from `yuz npuprep --export`, so it runs without the `yuz` package.

Run on the PC (Python 3.11), from the project root:

    pip install uniface            # pulls onnx, onnxruntime, opencv, numpy
    python3 scripts/export_models.py            # writes ./models/
    python3 scripts/export_models.py --out /tmp/x

The weights are downloaded by `uniface` into its own cache (~/.uniface/models)
and are never written into this repository: models/ is git-ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

# pin of the input; the outputs are re-inferred from it
STATIC_SHAPES = {"retinaface_mnet_v2": (1, 3, 640, 640), "arcface_mnet": (1, 3, 112, 112)}
# optional third model: the same RetinaFace pinned to a 16:9 canvas (384 = 12*32), for wide frames
WIDE_KEY, WIDE_SHAPE, WIDE_VARIANT = "retinaface_mnet_v2", (1, 3, 384, 640), "640x384"


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_static(src: str, dst: str, shape) -> None:
    """Pin the input to `shape`, re-infer every output shape, fold what became constant.

    The published graphs carry a Shape/Gather/Unsqueeze/Slice/Cast subgraph that only
    computes sizes; converters reject or mis-handle it. With the input pinned those
    nodes are constants and ONNX Runtime's BASIC level folds them without fusing
    anything vendor specific, so the result is plain ONNX with the same weights.
    """
    import onnx
    import onnxruntime as ort
    from onnx import shape_inference

    model = onnx.load(src)
    dim = model.graph.input[0].type.tensor_type
    del dim.shape.dim[:]
    for value in shape:
        dim.shape.dim.add().dim_value = value
    for out in model.graph.output:
        out.type.tensor_type.ClearField("shape")
    model = shape_inference.infer_shapes(model)
    tmp = dst + ".pre"
    onnx.save(model, tmp)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = dst
    try:
        ort.InferenceSession(tmp, opts, providers=["CPUExecutionProvider"])
    finally:
        os.remove(tmp)


def facts(path: str) -> dict:
    import onnx

    model = onnx.load(path)
    initializers = {i.name for i in model.graph.initializer}

    def dims(value):
        return [d.dim_value if d.dim_value > 0 else (d.dim_param or "?")
                for d in value.type.tensor_type.shape.dim]

    return {
        "inputs": [(i.name, dims(i)) for i in model.graph.input if i.name not in initializers],
        "outputs": [(o.name, dims(o)) for o in model.graph.output],
        "opset": [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")],
    }


def export(out_dir: str, wide: bool = False) -> dict:
    """Write both static models and return the max |difference| against the originals.

    `wide` adds `retinaface_mnet_v2_640x384.static.onnx`: the same weights and the same three
    outputs at 10080 priors, so `RetinaFace(size=(640,384))` decodes it unchanged.
    """
    import numpy as np
    import onnxruntime as ort
    from uniface.constants import ArcFaceWeights, RetinaFaceWeights
    from uniface.model_store import verify_model_weights

    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    jobs = [("retinaface_mnet_v2", RetinaFaceWeights.MNET_V2, STATIC_SHAPES["retinaface_mnet_v2"], None),
            ("arcface_mnet", ArcFaceWeights.MNET, STATIC_SHAPES["arcface_mnet"], None)]
    if wide:
        jobs.append((WIDE_KEY, RetinaFaceWeights.MNET_V2, WIDE_SHAPE, WIDE_VARIANT))
    result = {}
    for key, weights, shape, variant in jobs:
        src = verify_model_weights(weights)
        name = key + ("_" + variant if variant else "")
        dst = os.path.join(out_dir, name + ".static.onnx")
        make_static(src, dst, shape)
        # the same input through both graphs: pinning must not change a single value
        a = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
        b = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        x = (rng.standard_normal(shape) * 30).astype(np.float32)
        ra = a.run(None, {a.get_inputs()[0].name: x})
        rb = b.run(None, {b.get_inputs()[0].name: x})
        diff = max(float(np.abs(p - q).max()) for p, q in zip(ra, rb))
        result[name] = {"file": dst, "source": src, "max_abs_diff": diff,
                        "sha256": sha256(dst), "facts": facts(dst)}
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Export the static ONNX pair this service loads")
    ap.add_argument("--out", default="models", help="output directory (default: ./models)")
    ap.add_argument("--wide", action="store_true",
                    help="also write retinaface_mnet_v2_640x384.static.onnx (16:9 detector, optional)")
    args = ap.parse_args(argv)

    result = export(args.out, wide=args.wide)
    bad = 0
    for key, info in result.items():
        f = info["facts"]
        print("%-20s %s" % (key, info["file"]))
        print("  sha256        %s" % info["sha256"])
        print("  in  -> out    %s -> %s" % (f["inputs"], f["outputs"]))
        print("  opset         %s" % (f["opset"],))
        print("  max|diff| vs dynamic original  %.3g" % info["max_abs_diff"])
        if info["max_abs_diff"] > 1e-4:
            bad += 1
            print("  FAIL: static export changed the outputs")
        for name, shape in f["outputs"]:
            if not all(isinstance(d, int) for d in shape):
                bad += 1
                print("  FAIL: %s is not static" % name)
    print("\n%s" % ("OK: both models static, outputs unchanged" if not bad else "FAILED"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
