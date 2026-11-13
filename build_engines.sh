#!/usr/bin/env bash
# Build TensorRT engines from the static ONNX pair. Run ON the Jetson (an engine is tied to the
# device and the TensorRT version, so it is built here and never copied):
#   ./build_engines.sh            # FP16 (default)
#   PRECISION=fp32 ./build_engines.sh
set -euo pipefail
cd "$(dirname "$0")"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
PRECISION="${PRECISION:-fp16}"
mkdir -p engines
FLAG=""; [ "$PRECISION" = fp16 ] && FLAG="--fp16"
for m in retinaface_mnet_v2 arcface_mnet; do
  "$TRTEXEC" --onnx="models/$m.static.onnx" --saveEngine="engines/$m.$PRECISION.engine" $FLAG \
    --workspace=1024 > "engines/$m.$PRECISION.log" 2>&1
  grep -e "mean:" -e "GPU Compute" "engines/$m.$PRECISION.log" | tail -2 | sed "s/^/$m: /"
  echo "$m -> engines/$m.$PRECISION.engine"
done
