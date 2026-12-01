#!/usr/bin/env bash
# Build TensorRT engines from the static ONNX pair. Run ON the Jetson (an engine is tied to the
# device and the TensorRT version, so it is built here and never copied):
#   ./build_engines.sh                     # FP16 (default), the two engines the service needs
#   PRECISION=fp32 ./build_engines.sh
#   WIDE=1 ./build_engines.sh              # + retinaface_mnet_v2_640x384 (optional, see below)
#
# The wide engine is the same detector pinned to a 16:9 canvas: 44% of a letterboxed 640x360 frame
# is padding, and this one has none. It is optional -- without it `app.py` loads only the square pair
# and every frame takes the 640x640 path. It needs models/retinaface_mnet_v2_640x384.static.onnx
# (scripts/export_models.py --wide); the script skips it with a note when that file is missing.
set -euo pipefail
cd "$(dirname "$0")"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
PRECISION="${PRECISION:-fp16}"
WIDE="${WIDE:-0}"
mkdir -p engines
FLAG=""; [ "$PRECISION" = fp16 ] && FLAG="--fp16"
for m in retinaface_mnet_v2 arcface_mnet; do
  "$TRTEXEC" --onnx="models/$m.static.onnx" --saveEngine="engines/$m.$PRECISION.engine" $FLAG \
    --workspace=1024 > "engines/$m.$PRECISION.log" 2>&1
  grep -e "mean:" -e "GPU Compute" "engines/$m.$PRECISION.log" | tail -2 | sed "s/^/$m: /"
  echo "$m -> engines/$m.$PRECISION.engine"
done
WIDE_ONNX=models/retinaface_mnet_v2_640x384.static.onnx
if [ "$WIDE" = 1 ] && [ -f "$WIDE_ONNX" ]; then
  "$TRTEXEC" --onnx="$WIDE_ONNX" --saveEngine="engines/retinaface_mnet_v2_640x384.$PRECISION.engine" $FLAG \
    --workspace=1024 > "engines/retinaface_mnet_v2_640x384.$PRECISION.log" 2>&1
  grep -e "mean:" -e "GPU Compute" "engines/retinaface_mnet_v2_640x384.$PRECISION.log" | tail -2 | sed "s/^/wide: /"
  echo "wide -> engines/retinaface_mnet_v2_640x384.$PRECISION.engine"
elif [ "$WIDE" = 1 ]; then
  echo "note: WIDE=1 but $WIDE_ONNX is missing (scripts/export_models.py --wide); wide engine skipped"
fi
