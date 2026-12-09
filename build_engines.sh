#!/usr/bin/env bash
# Build TensorRT engines from the static ONNX pair. Run ON the Jetson (an engine is tied to the
# device and the TensorRT version, so it is built here and never copied):
#   ./build_engines.sh                     # FP16 (default), the two engines the service needs
#   PRECISION=fp32 ./build_engines.sh
#   WIDE=1 ./build_engines.sh              # + retinaface_mnet_v2_640x384 (optional, see below)
#
# Also builds the liveness engine (pad/antispoof_mn3.<prec>.engine) when
# pad/upstream/anti-spoof-mn3.onnx is present -- ORT cannot run it on Jetson (log 0353).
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

# Liveness (log 0353): ORT 1.19.2 aborts on these weights on Jetson, so the anti-spoof model
# is served through TRT like the pair above. Optional: without it `analyze` simply omits `pad`.
PAD_ONNX=pad/upstream/anti-spoof-mn3.onnx
# Where the built liveness engine lands. pad/ inside a release holds the ONNX sources and is
# deleted when that release is pruned, so under the release layout the engine belongs in the
# shared tree. The installer passes PAD_ENGINE_DIR; a plain checkout leaves it unset and the
# engine sits next to its sources as before. app.py resolves the same place via data_home().
PAD_ENGINE_DIR="${PAD_ENGINE_DIR:-pad}"
mkdir -p "$PAD_ENGINE_DIR"
if [ -f "$PAD_ONNX" ]; then
  "$TRTEXEC" --onnx="$PAD_ONNX" --saveEngine="$PAD_ENGINE_DIR/antispoof_mn3.$PRECISION.engine" $FLAG \
    --workspace=1024 > "$PAD_ENGINE_DIR/antispoof_mn3.$PRECISION.log" 2>&1
  grep -e "mean:" -e "GPU Compute" "$PAD_ENGINE_DIR/antispoof_mn3.$PRECISION.log" | tail -2 | sed "s/^/pad: /"
  echo "pad -> $PAD_ENGINE_DIR/antispoof_mn3.$PRECISION.engine"
else
  echo "note: $PAD_ONNX missing; liveness engine skipped"
fi

# Second liveness model (log 0411): facenox MiniFASNetV2-SE, fused with MN3 by min(). fp32 on purpose:
# it is tiny, and it is the precision it was checked in. Optional like the first one.
FX_ONNX=pad/upstream/facenox-minifasnetv2se.onnx
if [ -f "$FX_ONNX" ]; then
  "$TRTEXEC" --onnx="$FX_ONNX" --saveEngine="$PAD_ENGINE_DIR/antispoof_fx.fp32.engine" \
    --workspace=1024 > "$PAD_ENGINE_DIR/antispoof_fx.fp32.log" 2>&1
  echo "pad2 -> $PAD_ENGINE_DIR/antispoof_fx.fp32.engine"
fi

# What these engines are bound to. An engine is only valid on the same GPU and the same
# TensorRT build, so the appliance records both and the installer refuses a mismatch.
{
  echo "board=$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || echo unknown)"
  echo "l4t=$(sed -n 's/^# R\([0-9]*\) .*REVISION: \([0-9.]*\).*/R\1.\2/p' /etc/nv_tegra_release 2>/dev/null | head -1)"
  echo "tensorrt=$(python3 -c 'import tensorrt;print(tensorrt.__version__)' 2>/dev/null || dpkg-query -W -f='${Version}' tensorrt-libs 2>/dev/null || echo unknown)"
  echo "precision=$PRECISION"
  echo "built=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > engines/BUILD-INFO.txt
