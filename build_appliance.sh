#!/usr/bin/env bash
# build_appliance.sh -- turn this checkout into a self-contained .run installer.
#
#   ./build_appliance.sh                     # build out/face-recognition-app-<ver>-aarch64.run
#   ./build_appliance.sh --with-engines      # bundle the TensorRT engines built on THIS box
#                                            # (only valid for a box with the same GPU + TRT version)
#
# What the installer does on the target box (all of it with `sudo`):
#   1. copy app/ + models/ to /opt/face-recognition-app
#   2. create the venv with the system Python (--system-site-packages: OpenCV/numpy/TensorRT
#      come from JetPack, never from pip)
#   3. write /etc/face-recognition-app/config.json from config.example.json (only if absent)
#   4. install the systemd unit, enable it, start it
#   5. if engines/ is empty: build the TensorRT engines once (ExecStartPre; ~14 min on an NX)
#
# The build side needs: bash, tar, gzip, and makeself (auto-downloaded into .tools/ when absent).
# The target side needs: JetPack 5.x (L4T R35), python3.8-venv, rsync.
set -euo pipefail
cd "$(dirname "$0")"

APP="face-recognition-app"
HERE="$(pwd)"
VERSION="$(git describe --tags --always --dirty 2>/dev/null || echo 0.0.0)"
# the payload is pure Python + ONNX, so a build on a PC can target a Jetson;
# set ARCH=aarch64 when cross-building, the installer names the file after it
ARCH="${ARCH:-$(uname -m)}"
OUT_DIR="${OUT_DIR:-./out}"
WITH_ENGINES=0
[ "${1:-}" = "--with-engines" ] && WITH_ENGINES=1

MODELS_DIR="${FRA_MODELS:-${YUZ_MODELS:-./models}}"
for m in retinaface_mnet_v2.static.onnx arcface_mnet.static.onnx; do
  [ -f "$MODELS_DIR/$m" ] || { echo "missing $MODELS_DIR/$m (run: python3 scripts/export_models.py)"; exit 1; }
done
if [ "$WITH_ENGINES" = 1 ] && [ ! -d engines ]; then
  echo "--with-engines given but ./engines is empty; build them first (./build_engines.sh)"; exit 1
fi

# ---------------------------------------------------------------- staging tree
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
PKG="$STAGE/$APP"
mkdir -p "$PKG"/{app,deploy,models,engines}

echo "staging $APP $VERSION ($ARCH)"
rsync -a --exclude __pycache__ --exclude .venv --exclude metrics --exclude engines \
      --exclude '*.engine' --exclude 'sources.json' --exclude 'gallery.json' --exclude 'zone.json' \
      --exclude images --exclude .git --exclude out --exclude .tools \
      --exclude build_appliance.sh --exclude deploy.sh --exclude 'test_*.py' --exclude bench.py \
      ./ "$PKG/app/"
rm -rf "$PKG/app/tests" 2>/dev/null || true
cp -a "$MODELS_DIR"/*.onnx "$PKG/models/"
if [ "$WITH_ENGINES" = 1 ]; then
  cp -a engines/*.engine "$PKG/engines/" 2>/dev/null || true
fi
cp deploy/install.sh deploy/uninstall.sh deploy/migrate-existing.sh \
   deploy/face-recognition-app.service "$PKG/deploy/" 2>/dev/null || true
cp config.example.json "$PKG/deploy/config.example.json"
cp LICENSE README.md requirements-jetson.txt "$PKG/"
printf '%s\n' "$VERSION" > "$PKG/VERSION"

cat > "$PKG/.install-meta" <<META
APP=$APP
VERSION=$VERSION
ARCH=$ARCH
ENGINES_BUNDLED=$WITH_ENGINES
META

# ---------------------------------------------------------------- makeself
MAKESELF="$(command -v makeself.sh || command -v makeself || true)"
if [ -z "$MAKESELF" ]; then
  TOOLS="$HERE/.tools"
  MAKESELF="$TOOLS/makeself.sh"
  if [ ! -x "$MAKESELF" ] || [ ! -f "$TOOLS/makeself-header.sh" ]; then
    mkdir -p "$TOOLS"
    echo "fetching makeself into .tools/ (script + header, it needs both)"
    curl -fsSL -o "$TOOLS/makeself.sh" \
      https://raw.githubusercontent.com/megastep/makeself/master/makeself.sh
    curl -fsSL -o "$TOOLS/makeself-header.sh" \
      https://raw.githubusercontent.com/megastep/makeself/master/makeself-header.sh
    chmod +x "$MAKESELF"
  fi
fi

mkdir -p "$OUT_DIR"
TARGET="$OUT_DIR/${APP}-${VERSION}-${ARCH}.run"
"$MAKESELF" --notemp --sha256 --nox11 --gzip "$PKG" "$TARGET" \
  "$APP $VERSION installer" "./deploy/install.sh"

echo
echo "built: $TARGET"
ls -lh "$TARGET" | awk '{print "size:  " $5}'
echo "install on the box:  sudo ./$(basename "$TARGET")"
