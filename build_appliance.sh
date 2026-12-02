#!/usr/bin/env bash
# build_appliance.sh -- turn this checkout into a self-contained .run installer.
#
#   ./build_appliance.sh                     # build out/face-recognition-app-<ver>-aarch64.run
#   ./build_appliance.sh --with-engines      # bundle the TensorRT engines built on THIS box
#                                            # (only valid for a box with the same GPU + TRT version)
#
# What the installer (deploy/install.sh) does on the target box, all of it with `sudo`:
#   1. lay the code out under <prefix>/releases/<version>/ and point `current` at it
#   2. create the venv with the system Python (--system-site-packages: OpenCV/numpy/TensorRT
#      come from JetPack, never from pip); with --with-wheels pip needs no network at all
#   3. write /etc/face-recognition-app/config.json, then re-pin its `paths` block every run
#   4. if no engine is present: build the TensorRT ones now from this box's own ONNX sources
#      (~14 min on an NX). These are bound to the board and the TensorRT build, so they are
#      never shipped unless --with-engines matched BUILD-INFO.txt on the target.
#      The unit's ExecStartPre only *checks* the engine exists -- a 14-minute ExecStartPre
#      made `systemctl restart` hang, so the build is an install step, not a start step.
#   5. install the systemd unit, enable it, start it, and prove /v1/health answers
#
# This script is the recipe; it runs on an ordinary machine (aarch64 payload, so ARCH=aarch64
# cross-builds from x86). There is no CI job that produces a .run.
#
# It refuses to build on a commit that carries no tag: a .run is a release artefact, and one
# named after a bare commit cannot be identified later. Cut releases with ./release.sh <tag>.
#
# The build side needs: bash, tar, gzip, and makeself (auto-downloaded into .tools/ when absent).
# The target side needs: JetPack 5.x (L4T R35) and python3.8-venv. rsync is optional (tar
# fallback). With --with-wheels the install needs no network; without it, pip does.
set -euo pipefail
cd "$(dirname "$0")"

APP="face-recognition-app"
HERE="$(pwd)"
# A .run is only ever built for a release, so the version in its name is the tag itself.
# `git describe` would give v0.1.0-3-gabc1234 or a bare commit hash for an untagged tree, and
# those artefacts are unnameable later: nobody can tell what they contain or reproduce them.
VERSION="$(git describe --tags --exact-match 2>/dev/null || true)"
if [ -z "$VERSION" ]; then
  cat >&2 <<'MSG'
error: this build is not on a tag, so the artefact would have no release name.

  A .run is a release artefact, not a build output: the version in its filename is what a box
  reports in BUILD-INFO and what an operator quotes in a bug report. Refusing to produce one
  that says "0c36d83" instead.

  To cut a release:   ./release.sh v0.1.0
  To just check the build:  ./release.sh v0.1.0-next --dry-run   (tags nothing, publishes nothing)
MSG
  exit 2
fi
GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
GIT_DIRTY=no
case "$(git describe --tags --always --dirty 2>/dev/null || true)" in
  *-dirty) GIT_DIRTY=yes ;;
esac
GIT_TAG="$(git describe --tags --exact-match 2>/dev/null || echo none)"
# the payload is pure Python + ONNX, so a build on a PC can target a Jetson;
# set ARCH=aarch64 when cross-building, the installer names the file after it
ARCH="${ARCH:-$(uname -m)}"
OUT_DIR="${OUT_DIR:-./out}"
WITH_ENGINES=0
WITH_WHEELS=0
for arg in "$@"; do
  case "$arg" in
    --with-engines) WITH_ENGINES=1 ;;
    --with-wheels)  WITH_WHEELS=1 ;;   # bundle the aarch64 cp38 wheels: pip then needs no network
    --offline)      WITH_WHEELS=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

# makeself is pinned to a release tag, not to master (see the fetch below).
MAKESELF_REF="${MAKESELF_REF:-release-2.7.1}"

MODELS_DIR="${FRA_MODELS:-${YUZ_MODELS:-./models}}"
# The wide detector is not optional in practice: config.example.json sets det_wide=true, so a
# package without it starts and then analyses every frame with the square detector -- a silent
# accuracy loss rather than a visible failure. Require it.
for m in retinaface_mnet_v2.static.onnx arcface_mnet.static.onnx retinaface_mnet_v2_640x384.static.onnx; do
  [ -f "$MODELS_DIR/$m" ] || {
    echo "missing $MODELS_DIR/$m" >&2
    echo "the models are not in the repo; produce them once on a PC with network:" >&2
    echo "    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    echo "    .venv/bin/python scripts/export_models.py --wide      # see docs/models.md" >&2
    exit 1
  }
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
      --exclude build_appliance.sh --exclude deploy.sh --exclude tests --exclude bench.py \
      ./ "$PKG/app/"
rm -rf "$PKG/app/tests" 2>/dev/null || true
cp -a "$MODELS_DIR"/*.onnx "$PKG/models/"
if [ "$WITH_ENGINES" = 1 ]; then
  # engines/ (with BUILD-INFO.txt, written by build_engines.sh) plus the liveness engine, which
  # lives in pad/; install.sh compares BUILD-INFO.txt against the target before using any of it
  cp -a engines/*.engine engines/BUILD-INFO.txt "$PKG/engines/" 2>/dev/null || true
  install -d -m 0755 "$PKG/pad"
  cp -a pad/*.engine "$PKG/pad/" 2>/dev/null || true
fi
# every operator-facing script travels with the package: install, upgrade (rollback), data
# restore, the one-time migration from an old checkout, and removal
cp deploy/install.sh deploy/uninstall.sh deploy/migrate-existing.sh deploy/rollback.sh \
   deploy/restore.sh deploy/face-recognition-app.service "$PKG/deploy/" 2>/dev/null || true
cp config.example.json "$PKG/deploy/config.example.json"
cp LICENSE README.md requirements-jetson.txt "$PKG/"

# Optional: carry the Python wheels so the install needs no network at all. They are built for
# aarch64 + cp38 because that is what JetPack 5 ships; on any other target they are ignored and
# pip goes to the index instead (see install.sh).
if [ "$WITH_WHEELS" = 1 ]; then
  mkdir -p "$PKG/wheels"
  # pip itself travels too (a JetPack venv ships pip 20, which cannot read the manylinux_2_28
  # tag on the onnxruntime wheel), and exceptiongroup is a py<3.11 conditional that pip
  # download does not resolve for a foreign interpreter unless it is named explicitly.
  echo "downloading aarch64 / cp38 wheels for requirements-jetson.txt (+ pip, exceptiongroup)"
  if python3 -m pip download -q --only-binary=:all: \
      --platform manylinux2014_aarch64 --platform manylinux_2_27_aarch64 \
      --platform manylinux_2_28_aarch64 \
      --python-version 38 --implementation cp --abi cp38 \
      -r requirements-jetson.txt \
      "pip" "exceptiongroup" -d "$PKG/wheels"; then
    echo "wheels: $(ls "$PKG/wheels"/*.whl | wc -l) files, $(du -sh "$PKG/wheels" | cut -f1)"
  else
    echo "wheel download FAILED (no network?) -- the package will need pip at install time" >&2
    rmdir "$PKG/wheels" 2>/dev/null || true
  fi
fi

printf '%s\n' "$VERSION" > "$PKG/VERSION"
# Provenance travels inside the package: without it a box can only say which string was in the
# filename, not which source tree and which toolchain produced the artefact it is running.
cat > "$PKG/BUILD-INFO" <<INFO
version=$VERSION
commit=$GIT_COMMIT
tag=$GIT_TAG
dirty=$GIT_DIRTY
built_by=build_appliance.sh
built_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
host=$(uname -srm)
python=$(python3 -V 2>&1 | awk '{print $2}')
makeself=$MAKESELF_REF
wheels=$([ "$WITH_WHEELS" = 1 ] && echo yes || echo no)
engines=$([ "$WITH_ENGINES" = 1 ] && echo yes || echo no)
INFO

cat > "$PKG/.install-meta" <<META
APP=$APP
VERSION=$VERSION
ARCH=$ARCH
ENGINES_BUNDLED=$WITH_ENGINES
WHEELS=$WITH_WHEELS
META

# ---------------------------------------------------------------- makeself
MAKESELF="$(command -v makeself.sh || command -v makeself || true)"
if [ -z "$MAKESELF" ]; then
  TOOLS="$HERE/.tools"
  MAKESELF="$TOOLS/makeself.sh"
  if [ ! -x "$MAKESELF" ] || [ ! -f "$TOOLS/makeself-header.sh" ]; then
    mkdir -p "$TOOLS"
    echo "fetching makeself $MAKESELF_REF into .tools/ (script + header, it needs both)"
    # Pinned to a release, not master: an artefact built today must be reproducible tomorrow,
    # and master can change the self-extractor between one build and the next.
    curl -fsSL -o "$TOOLS/makeself.sh" \
      "https://raw.githubusercontent.com/megastep/makeself/$MAKESELF_REF/makeself.sh"
    curl -fsSL -o "$TOOLS/makeself-header.sh" \
      "https://raw.githubusercontent.com/megastep/makeself/$MAKESELF_REF/makeself-header.sh"
    chmod +x "$MAKESELF"
  fi
fi

mkdir -p "$OUT_DIR"
TARGET="$OUT_DIR/${APP}-${VERSION}-${ARCH}.run"
# No --notemp: makeself then extracts into $TMPDIR under umask 077 and removes the tree when the
# install finishes. With --notemp it extracts into the caller's $PWD instead, which left a
# root-only 350 MB tree in the operator's home after every attempt -- and, because the tree is
# root-only, the unprivileged pip step could not read the bundled wheels out of it.
"$MAKESELF" --sha256 --nox11 --gzip "$PKG" "$TARGET" \
  "$APP $VERSION installer" "./deploy/install.sh"

echo
echo "built: $TARGET"
ls -lh "$TARGET" | awk '{print "size:  " $5}'
echo "install on the box:  sudo ./$(basename "$TARGET")"
