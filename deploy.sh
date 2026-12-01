#!/usr/bin/env bash
# Copy the service + the static ONNX pair to the Jetson and (re)build its venv. Run on the PC:
#   ./deploy.sh jetson-nx            # ssh alias from ~/.ssh/config
# Then on the box:  cd ~/face-recognition-app && ./run.sh   (HOST=0.0.0.0 to reach it from the PC)
set -euo pipefail
HOST="${1:?usage: ./deploy.sh <ssh-host>}"
cd "$(dirname "$0")"
MODELS="${FRA_MODELS:-${YUZ_MODELS:-./models}}"
[ -f "$MODELS/retinaface_mnet_v2.static.onnx" ] || { echo "missing static ONNX in $MODELS (run: python3 scripts/export_models.py)"; exit 1; }
rsync -av --delete --exclude __pycache__ --exclude .venv --exclude models --exclude sources.json --exclude client --exclude images --exclude engines --exclude engines_build.log --exclude 'ds/gst' --exclude 'ds/logs' --exclude 'test_api.py' --exclude 'test_facecore.py' \
  ./ "$HOST:~/face-recognition-app/"
rsync -av "$MODELS/" "$HOST:~/face-recognition-app/models/"
# the client page (symlinks resolved; the 210 MB WASM models stay home: the box runs the backend)
CLIENT_SRC="${FRA_CLIENT_SRC:-${YUZ_CLIENT_SRC:-./client}}"
if [ -f "$CLIENT_SRC/index.html" ]; then
  rsync -avL --delete --exclude models "$CLIENT_SRC/" "$HOST:~/face-recognition-app/client/"
else
  echo "note: client page not found at $CLIENT_SRC (API only)"
fi
ssh "$HOST" 'cd ~/face-recognition-app
  # a half-made venv (no pip) is removed and rebuilt
  if [ -d .venv ] && ! .venv/bin/python -m pip --version >/dev/null 2>&1; then rm -rf .venv; fi
  if [ ! -d .venv ]; then
    python3 -m venv --system-site-packages .venv || { rm -rf .venv; echo "NEED: sudo apt install -y python3.8-venv python3-pip   (then run ./deploy.sh again)"; exit 1; }
  fi
  .venv/bin/python -m pip install -q --upgrade pip && .venv/bin/python -m pip install -q -r requirements-jetson.txt
  .venv/bin/python -c "import cv2,numpy,onnxruntime,fastapi;print(\"deps ok\",cv2.__version__,numpy.__version__,onnxruntime.__version__,fastapi.__version__)"'
