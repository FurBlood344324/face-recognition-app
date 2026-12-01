#!/usr/bin/env bash
# install.sh -- run by the .run package as root on the target box.
#
#   sudo ./face-recognition-app-<ver>-aarch64.run
#
# Idempotent: a second run upgrades the code and leaves config.json, gallery.json, zone.json,
# sources.json, metrics/ and any engines already built alone.
set -euo pipefail

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
CONF_DIR="/etc/$APP"
SERVICE_USER="${SERVICE_USER:-${SUDO_USER:-root}}"
# the payload root: this script sits in <payload>/deploy/
SRC="$(cd "$(dirname "$0")/.." && pwd)"

say() { printf '  %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo"
[ -f "$SRC/.install-meta" ] || die "not an installer payload (missing .install-meta)"

# shellcheck disable=SC1091
. "$SRC/.install-meta"
say "installing $APP $VERSION ($ARCH) to $PREFIX as user $SERVICE_USER"

# ---------------------------------------------------------------- JetPack guard
ON_JETSON=0
if [ -f /etc/nv_tegra_release ]; then
  L4T="$(sed -n 's/^# R\([0-9]*\).*/\1/p' /etc/nv_tegra_release | head -1)"
  say "L4T R${L4T:-?} detected"
  [ "${L4T:-0}" -ge 35 ] || die "JetPack 5 / L4T R35 or newer required (this is R$L4T)"
  ON_JETSON=1
else
  say "no /etc/nv_tegra_release: not a Jetson -- the CPU (onnx) runner is the only option"
fi

# ---------------------------------------------------------------- python + deps
for cmd in python3 rsync; do command -v "$cmd" >/dev/null || die "$cmd missing (apt install $cmd)"; done
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 8) else 1)' \
  || die "python3 >= 3.8 required"
command -v python3.8 >/dev/null || say "note: python3.8 absent; using $(python3 -V 2>&1)"
python3 -c 'import venv' 2>/dev/null || die "python3-venv missing (apt install python3.8-venv)"

# ---------------------------------------------------------------- files
mkdir -p "$PREFIX"
# the code: replaced on every install, user data never lives here
rsync -a --delete --exclude metrics --exclude engines --exclude '*.engine' \
      --exclude sources.json --exclude gallery.json --exclude zone.json \
      "$SRC/app/" "$PREFIX/"
mkdir -p "$PREFIX/metrics" "$PREFIX/engines"
cp -a "$SRC/models/." "$PREFIX/models/" 2>/dev/null || true
chown -R "$SERVICE_USER:$SERVICE_USER" "$PREFIX"

# ---------------------------------------------------------------- config
mkdir -p "$CONF_DIR"
if [ -f "$CONF_DIR/config.json" ]; then
  say "keeping existing $CONF_DIR/config.json"
else
  install -m 0644 "$SRC/deploy/config.example.json" "$CONF_DIR/config.json"
  # point every path at the install prefix
  python3 - "$CONF_DIR/config.json" "$PREFIX" <<'PY'
import json, sys
path, prefix = sys.argv[1], sys.argv[2]
with open(path) as fh:
    data = json.load(fh)
data.setdefault("paths", {})
for key, leaf in (("models", "models"), ("engines", "engines"), ("client", "client"),
                  ("metrics_dir", "metrics"), ("gallery", "gallery.json"),
                  ("zone", "zone.json"), ("sources", "sources.json")):
    data["paths"][key] = "%s/%s" % (prefix, leaf)
with open(path, "w") as fh:
    json.dump(data, fh, indent=2)
PY
  say "wrote $CONF_DIR/config.json"
fi
# a fresh config on a non-Jetson box must not point at TensorRT
if [ "$ON_JETSON" = 0 ]; then
  python3 - "$CONF_DIR/config.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path) as fh:
    data = json.load(fh)
if data.get("service", {}).get("runner") == "tensorrt":
    data.setdefault("service", {})["runner"] = "onnx-cpu"
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
    print("  runner: tensorrt -> onnx-cpu (no Jetson detected)")
PY
fi
chmod 0644 "$CONF_DIR/config.json"

# secrets stay user-owned and 0600; created empty so the service starts and the page says what is missing
for f in sources.json; do
  if [ ! -f "$PREFIX/$f" ]; then
    printf '{}\n' > "$PREFIX/$f"
    say "created empty $PREFIX/$f (add your cameras there, then chmod 600)"
  fi
  chown "$SERVICE_USER:$SERVICE_USER" "$PREFIX/$f"
  chmod 600 "$PREFIX/$f"
done

# ---------------------------------------------------------------- venv
if [ ! -d "$PREFIX/.venv" ]; then
  say "creating venv (system site packages: OpenCV/numpy/TensorRT come from JetPack)"
  runuser -u "$SERVICE_USER" -- python3 -m venv --system-site-packages "$PREFIX/.venv"
fi
runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install -q --upgrade pip
runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install -q -r "$PREFIX/requirements-jetson.txt"
say "deps: $(runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -c 'import cv2,numpy,onnxruntime,fastapi;print("ok",cv2.__version__,fastapi.__version__)' 2>&1 | tail -1)"

# ---------------------------------------------------------------- engines
if ls "$PREFIX"/engines/*.engine >/dev/null 2>&1; then
  say "engines present: $(ls "$PREFIX"/engines/*.engine | xargs -n1 basename | tr '\n' ' ')"
else
  say "no engines yet: the service's ExecStartPre will build them once (~14 min on an NX)"
fi

# ---------------------------------------------------------------- systemd
UNIT="/etc/systemd/system/$APP.service"
install -m 0644 "$SRC/deploy/$APP.service" "$UNIT"
sed -i "s|@PREFIX@|$PREFIX|g; s|@USER@|$SERVICE_USER|g; s|@CONF_DIR@|$CONF_DIR|g" "$UNIT"
systemctl daemon-reload
systemctl enable "$APP.service"
systemctl restart "$APP.service" || say "service failed to start: journalctl -u $APP -n 50"

sleep 3
if systemctl is-active --quiet "$APP.service"; then
  PORT="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["service"]["port"])' "$CONF_DIR/config.json" 2>/dev/null || echo 8765)"
  say "running: systemctl status $APP   |   http://<box>:${PORT}/v1/health"
  say "page:    http://<box>:${PORT}/"
else
  say "not active yet: journalctl -u $APP -n 80 --no-pager"
fi

say "done."
