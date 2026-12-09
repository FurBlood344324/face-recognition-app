#!/usr/bin/env bash
# install.sh -- run by the .run package as root on the target box.
#
#   sudo ./face-recognition-app-<ver>-aarch64.run
#
# Designed for a box with NOTHING on it: no config, no engines, no gallery, no sources file,
# no venv, no service. Every one of those is created or built here, and the result is a
# running service that answers /v1/health with an empty gallery and an empty camera list --
# the operator then adds cameras (sources.json) and enrols people from the page.
#
# Idempotent: a second run upgrades the code and touches nothing else -- config.json,
# gallery.json, zone.json, sources.json, metrics/ and any engines already built are left alone.
set -euo pipefail

# makeself extracts the payload with umask 077. Inheriting that here made every directory this
# script creates root-only (0700): /etc/face-recognition-app became unreadable to the service
# user, the service silently fell back to env defaults, and metrics/ + engines/ were unusable.
umask 022

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
CONF_DIR="/etc/$APP"
SERVICE_USER="${SERVICE_USER:-${SUDO_USER:-root}}"
UNIT="/etc/systemd/system/$APP.service"
# the payload root: this script sits in <payload>/deploy/
SRC="$(cd "$(dirname "$0")/.." && pwd)"

say() { printf '  %s\n' "$*"; }
warn() { printf '  ! %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

[ "$(id -u)" = 0 ] || die "run with sudo"
[ -f "$SRC/.install-meta" ] || die "not an installer payload (missing .install-meta)"
# shellcheck disable=SC1091
. "$SRC/.install-meta"
[ "$SERVICE_USER" != root ] || warn "SUDO_USER is unset: the service will run as root"

say "installing $APP $VERSION ($ARCH)"
say "prefix $PREFIX · config $CONF_DIR · user $SERVICE_USER"

# ---------------------------------------------------------------- 1. platform
step "platform"
ON_JETSON=0
if [ -f /etc/nv_tegra_release ]; then
  L4T="$(sed -n 's/^# R\([0-9]*\).*/\1/p' /etc/nv_tegra_release | head -1)"
  say "Jetson L4T R${L4T:-?}"
  [ "${L4T:-0}" -ge 35 ] || die "JetPack 5 / L4T R35 or newer required (this is R$L4T)"
  ON_JETSON=1
else
  say "not a Jetson (no /etc/nv_tegra_release): the CPU runner will be configured"
fi

command -v python3 >/dev/null || die "python3 is missing -- apt install python3"
python3 -c 'import sys; sys.exit(0 if sys.version_info[:2] >= (3, 8) else 1)' \
  || die "python3 >= 3.8 required (this is $(python3 -V 2>&1))"
if ! python3 -c 'import venv' 2>/dev/null; then
  say "python3-venv is missing: installing it (this is the only package the installer adds)"
  (apt-get update -qq && apt-get install -y -qq python3-venv) >/dev/null 2>&1 || true
  python3 -c 'import venv' 2>/dev/null || die "python3-venv could not be installed -- apt install python3.8-venv"
fi
# rsync is nice to have, not required: the file step falls back to tar
if ! command -v rsync >/dev/null; then
  say "rsync is missing (the file step will use tar instead)"
fi
say "python3 $(python3 -V 2>&1 | cut -d' ' -f2)"

# ---------------------------------------------------------------- 2. free the port
step "service port"
# the port comes from the config this box already uses; the payload example is the fallback
PORT="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("service",{}).get("port",8765))' \
        "$CONF_DIR/config.json" 2>/dev/null || echo 8765)"
if [ ! -f "$CONF_DIR/config.json" ]; then
  PORT="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("service",{}).get("port",8765))' \
          "$SRC/deploy/config.example.json" 2>/dev/null || echo 8765)"
fi
for unit in "$APP.service"; do
  if [ -f "/etc/systemd/system/$unit" ]; then
    if systemctl is-active --quiet "$unit" 2>/dev/null; then
      say "stopping the installed $unit"
      systemctl stop "$unit"
    fi
  fi
done
# an earlier login-session unit of the same app holds the port and blocks the system unit
USER_UNIT="$HOME/.config/systemd/user/$APP.service"
[ -f "/home/$SERVICE_USER/.config/systemd/user/$APP.service" ] && \
  USER_UNIT="/home/$SERVICE_USER/.config/systemd/user/$APP.service"
if [ -f "$USER_UNIT" ]; then
  UID_OF="$(id -u "$SERVICE_USER")"
  say "removing the login-session unit $(echo "$USER_UNIT" | sed "s|/home/$SERVICE_USER|~|") (the system unit replaces it)"
  runuser -u "$SERVICE_USER" -- env XDG_RUNTIME_DIR="/run/user/$UID_OF" \
      DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$UID_OF/bus" \
      systemctl --user disable --now "$APP.service" >/dev/null 2>&1 || true
  rm -f "$USER_UNIT" "/home/$SERVICE_USER/.config/systemd/user/default.target.wants/$APP.service"
  runuser -u "$SERVICE_USER" -- env XDG_RUNTIME_DIR="/run/user/$UID_OF" \
      DBUS_SESSION_BUS_ADDRESS="unix:path=/run/user/$UID_OF/bus" \
      systemctl --user daemon-reload >/dev/null 2>&1 || true
fi
# anything else still listening on the port is not ours to kill: name it and stop here
if python3 -c "import socket,sys; s=socket.socket(); s.settimeout(1); sys.exit(0 if s.connect_ex(('127.0.0.1', $PORT)) == 0 else 1)"; then
  die "port $PORT is still in use by something that is not $APP -- stop it and run this again"
else
  say "port $PORT free"
fi

# ---------------------------------------------------------------- 3. program files
step "files"
install -d -m 0755 "$PREFIX"

# Releases live side by side and a symlink says which one runs:
#   $PREFIX/releases/<version>/   one complete copy of the code
#   $PREFIX/current -> releases/<version>
# This is what makes a rollback possible: the tree it replaced is still on disk, so going back
# is one symlink swap and a restart -- no reinstall, no rebuild, and no identity data touched.
# The unit's WorkingDirectory is $PREFIX/current, so the swap is atomic from its point of view.
RELEASES="$PREFIX/releases"
install -d -m 0755 "$RELEASES"
NEW="$RELEASES/$VERSION"
rm -rf "$NEW"
install -d -m 0755 "$NEW"
# the code only: user data lives next to releases/, never inside one
if command -v rsync >/dev/null; then
  rsync -a --exclude metrics --exclude engines --exclude '*.engine' \
        --exclude sources.json --exclude gallery.json --exclude zone.json \
        "$SRC/app/" "$NEW/"
else
  ( cd "$SRC/app" && tar -cf - \
      --exclude=metrics --exclude=engines --exclude='*.engine' \
      --exclude=sources.json --exclude=gallery.json --exclude=zone.json . ) \
    | ( cd "$NEW" && tar -xf - )
fi
# Whatever is per box is shared by every release through a symlink: the venv (built against
# this box's Python and JetPack packages), models (identical between releases, and large),
# engines and pad (bound to this board), and metrics (the running log).
SHARED=".venv models engines metrics"
for leaf in $SHARED; do
  if [ ! -e "$NEW/$leaf" ]; then ln -sfn "../../$leaf" "$NEW/$leaf"; fi
done
# pad/ is the one leaf that is BOTH code and data: the release carries the ONNX sources
# (pad/upstream/*.onnx, used when an engine has to be built) and the build writes the resulting
# engine next to them. So it cannot be a plain symlink -- that hides the ONNX files -- and it
# cannot stay per release either, because pruning deletes old releases and would take the
# liveness engine with it. Keep the release copy for the sources and point the engine path at
# the shared tree, which is where build_engines.sh is told to write (see PAD_ENGINE_DIR below).
install -d -m 0755 "$PREFIX/metrics" "$PREFIX/engines" "$PREFIX/pad" "$PREFIX/models"
# Rescue a liveness engine that an earlier install left inside its own release directory: this
# release is about to be pruned, and with the engine gone the door keeps working while liveness
# quietly turns itself off -- the worst possible failure for a security product.
if ! ls "$PREFIX/pad/"*.engine >/dev/null 2>&1; then
  for old in "$RELEASES"/*/pad; do
    [ -d "$old" ] || continue
    if ls "$old"/*.engine >/dev/null 2>&1; then
      cp -a "$old"/*.engine "$PREFIX/pad/" 2>/dev/null || true
      say "carried the liveness engine out of $(basename "$(dirname "$old")") before pruning it"
      break
    fi
  done
fi
if ls "$NEW/pad/"*.engine >/dev/null 2>&1; then
  cp -a "$NEW/pad/"*.engine "$PREFIX/pad/" 2>/dev/null || true
fi
if [ -d "$SRC/models" ]; then cp -a "$SRC/models/." "$PREFIX/models/"; fi

# cut over. The tree being replaced is remembered as `previous`, so rollback never guesses.
if [ -L "$PREFIX/current" ]; then
  OLD_TARGET="$(readlink "$PREFIX/current")"
  if [ -n "$OLD_TARGET" ] && [ "$OLD_TARGET" != "releases/$VERSION" ]; then
    ln -sfn "$OLD_TARGET" "$PREFIX/previous"
    say "previous release: $OLD_TARGET"
  fi
fi
ln -sfn "releases/$VERSION" "$PREFIX/current"

# one-time migration from the flat layout (code directly in $PREFIX): drop the old code copies.
# A name that the release also carries, and that is not shared per box, can only be the old copy.
STALE=""
for entry in "$PREFIX"/*; do
  [ -e "$entry" ] || continue
  name="$(basename "$entry")"
  case "$name" in
    releases|current|previous|models|engines|pad|metrics|.venv|VERSION|BUILD-INFO|config.json) continue ;;
    gallery.json|sources.json|zone.json) continue ;;
  esac
  # only remove when the new release has its own copy of that name
  if [ -e "$NEW/$name" ]; then
    rm -rf "$entry"
    STALE="$STALE $name"
  fi
done
[ -n "$STALE" ] && say "removed the old flat-layout code:$(printf '%s' "$STALE" | cut -c1-90)"
# prune: the running release and the one it replaced stay, everything older goes
for dir in "$RELEASES"/*; do
  [ -d "$dir" ] || continue
  [ "$(basename "$dir")" = "$VERSION" ] && continue
  [ "$(readlink -f "$dir")" = "$(readlink -f "$PREFIX/previous" 2>/dev/null)" ] && continue
  rm -rf "$dir"
done

chown -R "$SERVICE_USER:$SERVICE_USER" "$PREFIX"
# which release is on this box: without it a box cannot answer "what is running here"
printf '%s\n' "$VERSION" > "$PREFIX/VERSION"
# Carry the build provenance next to VERSION: "which sürüm runs here" and "which source built
# it" are different questions, and only the first one is answerable from VERSION alone.
if [ -f "$SRC/BUILD-INFO" ]; then
  install -m 0644 "$SRC/BUILD-INFO" "$PREFIX/BUILD-INFO"
fi
say "code in releases/$VERSION, current -> releases/$VERSION"
if [ -L "$PREFIX/previous" ]; then
  say "rollback would return to $(readlink "$PREFIX/previous")"
fi

# ---------------------------------------------------------------- 4. config
step "config"
# 0755: the service runs as SERVICE_USER and reads config.json through this directory
install -d -m 0755 "$CONF_DIR"
EXISTING_CONF=0
[ -f "$CONF_DIR/config.json" ] && EXISTING_CONF=1
[ "$EXISTING_CONF" = 1 ] || install -m 0644 "$SRC/deploy/config.example.json" "$CONF_DIR/config.json"
# Two different jobs, so two different rules:
#
#   * the `paths` block is not a preference, it is this layout. It is rewritten on every run --
#     an upgrade that keeps a stale client path, or a path into a release that was just pruned,
#     breaks the box in a way no operator can see. client/ is code and lives in the release.
#   * everything else in the file belongs to the operator and is only filled in when absent.
python3 - "$CONF_DIR/config.json" "$PREFIX" "$ON_JETSON" <<'PYCONF'
import json, sys
path, prefix, on_jetson = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
with open(path) as fh:
    data = json.load(fh)
paths = data.setdefault("paths", {})
for key, leaf in (("client", "current/client"), ("models", "models"), ("engines", "engines"),
                  ("metrics_dir", "metrics"), ("gallery", "gallery.json"),
                  ("zone", "zone.json"), ("sources", "sources.json")):
    paths[key] = "%s/%s" % (prefix, leaf)
if not on_jetson:
    data.setdefault("service", {})["runner"] = "onnx-cpu"
    data["service"]["precision"] = "fp32"
with open(path, "w") as fh:
    json.dump(data, fh, indent=2)
    fh.write("\n")
print("  runner: %s" % data["service"].get("runner"))
PYCONF
chmod 0644 "$CONF_DIR/config.json"
if [ "$EXISTING_CONF" = 1 ]; then
  say "kept the existing config.json (paths re-pinned to this layout)"
else
  say "wrote $CONF_DIR/config.json"
fi

# ---------------------------------------------------------------- 5. operator data
step "operator data"
# created empty on a fresh box so the service starts and the page can say what is missing.
# Its content (camera credentials) is the operator's to fill in; 0600, never world-readable.
if [ ! -f "$PREFIX/sources.json" ]; then
  printf '{}\n' > "$PREFIX/sources.json"
  say "created an empty sources.json -- add your cameras there, then chmod 600"
fi
chown "$SERVICE_USER:$SERVICE_USER" "$PREFIX/sources.json"
chmod 0600 "$PREFIX/sources.json"
[ -f "$PREFIX/gallery.json" ] && chmod 0600 "$PREFIX/gallery.json"
# an empty gallery is a valid start: the page shows "0 identities" and enrols from scratch

# ---------------------------------------------------------------- 6. venv
step "python environment"
if [ ! -x "$PREFIX/.venv/bin/python" ]; then
  say "creating the venv (system site packages: OpenCV/numpy/TensorRT come from JetPack)"
  runuser -u "$SERVICE_USER" -- python3 -m venv --system-site-packages "$PREFIX/.venv"
fi
# Wheels can travel inside the package (built with --with-wheels), which makes this step work
# with no network at all. They target aarch64 + cp38 (what JetPack 5 ships); on any other
# interpreter they are skipped and pip goes to the index.
WHEELS=""
if [ -d "$SRC/wheels" ] && ls "$SRC/wheels"/*.whl >/dev/null 2>&1; then
  if [ "$(uname -m)" = aarch64 ] && python3 -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,8) else 1)'; then
    # The payload is extracted by makeself with umask 077, so it can be root-only; pip runs as
    # SERVICE_USER and would then see an empty --find-links and fall through to the index. Copy
    # the wheels somewhere that user can actually read before handing the path to pip.
    WHEELS="$(mktemp -d /tmp/$APP-wheels.XXXXXX)"
    cp -a "$SRC/wheels/." "$WHEELS/"
    chmod -R a+rX "$WHEELS"
    say "installing from the bundled wheels (no network needed)"
  else
    warn "bundled wheels are aarch64/cp38 but this is $(uname -m) / $(python3 -V 2>&1 | cut -d" " -f2) -- using the package index instead"
  fi
fi
PIP_ARGS="-q --no-index --find-links $WHEELS"
[ -n "$WHEELS" ] || PIP_ARGS="-q"
# JetPack's venv ships pip 20, which cannot read the manylinux_2_28 tag on the onnxruntime
# wheel ("no matching distribution"). Upgrade pip from the bundle first, then install.
if [ -n "$WHEELS" ]; then
  runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install $PIP_ARGS \
    --upgrade pip >/dev/null 2>&1 || warn "pip could not be upgraded from the bundle"
else
  runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install -q --upgrade pip \
    >/dev/null 2>&1 || true
fi
# pip warns about the system's own sse-starlette/starlette pin; the imports below are the
# real check, so the resolver notice is not worth showing to an operator
if ! runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install $PIP_ARGS \
     -r "$PREFIX/current/requirements-jetson.txt" >/dev/null 2>&1; then
  # The index is NOT a universal fallback: requirements-jetson.txt pins onnxruntime==1.19.2,
  # and PyPI only publishes that for aarch64/cp38 up to 1.16.x. On a Jetson the bundled wheels
  # are the only way to satisfy it, so a failure here must be loud and specific rather than
  # silently retried against an index that cannot possibly work.
  warn "pip could not install from ${WHEELS:-the index}"
  if [ -n "$WHEELS" ]; then
    warn "onnxruntime==1.19.2 has no aarch64/cp38 wheel on PyPI (it tops out at 1.16.x), so the"
    warn "index cannot satisfy requirements-jetson.txt -- the bundled wheels are required"
    warn "rebuild the package on a machine with network: ./build_appliance.sh --with-wheels"
    runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install -q \
      -r "$PREFIX/current/requirements-jetson.txt" 2>&1 | tail -5 | sed 's/^/    /' || true
  else
    warn "rebuild the package with --with-wheels to make this install work offline"
    runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -m pip install -q \
      -r "$PREFIX/current/requirements-jetson.txt" 2>&1 | tail -5 | sed 's/^/    /' || true
  fi
fi
[ -n "$WHEELS" ] && rm -rf "$WHEELS"
SITE_OK="$(runuser -u "$SERVICE_USER" -- "$PREFIX/.venv/bin/python" -c \
  'import cv2,numpy,onnxruntime,fastapi;print("cv2",cv2.__version__,"fastapi",fastapi.__version__)' 2>&1 | tail -1)"
say "$SITE_OK"
case "$SITE_OK" in
  cv2*) ;;
  *) die "the venv cannot import cv2/numpy/onnxruntime/fastapi -- system packages missing? (see $SITE_OK)" ;;
esac

# ---------------------------------------------------------------- 7. engines
step "inference engines"
if [ "$ON_JETSON" = 1 ]; then
  # Engines can travel inside the package (--with-engines): an engine is only valid on the same
  # GPU and the same TensorRT build, so the payload's BUILD-INFO.txt is compared with this box
  # before they are used. On any mismatch they are dropped and the engines are built here, which
  # is always correct -- one extra step must never be able to install a wrong engine silently.
  BUNDLED_OK=0
  if ls "$SRC/engines/"*.engine >/dev/null 2>&1; then
    INFO="$SRC/engines/BUILD-INFO.txt"
    if [ ! -f "$INFO" ]; then
      warn "the payload carries engines but no BUILD-INFO.txt -- not trusting them, building here"
    else
      BUNDLED_OK=1
      HAVE_BOARD="$(tr -d '\0' < /proc/device-tree/model 2>/dev/null || true)"
      HAVE_TRT="$(python3 -c 'import tensorrt;print(tensorrt.__version__)' 2>/dev/null || true)"
      # board + tensorrt are what an engine is actually bound to
      for KEY in board tensorrt; do
        WANT="$(sed -n "s/^$KEY=//p" "$INFO" | head -1)"
        case "$KEY" in
          board)    HAVE="$HAVE_BOARD" ;;
          tensorrt) HAVE="$HAVE_TRT" ;;
        esac
        if [ -n "$WANT" ] && [ "$WANT" != "$HAVE" ]; then
          BUNDLED_OK=0
          warn "bundled engines are for $KEY=$WANT, this box is ${HAVE:-unknown} -- building here instead"
          break
        fi
      done
    fi
  fi
  if [ "$BUNDLED_OK" = 1 ]; then
    cp -a "$SRC/engines/." "$PREFIX/engines/"
    if ls "$SRC/pad/"*.engine >/dev/null 2>&1; then cp -a "$SRC/pad/"*.engine "$PREFIX/pad/"; fi
    chown -R "$SERVICE_USER:$SERVICE_USER" "$PREFIX/engines" "$PREFIX/pad"
    say "the bundled engines match this box: $(ls "$PREFIX"/engines/*.engine | xargs -n1 basename | tr '\n' ' ')"
  fi
  if ls "$PREFIX"/engines/*.engine >/dev/null 2>&1; then
    say "using the engines already here: $(ls "$PREFIX"/engines/*.engine | xargs -n1 basename | tr '\n' ' ')"
  else
    say "no engines yet: building them now, this takes about 15 minutes on an NX and is not skippable"
    say "(they are bound to THIS board and THIS TensorRT version -- they are never copied between boxes)"
    # PAD_ENGINE_DIR: under the release layout pad/ inside the release is deleted when that
    # release is pruned, so the built liveness engine must land in the shared tree.
    if runuser -u "$SERVICE_USER" -- env PAD_ENGINE_DIR="$PREFIX/pad" \
         "$PREFIX/current/build_engines.sh"; then
      chown -R "$SERVICE_USER:$SERVICE_USER" "$PREFIX/engines" "$PREFIX/pad"
      say "engines: $(ls "$PREFIX"/engines/*.engine | xargs -n1 basename | tr '\n' ' ')"
      ls "$PREFIX"/pad/*.engine >/dev/null 2>&1 && \
        say "liveness: $(ls "$PREFIX"/pad/*.engine | xargs -n1 basename | tr '\n' ' ')"
    else
      warn "engine build failed -- the service will retry it on start (ExecStartPre), see its log"
    fi
  fi
  # A box that already has its engines never reaches build_engines.sh above, so a liveness model that
  # arrives in a later release (the second model, log 0411) would have no engine. Build exactly the
  # liveness engines that are missing; they are small (seconds, not the 15 minutes of the pair).
  TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
  for spec in "anti-spoof-mn3.onnx:antispoof_mn3.fp16.engine:--fp16" \
              "facenox-minifasnetv2se.onnx:antispoof_fx.fp32.engine:"; do
    onnx="${spec%%:*}"; rest="${spec#*:}"; eng="${rest%%:*}"; flag="${rest#*:}"
    if [ -f "$PREFIX/current/pad/upstream/$onnx" ] && [ ! -f "$PREFIX/pad/$eng" ] && [ -x "$TRTEXEC" ]; then
      say "liveness engine $eng is missing: building it now"
      if runuser -u "$SERVICE_USER" -- "$TRTEXEC" --onnx="$PREFIX/current/pad/upstream/$onnx" \
           --saveEngine="$PREFIX/pad/$eng" $flag --workspace=1024 >/dev/null 2>&1; then
        chown "$SERVICE_USER:$SERVICE_USER" "$PREFIX/pad/$eng"
      else
        warn "could not build $eng -- liveness runs without it"
      fi
    fi
  done
else
  say "not a Jetson: the CPU (ONNX) runner needs no engines, skipping"
fi

# ---------------------------------------------------------------- 8. service
step "service"
install -m 0644 "$SRC/deploy/$APP.service" "$UNIT"
sed -i "s|@PREFIX@|$PREFIX|g; s|@USER@|$SERVICE_USER|g; s|@CONF_DIR@|$CONF_DIR|g" "$UNIT"
systemctl daemon-reload
systemctl enable "$APP.service" >/dev/null
systemctl reset-failed "$APP.service" 2>/dev/null || true
say "starting $APP.service"
systemctl restart "$APP.service" || warn "the service did not start cleanly, see below"

# ---------------------------------------------------------------- 9. prove it
step "check"
OK=0
for i in $(seq 1 20); do
  if python3 - "$PORT" <<'PY'
import json, sys, urllib.request
try:
    body = urllib.request.urlopen("http://127.0.0.1:%s/v1/health" % sys.argv[1], timeout=3).read()
except Exception:
    sys.exit(1)
sys.exit(0 if json.loads(body).get("ok") else 1)
PY
  then OK=1; break; fi
  sleep 2
done
if [ "$OK" = 1 ]; then
  python3 - "$PORT" "$PREFIX" <<'PY'
import json, sys, urllib.request
port, prefix = sys.argv[1], sys.argv[2]
h = json.loads(urllib.request.urlopen("http://127.0.0.1:%s/v1/health" % port, timeout=5).read())
print("  health      ok · runner %s · pad %s · engine %s"
      % (h.get("runner"), h.get("pad"), h.get("engine_id")))
s = json.loads(urllib.request.urlopen("http://127.0.0.1:%s/v1/sources" % port, timeout=5).read())
print("  cameras     %d configured" % len(s.get("sources", [])))
try:
    g = json.loads(urllib.request.urlopen("http://127.0.0.1:%s/v1/gallery?set=retinaface-arcface" % port, timeout=15).read())
    payload = g.get("payload") or {}          # an empty store answers null, not {}
    print("  gallery     %d identities" % len(payload.get("ids") or []))
except Exception as exc:
    print("  gallery     not readable yet (%s)" % type(exc).__name__)
PY
  say "page http://<box>:$PORT/"
  [ -f "$PREFIX/sources.json" ] && [ "$(stat -c %s "$PREFIX/sources.json")" -le 4 ] && \
    say "next: put your cameras into $PREFIX/sources.json (chmod 600) and restart the service"
else
  warn "no answer on port $PORT -- journalctl -u $APP.service -n 80 --no-pager"
  journalctl -u "$APP.service" -n 25 --no-pager 2>/dev/null | sed 's/^/    /' || true
  exit 1
fi

step "done"
if [ "$ON_JETSON" = 0 ]; then
  say "the client page is served by this service on port $PORT; no Jetson, so inference runs on the CPU"
fi
say "status  systemctl status $APP"
say "rollback sudo $PREFIX/current/deploy/rollback.sh"
say "remove  sudo $PREFIX/current/deploy/uninstall.sh"
