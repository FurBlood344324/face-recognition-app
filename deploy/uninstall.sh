#!/usr/bin/env bash
# uninstall.sh -- removes the service and the program files. User data is ASKED about, never
# deleted silently: the gallery (biometric templates), the metrics log (decision rows) and the
# camera credentials in sources.json are the only copies on this box.
#
#   sudo /opt/face-recognition-app/deploy/uninstall.sh
set -euo pipefail

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
CONF_DIR="/etc/$APP"

say() { printf '  %s\n' "$*"; }
ask() { # ask <question> -> 0 yes
  printf '  %s [y/N] ' "$1"
  read -r ans </dev/tty || ans=""
  case "$ans" in [yY]|[yY][eE][sS]) return 0;; *) return 1;; esac
}

[ "$(id -u)" = 0 ] || { echo "run with sudo" >&2; exit 1; }

if systemctl list-unit-files | grep -q "^$APP.service"; then
  say "stopping and disabling $APP.service"
  systemctl stop "$APP.service" 2>/dev/null || true
  systemctl disable "$APP.service" 2>/dev/null || true
  rm -f "/etc/systemd/system/$APP.service"
  systemctl daemon-reload
else
  say "no systemd unit installed"
fi

if [ -d "$PREFIX" ]; then
  if ask "delete the program files in $PREFIX (keeps user data)?"; then
    # `releases/` holds code only; `.venv` is rebuilt on install, so neither is user data
    for keep in gallery.json sources.json zone.json metrics engines models VERSION BUILD-INFO; do
      [ -e "$PREFIX/$keep" ] && mv "$PREFIX/$keep" "/tmp/${APP}-kept-$keep"
    done
    rm -rf "$PREFIX"
    say "program files removed; kept user data moved to /tmp/${APP}-kept-*"
  else
    say "program files left in place"
  fi
fi

if [ -d "$CONF_DIR" ]; then
  ask "delete $CONF_DIR/config.json?" && rm -rf "$CONF_DIR"
fi

if ask "delete the kept user data in /tmp/${APP}-kept-* (gallery, camera credentials, metrics)?"; then
  rm -rf "/tmp/${APP}-kept-"*
  say "user data deleted"
else
  say "user data kept: /tmp/${APP}-kept-*"
fi

say "uninstalled."
