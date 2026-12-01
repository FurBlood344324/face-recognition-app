#!/usr/bin/env bash
# rollback.sh -- run the release this one replaced.
#
#   sudo /opt/face-recognition-app/deploy/rollback.sh              # to `previous`
#   sudo /opt/face-recognition-app/deploy/rollback.sh --to 1a2b3c4  # to a named release
#   sudo /opt/face-recognition-app/deploy/rollback.sh --list        # what is on this box
#   sudo /opt/face-recognition-app/deploy/rollback.sh --dry-run
#
# A release is a directory: $PREFIX/releases/<version>, and $PREFIX/current points at the one
# that runs. Rolling back is a symlink swap, so nothing is reinstalled, no engine is rebuilt and
# no identity data (gallery, cameras, zone, metrics) is touched -- it all lives outside releases/.
#
# The two trees trade places: after a rollback the release you left becomes `previous`, so
# running this twice returns you to where you started instead of dead-ending.
set -euo pipefail

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
RELEASES="$PREFIX/releases"
CURRENT="$PREFIX/current"
PREVIOUS="$PREFIX/previous"

say() { printf '  %s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

TARGET=""
DRY=0
LIST=0
while [ $# -gt 0 ]; do
  case "$1" in
    --to) TARGET="${2:-}"; shift 2 ;;
    --to=*) TARGET="${1#*=}"; shift ;;
    --list) LIST=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

current_name() { readlink "$CURRENT" 2>/dev/null | sed 's|^releases/||'; }

if [ "$LIST" = 1 ]; then
  running="$(current_name || true)"
  [ -d "$RELEASES" ] || die "no releases on this box ($RELEASES is missing) -- this is an upgrade-time feature"
  for dir in "$RELEASES"/*; do
    [ -d "$dir" ] || continue
    name="$(basename "$dir")"
    mark="  "
    [ "$name" = "$running" ] && mark="* "
    printf '%s%s\n' "$mark" "$name"
  done
  [ -n "$(readlink "$PREVIOUS" 2>/dev/null)" ] && say "previous: $(readlink "$PREVIOUS" | sed 's|^releases/||')"
  say "(* = running)"
  exit 0
fi

[ -d "$RELEASES" ] || die "no releases on this box ($RELEASES is missing) -- this is an upgrade-time feature"
running="$(current_name || true)"
[ -n "$running" ] || die "$CURRENT does not point at a release; fix it by hand before rolling back"

if [ -z "$TARGET" ]; then
  TARGET="$(readlink "$PREVIOUS" 2>/dev/null | sed 's|^releases/||')"
  [ -n "$TARGET" ] || die "there is no previous release to go back to (use --list)"
fi
[ -d "$RELEASES/$TARGET" ] || die "no such release: $TARGET (use --list)"
[ "$TARGET" = "$running" ] && die "$TARGET is already the running release"

if [ "$DRY" = 1 ]; then
  say "would run: $TARGET (now: $running)"
  say "would keep: $running as previous"
  exit 0
fi

if [ "$(id -u)" != 0 ]; then
  [ -w "$PREFIX" ] || die "run with sudo: $PREFIX is not writable by $(id -un)"
  [ "$DRY" = 1 ] || say "not root: swapping the symlink only, not restarting the service"
fi

say "rolling back: $running -> $TARGET"
# keep the release we are leaving, so the next rollback comes back here
ln -sfn "releases/$running" "$PREVIOUS"
ln -sfn "releases/$TARGET" "$CURRENT"
printf '%s\n' "$TARGET" > "$PREFIX/VERSION"

# the venv is shared and does not change; only the code does, so a restart is the whole update
if systemctl is-enabled --quiet "$APP.service" 2>/dev/null; then
  systemctl restart "$APP.service" || {
    printf 'error: the service did not come back on %s\n' "$TARGET" >&2
    printf 'the previous release is still on disk: sudo %s --to %s\n' "$0" "$running" >&2
    exit 1
  }
  say "restarted on $TARGET"
else
  say "$APP.service is not enabled; $CURRENT now points at $TARGET"
  exit 0   # nothing is running, so there is no health to prove
fi

# prove it, the same way the installer does
PORT="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("service",{}).get("port",8765))' \
        "/etc/$APP/config.json" 2>/dev/null || echo 8765)"
for i in $(seq 1 15); do
  if python3 - "$PORT" <<'PY' 2>/dev/null
import json, sys, urllib.request
body = urllib.request.urlopen("http://127.0.0.1:%s/v1/health" % sys.argv[1], timeout=3).read()
sys.exit(0 if json.loads(body).get("ok") else 1)
PY
  then
    say "healthy on $TARGET (port $PORT)"
    exit 0
  fi
  sleep 2
done
printf 'error: the service is not answering on port %s after the rollback\n' "$PORT" >&2
printf 'journalctl -u %s -n 40 --no-pager\n' "$APP" >&2
exit 1
