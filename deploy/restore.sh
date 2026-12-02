#!/usr/bin/env bash
# restore.sh -- put identity data back into an appliance install from a backup directory.
#
#   sudo ./restore.sh --from ~/box-backup-2026-12-01
#   sudo ./restore.sh --from /media/usb/fra-backup --dry-run
#
# The installer never carries identity data: gallery.json (biometric templates), sources.json
# (camera credentials), zone.json and metrics/ are the operator's, and the .run package is a
# public artefact that must not contain them. This script is the explicit step that moves them
# from wherever the operator kept them back into <prefix>.
#
# Why a script and not a copy-paste: the three JSON files must end up 0600 and owned by the
# service user, metrics/ must keep its history, and the service must be restarted and *asked*
# whether it is healthy -- a fixed `sleep` reports a slow gallery load as a failure. It also
# refuses to overwrite a newer file without being told to.
set -uo pipefail

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
FROM=""
DRY=0
FORCE=0

usage() {
  sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --from)   FROM="${2:-}"; shift 2 ;;
    --from=*) FROM="${1#--from=}"; shift ;;
    --dry-run) DRY=1; shift ;;
    --force)  FORCE=1; shift ;;
    -h|--help) usage ;;
    *) echo "unknown argument: $1" >&2; usage ;;
  esac
done

say()  { printf '  %s\n' "$*"; }
warn() { printf '  ! %s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo"
[ -n "$FROM" ] || die "--from <backup dir> is required"
[ -d "$FROM" ] || die "no such directory: $FROM"
[ -d "$PREFIX" ] || die "$PREFIX does not exist -- install the appliance first"

# The service user owns the data; the installer records it by making the prefix so.
OWNER="$(stat -c %U "$PREFIX" 2>/dev/null || echo root)"

echo "== source"
say "from  $FROM"
say "into  $PREFIX (owner $OWNER)"
[ "$DRY" = 1 ] && warn "dry run: nothing is written"

echo
echo "== files"
FILES="gallery.json zone.json sources.json"
found=0
for f in $FILES; do
  src="$FROM/$f"
  if [ ! -f "$src" ]; then
    say "$f: not in the backup, skipped"
    continue
  fi
  found=$((found + 1))
  dst="$PREFIX/$f"
  if [ -f "$dst" ] && [ "$FORCE" = 0 ]; then
    # A newer file on the box means work has happened since the backup; that is the operator's
    # call, not something a restore should decide silently.
    if [ "$dst" -nt "$src" ]; then
      warn "$f: the box copy is NEWER than the backup -- keeping it (use --force to overwrite)"
      continue
    fi
  fi
  size="$(du -h "$src" | cut -f1)"
  if [ "$DRY" = 1 ]; then
    say "$f -> $PREFIX/$f (0600 $OWNER) $size"
  else
    install -o "$OWNER" -g "$OWNER" -m 0600 "$src" "$dst" || die "could not write $dst"
    say "$f -> $dst (0600 $OWNER) $size"
  fi
done
[ "$found" -gt 0 ] || die "none of $FILES is in $FROM -- is that really a backup?"

echo
echo "== metrics"
if [ -d "$FROM/metrics" ] && ls "$FROM/metrics"/*.jsonl >/dev/null 2>&1; then
  n="$(ls "$FROM/metrics"/*.jsonl | wc -l)"
  if [ "$DRY" = 1 ]; then
    say "metrics/ -> $PREFIX/metrics/ ($n jsonl)"
  else
    mkdir -p "$PREFIX/metrics"
    # copy, never replace: an existing jsonl on the box is history that may be newer
    cp -an "$FROM/metrics/." "$PREFIX/metrics/"
    chown -R "$OWNER:$OWNER" "$PREFIX/metrics"
    say "metrics/ -> $PREFIX/metrics/ ($n jsonl, existing files kept)"
  fi
else
  say "no metrics/ in the backup, skipped"
fi

[ "$DRY" = 1 ] && { echo; say "dry run: stopping before restart"; exit 0; }

echo
echo "== service"
systemctl restart "$APP.service" || die "the service did not restart"
say "restarted, waiting for /v1/health ..."

# A 300-identity gallery takes ~9 s to load on an NX. Polling beats a fixed sleep, which would
# report a healthy service as refused (that happened).
# the port lives in the config the installer wrote; fall back to the default
PORT=8765
if [ -f "/etc/$APP/config.json" ]; then
  PORT="$(python3 -c "
import json
try:
    print(json.load(open('/etc/$APP/config.json')).get('service', {}).get('port', 8765))
except Exception:
    print(8765)
" 2>/dev/null || echo 8765)"
fi

ready=0
for i in $(seq 1 60); do
  if python3 - "$PORT" <<'PY' 2>/dev/null
import json, sys, urllib.request
h = json.loads(urllib.request.urlopen("http://127.0.0.1:%s/v1/health" % sys.argv[1], timeout=3).read())
raise SystemExit(0 if h.get("ok") else 1)
PY
  then ready=1; say "healthy after ${i}s"; break; fi
  sleep 1
done
if [ "$ready" = 0 ]; then
  warn "no answer after 60 s"
  warn "journalctl -u $APP.service -n 40 --no-pager"
  exit 1
fi

echo
echo "== contents"
python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]

def get(path, t=30):
    return json.loads(urllib.request.urlopen("http://127.0.0.1:%s%s" % (port, path), timeout=t).read())

h = get("/v1/health", 10)
print("  health      ok %s · %s · pad %s" % (h.get("ok"), h.get("runner"), h.get("pad")))
s = get("/v1/sources", 10)
print("  cameras     %d" % len(s.get("sources", [])))
g = get("/v1/gallery?set=retinaface-arcface")
p = g.get("payload") or {}
print("  identities  %d (threshold %s)" % (len(p.get("ids") or []), p.get("threshold")))
z = get("/v1/zone", 10)
print("  zone        %s, %d points" % ("on" if z.get("on") else "off", len(z.get("pts") or [])))
PY

echo
say "done"
