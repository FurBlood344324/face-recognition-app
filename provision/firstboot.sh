#!/usr/bin/env bash
# firstboot.sh -- make THIS box its own box, once, at first boot.
#
# An image is baked once and written to many boxes, so the image cannot carry per-device
# identity: hostname, camera credentials, thresholds, zone. This script reads a small JSON
# file named after the device serial number, applies it, and records that it is done.
#
#   /media/<user>/<label>/face-recognition/<serial>.json     (a USB stick, factory style)
#   sudo ./firstboot.sh --identity /path/to/<serial>.json    (by hand)
#   sudo ./firstboot.sh --identity /path/to/x.json --dry-run (show what would change)
#   sudo ./firstboot.sh --serial 1420122042157               (print the serial and exit)
#
# The identity file is NEVER deleted or moved: one stick provisions a whole batch, and each
# box picks its own file by serial. The marker that says "done" lives on the box:
#   <prefix>/.provisioned
#
# A box that cannot find its identity is not bricked: it stays on the image defaults and the
# unit reports failure, so the line notices instead of shipping a wrongly-configured door.
set -euo pipefail

APP="face-recognition-app"
PREFIX="${PREFIX:-/opt/$APP}"
CONF_DIR="${CONF_DIR:-/etc/$APP}"
MARKER="$PREFIX/.provisioned"
# testable indirection: on a real box this is the serial burned into the board
SERIAL_FILE="${FRA_SERIAL_FILE:-/proc/device-tree/serial-number}"
# where a mounted stick is looked for, in order
STICK_GLOBS=("/media/*/*/face-recognition" "/media/*/face-recognition" \
             "/run/media/*/*/face-recognition" "/mnt/*/face-recognition" "/mnt/face-recognition")
# a test or an operator can point the search at one directory instead
if [ -n "${FRA_STICK_DIR:-}" ]; then STICK_GLOBS=("$FRA_STICK_DIR"); fi

say() { printf '  %s\n' "$*"; }
warn() { printf '  ! %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

DRY=0
IDENTITY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --identity) IDENTITY="${2:-}"; shift 2 ;;
    --identity=*) IDENTITY="${1#*=}"; shift ;;
    --dry-run) DRY=1; shift ;;
    --serial) SERIAL="$(tr -d '\0' < "$SERIAL_FILE" 2>/dev/null || true)"; echo "$SERIAL"; exit 0 ;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

# root is needed to write /etc and /opt. A rehearsal tree owned by the caller is fine: that is
# what the tests use, and the rule then says exactly what it means instead of hiding a backdoor.
if [ "$(id -u)" != 0 ]; then
  [ -w "$CONF_DIR" ] && [ -w "$PREFIX" ] || \
    die "run as root: $CONF_DIR or $PREFIX is not writable by $(id -un)"
  warn "not root: writing into a tree this user owns (rehearsal, not a real install)"
fi

# ------------------------------------------------------------------ 1. already done?
if [ -f "$MARKER" ] && [ "$DRY" = 0 ]; then
  say "already provisioned: $(head -1 "$MARKER")"
  say "delete $MARKER and reboot to run it again"
  exit 0
fi

# ------------------------------------------------------------------ 2. who am I
SERIAL="$(tr -d '\0' < "$SERIAL_FILE" 2>/dev/null | tr -d '[:space:]' || true)"
[ -n "$SERIAL" ] || die "cannot read a serial number from $SERIAL_FILE -- an image that cannot identify its box cannot be provisioned per device"
say "serial $SERIAL"

# ------------------------------------------------------------------ 3. find the identity file
if [ -z "$IDENTITY" ]; then
  STICK=""
  for glob in "${STICK_GLOBS[@]}"; do
    for dir in $glob; do
      [ -d "$dir" ] || continue
      if [ -f "$dir/$SERIAL.json" ]; then IDENTITY="$dir/$SERIAL.json"; STICK="$dir"; break; fi
      if [ -f "$dir/device.json" ]; then IDENTITY="$dir/device.json"; STICK="$dir"; break; fi
    done
    [ -n "$IDENTITY" ] && break
  done
  if [ -z "$IDENTITY" ]; then
    # one shared file is the small-batch case: a single USB stick with one device.json
    warn "no identity for serial $SERIAL: looked in ${STICK_GLOBS[*]}"
    warn "the box keeps the image defaults; put $SERIAL.json on a stick and run this again"
    exit 2
  fi
  say "identity $IDENTITY"
fi
[ -f "$IDENTITY" ] || die "identity file not found: $IDENTITY"

# ------------------------------------------------------------------ 4. validate, then apply
# Every value is checked BEFORE anything is written: a batch with one bad file must fail loudly
# at that file, not leave a half-configured door.
PLAN_FILE="$(mktemp)"
trap 'rm -f "$PLAN_FILE"' EXIT
if ! python3 - "$IDENTITY" "$PREFIX" "$CONF_DIR" "$SERIAL" >"$PLAN_FILE" <<'PY'
import json, os, sys

path, prefix, conf_dir, serial = sys.argv[1:5]
try:
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
except Exception as exc:
    print("error: identity file is not valid JSON (%s)" % exc)
    sys.exit(1)
if not isinstance(doc, dict):
    print("error: identity file must be a JSON object")
    sys.exit(1)

ok = True
wanted = doc.get("serial")
if wanted and str(wanted) != serial:
    print("error: this file is for serial %s, this box is %s" % (wanted, serial))
    ok = False

for key in ("config", "sources", "zone", "device"):
    if key in doc and not isinstance(doc[key], (dict, list)):
        print("error: %r must be an object or a list" % key)
        ok = False
if "sources" in doc:
    src = doc["sources"]
    if not isinstance(src, dict):
        print("error: sources must be an object of name -> url or {url,user,password,role}")
        ok = False
    else:
        for name, val in src.items():
            if not isinstance(val, (str, dict)):
                print("error: source %r must be a string or an object" % name)
                ok = False
            elif isinstance(val, dict) and not val.get("url"):
                print("error: source %r has no url" % name)
                ok = False
if not ok:
    sys.exit(1)

# what will change, without printing a single secret
lines = []
if "device" in doc:
    dev = doc["device"]
    if dev.get("hostname"):
        lines.append("device.hostname  -> %s" % dev["hostname"])
    for k in dev:
        if k not in ("hostname",):
            lines.append("device.%s        -> (set)" % k)
if "config" in doc:
    lines.append("config           -> deep-merged into %s/config.json (%d section(s))"
                 % (conf_dir, len(doc["config"]) if isinstance(doc["config"], dict) else 0))
if "sources" in doc:
    lines.append("sources          -> %d camera(s), written 0600 (values never printed)" % len(doc["sources"]))
if "zone" in doc:
    z = doc["zone"]
    n = len(z.get("points", z)) if isinstance(z, dict) else len(z)
    lines.append("zone             -> %s point(s)" % n)
print("\n".join(lines) if lines else "nothing to apply: the file carries only a serial")
PY
then
  sed 's/^/  /' "$PLAN_FILE" >&2
  die "the identity file was rejected; nothing was written"
fi
sed 's/^/  /' "$PLAN_FILE"

if [ "$DRY" = 1 ]; then
  say "--dry-run: nothing was written"
  exit 0
fi

python3 - "$IDENTITY" "$PREFIX" "$CONF_DIR" "$SERIAL" <<'PY'
import json, os, subprocess, sys, time

path, prefix, conf_dir, serial = sys.argv[1:5]
with open(path, encoding="utf-8") as fh:
    doc = json.load(fh)

def merge(base, extra):
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(base.get(key), dict):
            merge(base[key], val)
        else:
            base[key] = val
    return base

def write_atomic(target, text, mode):
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, target)

# --- config.json: deep merge, so an identity file only carries what differs
if isinstance(doc.get("config"), dict) and doc["config"]:
    target = os.path.join(conf_dir, "config.json")
    data = {}
    if os.path.isfile(target):
        try:
            with open(target, encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception as exc:
            print("  ! existing config.json is unreadable (%s); writing the identity values alone" % exc)
            data = {}
    merge(data, doc["config"])
    os.makedirs(conf_dir, exist_ok=True)
    write_atomic(target, json.dumps(data, indent=2) + "\n", 0o644)
    print("  config.json merged")

# --- sources.json: the camera credentials, 0600, replaced as a whole (a partial camera list is
# never correct: the box must have exactly the cameras the identity file names)
if isinstance(doc.get("sources"), dict):
    write_atomic(os.path.join(prefix, "sources.json"),
                 json.dumps(doc["sources"], indent=2) + "\n", 0o600)
    print("  sources.json written (%d camera(s), 0600)" % len(doc["sources"]))

# --- zone.json: the active area, only when the identity file defines one
if "zone" in doc:
    zone = doc["zone"]
    if isinstance(zone, dict) and "points" in zone:
        payload = zone
    else:
        payload = {"points": zone}
    write_atomic(os.path.join(prefix, "zone.json"), json.dumps(payload, indent=2) + "\n", 0o644)
    print("  zone.json written")

# --- hostname: nice to have, never fatal
hostname = (doc.get("device") or {}).get("hostname")
if hostname:
    try:
        subprocess.run(["hostnamectl", "set-hostname", str(hostname)], check=True,
                       capture_output=True, timeout=30)
        print("  hostname set to %s" % hostname)
    except Exception as exc:
        print("  ! hostname not set (%s)" % type(exc).__name__)

# --- the marker: what ran, when, from which file. No secrets, only names and counts.
with open(os.path.join(prefix, ".provisioned"), "w", encoding="utf-8") as fh:
    fh.write("serial=%s\nidentity=%s\nat=%s\n"
             % (serial, os.path.basename(path), time.strftime("%Y-%m-%dT%H:%M:%S%z")))
print("  marked provisioned: %s/.provisioned" % prefix)
PY

# the service may be running on the old config (or may not have started yet)
if command -v systemctl >/dev/null && systemctl is-enabled --quiet "$APP.service" 2>/dev/null; then
  if systemctl is-active --quiet "$APP.service" 2>/dev/null; then
    say "restarting $APP.service to pick up the new config"
    systemctl restart "$APP.service" || warn "the service did not come back -- journalctl -u $APP"
  fi
fi

say "done: this box is now $SERIAL"
