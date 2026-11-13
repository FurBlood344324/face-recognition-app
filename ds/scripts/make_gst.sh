#!/usr/bin/env bash
# One question -> one .gst file.
# Usage: make_gst.sh <name> <camera> <variant> [WxH]
# Writes gst/<name>.gst: a single gst-launch argument line (no "gst-launch-1.0" prefix).
# Camera URL comes from sources.json (dict value: url string, or {url,user,password});
# credentials are percent-encoded exactly as source.py does. Credentials never reach the terminal.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
DS="$(cd "$HERE/.." && pwd)"
SOURCES="${YUZ_SOURCES:-$DS/../sources.json}"
GSTDIR="$DS/gst"

NAME="${1:-}"
CAM="${2:-}"
VARIANT="${3:-}"
SIZE="${4:-640x360}"

[[ -n "$NAME" ]] || { echo "❌ usage: make_gst.sh <name> <camera> <variant> [WxH]" >&2; exit 1; }
[[ "$NAME" != */* ]] || { echo "❌ name must not contain '/': $NAME" >&2; exit 1; }
[[ -n "$CAM" ]] || { echo "❌ camera name required (a key of $SOURCES)" >&2; exit 1; }
case "$VARIANT" in
  decode|mux|appsink) ;;
  *) echo "❌ variant must be one of: decode | mux | appsink" >&2; exit 1 ;;
esac
[[ "$SIZE" =~ ^([0-9]+)x([0-9]+)$ ]] || { echo "❌ size must be WxH, e.g. 640x360" >&2; exit 1; }
W="${BASH_REMATCH[1]}"
H="${BASH_REMATCH[2]}"
[[ "$W" -gt 0 && "$H" -gt 0 ]] || { echo "❌ size must be positive: $SIZE" >&2; exit 1; }

# camera -> url + masked url. One line, tab separated: "ok\t<url>\t<masked>" or "err\t<message>\t".
IFS=$'\t' read -r STAT URL MASK <<< "$(python3 - "$SOURCES" "$CAM" <<'PY'
import json, os, re, sys
from urllib.parse import quote, urlsplit

path, cam = sys.argv[1], sys.argv[2]

def err(msg):
    print("\t".join(["err", msg, ""]))
    sys.exit(0)

if not os.path.isfile(path):
    err("sources file not found: %s" % path)
try:
    raw = json.load(open(path))
except Exception as e:                       # unreadable JSON is a one-line error, not a traceback
    err("cannot read %s: %s" % (path, e))
if not isinstance(raw, dict):
    err("%s: top level must be an object" % path)
if cam not in raw:
    err("unknown camera %r in %s (known: %s)" % (cam, path, ", ".join(sorted(raw)) or "none"))

v = raw[cam]
if isinstance(v, str):
    parts = urlsplit(v)
    if "@" in parts.netloc:                 # plain string may embed user:password too
        userinfo, host = parts.netloc.rsplit("@", 1)
        user, _, password = userinfo.partition(":")
        parts = parts._replace(netloc="%s:%s@%s" % (quote(user, safe=""), quote(password, safe=""), host))
    url = parts.geturl()
else:
    scheme, rest = v["url"].split("://", 1)
    url = "%s://%s:%s@%s" % (scheme, quote(v["user"], safe=""), quote(v.get("password", ""), safe=""), rest)

mask = re.sub(r"://[^/]*@", "://***:***@", url, count=1)   # rtsp://***:***@host...
print("\t".join(["ok", url, mask]))
PY
)" || true

[[ "${STAT:-}" == ok ]] || { echo "❌ ${URL:-could not resolve camera}" >&2; exit 1; }

# DeepStream 6.3 / L4T element names. 1080p H.264 source.
DEC="rtspsrc location=$URL latency=200 drop-on-latency=true protocols=tcp ! rtph264depay ! nvv4l2decoder enable-max-performance=1"
# fpsdisplaysink needs plugins-bad (absent) and a measure is needed, so the sink is a plain fakesink
# named sink0: scripts/meter.py probes its sink pad and derives 1 Hz fps samples itself.
FPS="fakesink name=sink0 sync=false"

case "$VARIANT" in
  decode)
    LINE="$DEC ! nvvideoconvert ! video/x-raw,format=BGRx,width=$W,height=$H ! $FPS"
    ;;
  mux)
    # nvstreammux wants NVMM input (decoder output as is) and scales to width x height itself
    LINE="$DEC ! mux.sink_0 nvstreammux name=mux batch-size=1 width=$W height=$H live-source=1 batched-push-timeout=40000 ! nvvideoconvert ! video/x-raw,format=BGRx ! $FPS"
    ;;
  appsink)
    # nvvideoconvert -> BGRx (VIC does the scaling; its caps list BGRx at any size, so 1920x1080 is a
    # no-scale pass), then the small CPU step to BGR for OpenCV, then appsink hands the frame over.
    LINE="$DEC ! nvvideoconvert ! video/x-raw,format=BGRx,width=$W,height=$H ! videoconvert ! video/x-raw,format=BGR ! appsink name=sink0 max-buffers=1 drop=true sync=false emit-signals=false"
    ;;
esac

umask 077                                # the .gst is plaintext credentials: keep it private
mkdir -p "$GSTDIR"
OUT="$GSTDIR/${NAME%.gst}.gst"
printf '%s\n' "$LINE" > "$OUT"

MASKED="${LINE/"$URL"/"$MASK"}"
echo "→ ${OUT#"$DS"/} · $VARIANT · ${W}x${H} · ⚠ plaintext credentials inside"
printf '%s\n' "$MASKED"
