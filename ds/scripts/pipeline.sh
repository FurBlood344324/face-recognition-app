#!/usr/bin/env bash
# Run one generated .gst NATIVELY on the Jetson (DeepStream 6.3 is installed on the box) and summarise fps.
# Usage: pipeline.sh <name[.gst]> [seconds]        (host: $YUZ_HOST, default jetson-nx)
# The .gst and scripts/meter.py are streamed over ssh (mode 600 / 700), the pipeline is built with
# Gst.parse_launch inside meter.py, and both files are removed from the box afterwards.
# Why a meter and not gst-launch: this image has no gstreamer1.0-plugins-bad, so fpsdisplaysink (and
# h264parse) do not exist; meter.py counts buffers on a probe at the sink pad of "sink0" instead and
# prints one "fps current: N" line per second. appsink variants also pay for the hand-over, so the
# meter pulls samples and reports frame shape/format, map+reshape+copy ms and dropped frames.
# Terminal and log are masked. Limitation: the URL lives inside the .gst file (mode 600) and inside
# meter.py's parse_launch, so it is still visible to the owning user; the argv now carries only the
# file path, so other users no longer see credentials in ps.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
DS="$(cd "$HERE/.." && pwd)"
HOST="${YUZ_HOST:-jetson-nx}"
NAME="${1:?usage: pipeline.sh <name[.gst]> [seconds]}"
SEC="${2:-60}"
WARM=6                                   # meter.py prints 1 line/second -> 6 samples = 6 s warm-up
GST="$DS/gst/${NAME%.gst}.gst"
METER="$HERE/meter.py"
OUTDIR="${OUTDIR:-$DS/logs}"
REMOTE="/tmp/yuz-ds-${NAME%.gst}.gst"
REMOTE_METER="/tmp/yuz-ds-meter.py"

[[ "$NAME" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "❌ bad name: $NAME (allowed: A-Z a-z 0-9 . _ -)" >&2; exit 1; }
[[ -f "$GST" ]] || { echo "❌ no such gst: $GST (make it with scripts/make_gst.sh)" >&2; exit 1; }
[[ -f "$METER" ]] || { echo "❌ no such meter: $METER" >&2; exit 1; }
[[ "$SEC" =~ ^[0-9]+$ ]] || { echo "❌ seconds must be a number: $SEC" >&2; exit 1; }
[[ "$SEC" -ge 1 ]] || { echo "❌ seconds must be >= 1: $SEC" >&2; exit 1; }
mkdir -p "$OUTDIR"

mask() { sed -u -E 's#(rtsp://)[^@/]*@#\1***:***@#g'; }

# ship the pipeline line (600) and the meter (700) outside any synced folder; clean up even on failure
trap 'ssh "$HOST" "rm -f \"$REMOTE\" \"$REMOTE_METER\"" >/dev/null 2>&1 || true' EXIT
ssh "$HOST" "umask 077; cat > '$REMOTE'" < "$GST"
ssh "$HOST" "umask 077; cat > '$REMOTE_METER' && chmod 700 '$REMOTE_METER'" < "$METER"

echo "── ds · $NAME · ${SEC}s · host $HOST"
# nvpmodel -q fails on this board (VDDIN_OC_LIMIT), so the status file is the primary source
ssh "$HOST" '
  pm="$(cat /var/lib/nvpmodel/status 2>/dev/null | tail -1)"
  # nvpmodel -q on this board also prints NVPM ERROR lines (VDDIN_OC_LIMIT), so take the mode line only
  nm="$(nvpmodel -q 2>/dev/null | grep -m1 NV.Power.Mode | cut -d: -f2 | tr -d " ")"
  echo "power: ${pm:-unknown}${nm:+ ($nm)} · cores online: $(cat /sys/devices/system/cpu/online) · governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo '?')"
' | tee "$OUTDIR/last_run.log"

# meter.py stops itself at $SEC (EOS + NULL); timeout is only a backstop if it hangs
ssh "$HOST" "GST_DEBUG=1 timeout -k 5 --signal=INT $((SEC + 10)) python3 '$REMOTE_METER' '$REMOTE' --seconds $SEC; true" 2>&1 \
  | mask | tee -a "$OUTDIR/last_run.log" \
  | grep -a --line-buffered -E 'current:|meter:|ERROR|WARNING|Failed|cannot' || true

# summary from the log: "fps current: X, average: Y[, pulled: N, handover: H ms, dropped: D]"
python3 - "$OUTDIR/last_run.log" "$WARM" <<'PY'
import re, statistics, sys

log, warm = sys.argv[1], int(sys.argv[2])
text = open(log, errors="ignore").read()
rows = re.findall(r"fps current:\s*([0-9.]+)(?:.*?pulled:\s*(\d+),\s*handover:\s*([0-9.]+|nan)\s*ms,\s*dropped:\s*(\d+))?",
                  text)
cur = [float(r[0]) for r in rows]
if not cur:
    print("── no fps samples at all. Pipeline did not run: see %s" % log)
    sys.exit(0)
if len(cur) <= warm:
    print("── only %d one-second windows, all consumed by the %d s warm-up (run longer than %d s): %s"
          % (len(cur), warm, warm, log))
    sys.exit(0)
s = cur[warm:]
print("── fps (after %d warm-up samples/s, n=%d): median %.2f · p10 %.2f · min %.2f · max %.2f" %
      (warm, len(s), statistics.median(s), sorted(s)[len(s) // 10], min(s), max(s)))
if len(s) < 50:
    print("❌ only %d samples (<50): treat these numbers as provisional" % len(s))

app = [r for r in rows[warm:] if r[1]]
if app:
    # run totals come from the closing `meter:` line (exact); per-second lines are for the spread
    tot = re.search(r"appsink pulled (\d+) · dropped (\d+)", text)
    hm = re.search(r"handover mean ([0-9.]+) ms over (\d+) frames", text)
    cap = re.search(r"meter: frame (\d+x\d+x\d+) · format (\S+) · (\d+) bytes", text)
    out = "── hand-over (appsink):"
    if cap:
        out += " frame %s · format %s · %s bytes ·" % (cap.group(1), cap.group(2), cap.group(3))
    if tot:
        out += " pulled %s · dropped %s" % (tot.group(1), tot.group(2))
    else:
        out += " pulled %d · dropped %d" % (sum(int(r[1]) for r in app), sum(int(r[3]) for r in app))
    if hm:
        per = [float(r[2]) for r in app if r[2] != "nan"]
        out += " · map+reshape+copy mean %s ms over %s frames" % (hm.group(1), hm.group(2))
        if per:
            out += " (per-second %0.2f-%.2f)" % (min(per), max(per))
    print(out)
PY
echo "── done · log: $OUTDIR/last_run.log"
