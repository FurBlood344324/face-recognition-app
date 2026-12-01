#!/usr/bin/env bash
# Prerequisite check for the DeepStream/TensorRT face service on a Jetson Xavier NX.
# Run from the PC, read-only on the box: one ssh, PASS/FAIL/WARN per prerequisite.
#   ds/scripts/doctor.sh jetson-nx        # exit code = number of FAILs (0 = ready)
#
# Nothing on the box is changed (no apt, pip, nvpmodel, systemctl). sources.json is only
# `test -f`'ed and `stat -c %a`'ed -- never opened, so no credential reaches this script.
# Absences that are BY DESIGN on this image (L4T R35.6.5 / DS 6.3, no plugins-bad) are INFO:
# h264parse and fpsdisplaysink do not exist here; the pipelines use sink0 + meter.py instead.
set -uo pipefail

HOST="${1:-}"
if [ -z "$HOST" ]; then
  echo "usage: doctor.sh <ssh-host>      e.g.  doctor.sh jetson-nx" >&2
  exit 2
fi

REMOTE_SCRIPT=$(cat <<'REMOTE'
set +e
emit() { printf '%s\t%s\t%s\n' "$1" "$2" "$3"; }
sec()  { printf 'SEC\t%s\t\n' "$1"; }
pkgv() { dpkg-query -W -f='${Version}' "$1" 2>/dev/null; }

APP="$HOME/face-recognition-app"
VENV="$APP/.venv"
ENG="$APP/engines"

sec "a) OS / JetPack / CUDA"

arch=$(uname -m 2>/dev/null)
if [ "$arch" = aarch64 ]; then
  emit PASS arch "aarch64 · kernel $(uname -r 2>/dev/null)"
else
  emit FAIL arch "${arch:-?} — not a Jetson build (engines are tied to the GPU)"
fi

rel=$(cat /etc/nv_tegra_release 2>/dev/null | tr -d '\n')
rev=$(printf '%s' "$rel" | sed -n 's/.*REVISION: *\([0-9][0-9.]*\).*/\1/p')
case "$rel" in
  *R35*) if [ "$rev" = 6.5 ]; then
           emit PASS l4t "R35.6.5 · engines were built on this exact release"
         else
           emit WARN l4t "R35.$rev — engines were built on R35.6.5, rebuild if they refuse to load"
         fi ;;
  "")    emit FAIL l4t "cannot read /etc/nv_tegra_release" ;;
  *)     emit FAIL l4t "not R35 (${rev:-?}) — TensorRT/CUDA differ, engines must be rebuilt" ;;
esac

trtv=$(pkgv tensorrt)
case "$trtv" in
  8.5*) emit PASS tensorrt "$trtv (engines: TensorRT v8502)" ;;
  "")   emit FAIL tensorrt "not installed — an engine deserialises only against its own TensorRT major.minor" ;;
  *)    emit FAIL tensorrt "$trtv — engines here are 8.5.2; rebuild with ./build_engines.sh" ;;
esac

dsany=$(dpkg -l 2>/dev/null | awk '$1=="ii" && $2 ~ /^deepstream-[0-9]/ {print $2" "$3; exit}')
if [ -n "$dsany" ]; then emit PASS deepstream "$dsany"; else emit FAIL deepstream "no deepstream-* package (nvv4l2decoder/nvstreammux live there)"; fi

cuda=$(pkgv cuda-toolkit-11-4)
l4tc=$(pkgv nvidia-l4t-cuda)
if [ -n "$cuda" ]; then
  emit PASS cuda "cuda-toolkit-11-4 $cuda"
elif [ -n "$l4tc" ]; then
  emit WARN cuda "runtime only ($l4tc); facecore/trt.py needs just libcudart.so.11.0, trtexec wants the toolkit"
else
  emit FAIL cuda "no CUDA (nvidia-l4t-cuda / cuda-toolkit-11-4 both missing)"
fi

nv=$(pkgv libnvinfer8)
if [ -n "$nv" ]; then emit PASS nvinfer "libnvinfer8 $nv · python3-libnvinfer $(pkgv python3-libnvinfer)"; else emit FAIL nvinfer "libnvinfer8 missing"; fi

gv=$(pkgv python3-gi)
if [ -n "$gv" ]; then emit PASS python3-gi "$gv"; else emit FAIL python3-gi "missing — scripts/meter.py needs gi.repository.Gst"; fi

pyv=$(python3 -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])' 2>/dev/null)
case "$pyv" in
  3.8.*) emit PASS python3 "$pyv" ;;
  "")    emit FAIL python3 "python3 not runnable" ;;
  *)     emit WARN python3 "$pyv — service and venv are validated on 3.8 (JetPack 5)" ;;
esac

vv=$(pkgv python3.8-venv)
if [ -n "$vv" ]; then emit PASS venv-pkg "python3.8-venv $vv"; else emit FAIL venv-pkg "missing — sudo apt install -y python3.8-venv python3-pip (deploy.sh needs it)"; fi
pp=$(pkgv python3-pip)
if [ -n "$pp" ]; then emit PASS pip-pkg "python3-pip $pp"; else emit WARN pip-pkg "missing (ensurepip usually covers it; deploy.sh upgrades pip anyway)"; fi

gt=$(pkgv gstreamer1.0-tools)
if [ -n "$gt" ]; then emit PASS gst-tools "$gt"; else emit FAIL gst-tools "missing — gst-inspect/gst-launch are the debugging tools"; fi

sec "b) GStreamer / DeepStream elements"
missing=""
for e in nvv4l2decoder nvvideoconvert nvstreammux rtspsrc rtph264depay videoconvert appsink; do
  gst-inspect-1.0 "$e" >/dev/null 2>&1 || missing="$missing $e"
done
if [ -z "$missing" ]; then
  emit PASS gst-elements "7/7 required (nvv4l2decoder nvvideoconvert nvstreammux rtspsrc rtph264depay videoconvert appsink)"
else
  emit FAIL gst-elements "missing:$missing"
fi
absent=""
for e in h264parse fpsdisplaysink; do
  gst-inspect-1.0 "$e" >/dev/null 2>&1 || absent="$absent $e"
done
if [ -n "$absent" ]; then
  emit INFO gst-optional "absent by design on this image:$absent (no plugins-bad: sink0 + meter.py)"
else
  emit INFO gst-optional "h264parse/fpsdisplaysink present (a fuller image than the one this was tested on)"
fi

sec "c) venv / python packages"
if [ -x "$VENV/bin/python" ]; then
  emit PASS venv "$VENV"
  probe=$("$VENV/bin/python" - <<'PY' 2>&1
import sys
def line(k, v): print("%s=%s" % (k, v))
line("py", "%d.%d.%d" % sys.version_info[:3])
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    line("gi", "ok")
    line("gst", ".".join(str(x) for x in Gst.version()[:3]))
except Exception as e:
    line("gi", "FAIL " + type(e).__name__ + ": " + str(e))
try:
    import cv2
    info = cv2.getBuildInformation()
    row = [l.split(":", 1)[1].strip() for l in info.splitlines() if l.strip().startswith("GStreamer:")]
    line("cv2", "%s gstreamer=%s" % (cv2.__version__, (row[0].split() or ["?"])[0] if row else "?"))
except Exception as e:
    line("cv2", "FAIL " + type(e).__name__ + ": " + str(e))
for mod in ("numpy", "onnxruntime", "fastapi", "uvicorn", "multipart"):
    try:
        m = __import__(mod)
        line(mod, getattr(m, "__version__", "?"))
    except Exception as e:
        line(mod, "FAIL " + type(e).__name__)
PY
)
  while IFS='=' read -r k v; do
    [ -z "$k" ] && continue
    case "$k" in
      py) case "$v" in 3.8.*) emit PASS venv-python "$v" ;; *) emit WARN venv-python "$v — pinned deps assume 3.8" ;; esac ;;
      gi) case "$v" in ok) emit PASS venv-gi "gi + Gst importable" ;; *) emit FAIL venv-gi "$v" ;; esac ;;
      gst) emit INFO venv-gst "GStreamer $v (runtime the venv sees)" ;;
      cv2) case "$v" in *gstreamer=YES*) emit PASS venv-cv2 "$v" ;; *FAIL*) emit FAIL venv-cv2 "$v" ;; *) emit FAIL venv-cv2 "$v — no GStreamer in cv2: RTSP capture in source.py will not open" ;; esac ;;
      numpy|onnxruntime|fastapi|uvicorn|multipart)
        case "$v" in FAIL*) emit FAIL "venv-$k" "import failed — rerun ./deploy.sh $HOSTNAME" ;; *) emit PASS "venv-$k" "$v" ;; esac ;;
      *) emit INFO venv-other "$k=$v" ;;
    esac
  done <<< "$probe"
else
  emit FAIL venv "$VENV/bin/python missing — run ./deploy.sh <host> from the PC (builds it)"
fi

sec "d) models / TensorRT engines"
if [ -d "$APP" ]; then emit PASS app-dir "$APP"; else emit FAIL app-dir "$APP missing — ./deploy.sh <host> creates it"; fi
onnx=$(ls "$APP"/models/*.static.onnx 2>/dev/null | wc -l)
if [ "$onnx" -ge 2 ]; then
  emit PASS onnx "$onnx static ONNX in models/ (deploy.sh rsyncs them)"
else
  emit FAIL onnx "found $onnx .static.onnx in models/ — expected the retinaface+arcface pair"
fi
for m in retinaface_mnet_v2 arcface_mnet; do
  f="$ENG/$m.fp16.engine"
  if [ ! -f "$f" ]; then
    emit FAIL "engine-$m" "missing $m.fp16.engine — ./build_engines.sh (~11.5 min + ~3 min at 10 W)"
  else
    sz=$(stat -c %s "$f" 2>/dev/null)
    if [ -n "$sz" ] && [ "$sz" -gt 1048576 ]; then
      emit PASS "engine-$m" "fp16 $sz B · $(date -r "$f" '+%Y-%m-%d %H:%M' 2>/dev/null)"
    else
      emit FAIL "engine-$m" "size ${sz:-?} B — truncated build, rerun ./build_engines.sh"
    fi
  fi
done
extra=$(ls "$ENG"/*.engine 2>/dev/null | grep -vc '\.fp16\.engine$')
if [ "$extra" -gt 0 ]; then
  emit WARN engine-extra "$extra non-fp16 engine(s) present (service defaults to YUZ_PRECISION=fp16)"
fi

sec "e) power / capacity"
pm=$(cat /var/lib/nvpmodel/status 2>/dev/null | tr -d '\n')
cores=$(getconf _NPROCESSORS_ONLN 2>/dev/null)
if [ -n "$pm" ]; then
  case "$pm" in
    pmode:0005*) emit PASS power "$pm (MODE_10W_DESKTOP) · $cores cores online — the measured fps/ms were at this mode" ;;
    *)           emit WARN power "$pm · $cores cores online — the measured numbers were at 0005 (10 W)" ;;
  esac
else
  emit WARN power "no /var/lib/nvpmodel/status (nvpmodel -q needs root on this board)"
fi
case "$cores" in
  ""|1|0) emit FAIL cores "${cores:-?} cores online — a pipeline needs at least 2" ;;
  2|3)    emit WARN cores "$cores cores online" ;;
  *)      emit PASS cores "$cores cores online" ;;
esac
mem=$(free -m 2>/dev/null | sed -n 2p | awk '{print $2}')
if [ -n "$mem" ] && [ "$mem" -ge 6000 ]; then
  emit PASS ram "$mem MB total (8 GB module)"
elif [ -n "$mem" ] && [ "$mem" -ge 3000 ]; then
  emit WARN ram "$mem MB total — the reference box reports 6833 MB"
else
  emit FAIL ram "${mem:-?} MB total"
fi
avail=$(df -Pm "$HOME" 2>/dev/null | awk 'NR==2{print $4}')
if [ -n "$avail" ] && [ "$avail" -ge 5120 ]; then
  emit PASS disk "$avail MB free on \$HOME"
elif [ -n "$avail" ] && [ "$avail" -ge 2048 ]; then
  emit WARN disk "$avail MB free — venv 182 MB + models 25 MB + trtexec workspace 1 GB"
else
  emit FAIL disk "${avail:-?} MB free"
fi
left=$(ls -d /tmp/yuz-ds* 2>/dev/null | wc -l)
if [ "$left" -eq 0 ]; then
  emit PASS tmp "no /tmp/yuz-ds* leftovers"
else
  emit WARN tmp "$left leftover(s) in /tmp/yuz-ds* — the .gst holds the camera URL: rm -f /tmp/yuz-ds*"
fi

sec "f) site config (existence + mode only, never read)"
if [ -f "$APP/sources.json" ]; then
  m=$(stat -c %a "$APP/sources.json" 2>/dev/null)
  if [ "$m" = 600 ]; then
    emit PASS sources "sources.json present, mode 600"
  else
    emit FAIL sources "sources.json mode $m — chmod 600 $APP/sources.json (it holds camera credentials)"
  fi
else
  emit FAIL sources "sources.json missing — create it ON the box (mode 600); deploy.sh excludes it"
fi
if pgrep -f 'uvicorn app:app' >/dev/null 2>&1; then
  emit INFO service "uvicorn running · $(ss -ltn 2>/dev/null | awk '$4 ~ /:8765$/ {print $4; exit}') (127.0.0.1 = localhost only, HOST=0.0.0.0 to expose)"
else
  emit INFO service "uvicorn not running"
fi

sec "g) identity"
emit INFO host "$(hostname 2>/dev/null) · $(whoami 2>/dev/null) · HOME=$HOME (scripts assume \$HOME/face-recognition-app)"
REMOTE
)

RAW=$(ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15 "$HOST" bash -s <<<"$REMOTE_SCRIPT" 2>&1)

if ! printf '%s\n' "$RAW" | grep -qE "^(PASS|FAIL|WARN)"$'\t'; then
  RAW=$(printf 'SEC\ta) connection\t\nFAIL\tssh\tno answer from %s — %s' \
        "$HOST" "$(printf '%s' "$RAW" | tr '\n' ' ' | cut -c1-140)")
fi

width=8
while IFS=$'\t' read -r st key det; do
  case "$st" in
    PASS|FAIL|WARN) [ "${#key}" -gt "$width" ] && width=${#key} ;;
  esac
done <<<"$RAW"

fails=0
printf 'doctor · %s\n' "$HOST"
while IFS=$'\t' read -r st key det; do
  case "$st" in
    SEC)  printf '\n== %s ==\n' "$key" ;;
    PASS|FAIL|WARN|INFO)
          [ "$st" = FAIL ] && fails=$((fails + 1))
          printf '%-4s  %-*s  %s\n' "$st" "$width" "$key" "$det" ;;
    "")   ;;
    *)    printf '      %s\n' "$st" ;;
  esac
done <<<"$RAW"

printf '\nFAILS=%d\n' "$fails"
exit "$fails"
