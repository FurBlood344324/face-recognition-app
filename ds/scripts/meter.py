#!/usr/bin/env python3
"""meter.py -- count frames at the sink of a pipeline built from a .gst file.

Runs ON the Jetson (python3 3.8 + PyGObject + numpy). This image has no
gstreamer1.0-plugins-bad, so `fpsdisplaysink` and `h264parse` are absent and
gst-launch cannot report fps. This meter builds the pipeline from the one-line
.gst with Gst.parse_launch and attaches a BUFFER pad probe to the sink pad of the
element named `sink0`, printing one line per second:

    fps current: <fps in that second>, average: <running mean fps>

For an `appsink` named sink0 (pipeline sets max-buffers=1 drop=true) it also pulls
samples and reports what the sample arrives as:
  - frames received / pulled / dropped (probe count minus pulled count) per second,
  - frame shape and format from the sink caps,
  - mean ms of the real BGR hand-over: map + np.frombuffer + reshape + copy.

A pull that lands just after the 1 s rollover still belongs to the previous window's arrivals,
so one window can read "dropped: -1"; the run total on the closing `meter:` line is exact.

The .gst carries the camera URL with credentials. It is never echoed here, and every
line this script writes goes through the same mask as pipeline.sh.

Usage: meter.py <pipeline.gst> [--seconds N]     (N<=0 or omitted: run until EOS/SIGINT)
Exit:  0 ok, 3 bad input/pipeline, 4 pipeline ERROR.
"""

import os
import re
import sys
import time

import numpy as np

import gi

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import GLib, Gst, GstApp  # noqa: E402  (after require_version)

MASK_RE = re.compile(r"(rtsp://)[^@/\s]*@")
POLL_MS = 20          # bus poll + sample drain interval; 40 ms is one frame at 25 fps
EOS_GRACE_S = 3.0     # wait this long for the EOS message after sending EOS


def mask(text):
    return MASK_RE.sub(r"\1***:***@", str(text))


def say(line=""):
    sys.stdout.write(mask(line) + "\n")
    sys.stdout.flush()


def warn(line):
    sys.stderr.write(mask(line) + "\n")
    sys.stderr.flush()


class Meter:
    """Counters shared by the pad probe (GStreamer thread) and the pull loop (main thread)."""

    def __init__(self):
        self.arrived = 0          # buffers seen at sink0's sink pad
        self.pulled = 0           # samples taken out of the appsink
        self.hand_sum = 0.0       # ms, summed over pulls
        self.hand_n = 0
        self.w_frames = 0         # current 1 s window
        self.w_pulled = 0
        self.w_hand_sum = 0.0
        self.w_hand_n = 0
        self.width = 0
        self.height = 0
        self.channels = 0
        self.fmt = "?"
        self.caps_said = False
        self.is_app = False
        self.pad = None
        self.fps_sum = 0.0
        self.fps_n = 0
        self.eos_at = None


def on_buffer(pad, info, meter):
    meter.arrived += 1
    meter.w_frames += 1
    return Gst.PadProbeReturn.OK


def read_caps(meter):
    """Width/height/format from the sink pad caps, once."""
    if meter.width and meter.height:
        return
    caps = meter.pad.get_current_caps()
    if caps is None or caps.get_size() == 0:
        return
    st = caps.get_structure(0)
    ok_w, w = st.get_int("width")
    ok_h, h = st.get_int("height")
    if not (ok_w and ok_h) or w <= 0 or h <= 0:
        return
    meter.width, meter.height = w, h
    meter.fmt = st.get_string("format") or "?"


def pull_one(meter, sink, timeout_ns=0):
    """Pull one sample and time the BGR hand-over a Python consumer pays for every frame."""
    sample = sink.try_pull_sample(timeout_ns)
    if sample is None:
        return False
    buf = sample.get_buffer()
    if buf is None:
        return False
    read_caps(meter)
    w, h = meter.width, meter.height
    t0 = time.perf_counter()
    ok, info = buf.map(Gst.MapFlags.READ)
    if not ok:
        warn("meter: buffer map failed")
        return False
    try:
        if w and h:
            ch = max(1, info.size // (w * h))
            frame = np.frombuffer(info.data, dtype=np.uint8).reshape(h, w, ch).copy()
            meter.channels = ch
        else:
            frame = np.frombuffer(info.data, dtype=np.uint8).copy()
    finally:
        buf.unmap(info)
    t1 = time.perf_counter()

    meter.pulled += 1
    meter.w_pulled += 1
    ms = (t1 - t0) * 1000.0
    meter.w_hand_sum += ms
    meter.w_hand_n += 1
    meter.hand_sum += ms
    meter.hand_n += 1
    if not meter.caps_said and meter.channels:
        meter.caps_said = True
        say("meter: frame %dx%dx%d · format %s · %d bytes"
            % (frame.shape[1], frame.shape[0], meter.channels, meter.fmt, frame.nbytes))
    return True


def report_window(meter, dt):
    if dt <= 0:
        return
    fps = meter.w_frames / dt
    meter.fps_sum += fps
    meter.fps_n += 1
    avg = meter.fps_sum / meter.fps_n
    if meter.is_app:
        dropped = meter.w_frames - meter.w_pulled
        hand = (meter.w_hand_sum / meter.w_hand_n) if meter.w_hand_n else float("nan")
        say("fps current: %.2f, average: %.2f, pulled: %d, handover: %.2f ms, dropped: %d"
            % (fps, avg, meter.w_pulled, hand, dropped))
    else:
        say("fps current: %.2f, average: %.2f" % (fps, avg))
    meter.w_frames = 0
    meter.w_pulled = 0
    meter.w_hand_sum = 0.0
    meter.w_hand_n = 0


def run(path, seconds):
    Gst.init(None)
    if not os.path.isfile(path):
        warn("meter: no such file: %s" % path)
        return 3
    try:
        with open(path, "r") as fh:
            line = fh.read().strip()
    except OSError as exc:
        warn("meter: cannot read %s: %s" % (path, exc))
        return 3
    if not line:
        warn("meter: empty pipeline file: %s" % path)
        return 3

    try:
        pipe = Gst.parse_launch(line)
    except GLib.Error as exc:
        warn("meter: cannot build pipeline: %s" % exc.message)
        return 3
    del line

    sink = pipe.get_by_name("sink0")
    if sink is None:
        warn("meter: pipeline has no element named sink0 (nothing to probe)")
        pipe.set_state(Gst.State.NULL)
        return 3
    pad = sink.get_static_pad("sink")
    if pad is None:
        warn("meter: sink0 has no sink pad")
        pipe.set_state(Gst.State.NULL)
        return 3

    factory = sink.get_factory()
    factory_name = factory.get_name() if factory else (sink.get_name() or "unknown")
    meter = Meter()
    meter.pad = pad
    meter.is_app = factory_name == "appsink"
    pad.add_probe(Gst.PadProbeType.BUFFER, on_buffer, meter)

    say("meter: sink0=%s · %s · poll %d ms"
        % (factory_name,
           ("%d s" % seconds) if seconds > 0 else "until EOS/INT", POLL_MS))

    bus = pipe.get_bus()
    start = time.monotonic()
    win_t0 = start
    deadline = (start + seconds) if seconds > 0 else None
    rc = 0
    eos_why = ""

    if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
        warn("meter: pipeline refused to start (set_state PLAYING failed)")
        pipe.set_state(Gst.State.NULL)
        return 4

    try:
        while True:
            if meter.is_app:
                # block briefly so a frame is taken as it lands (drop=true would otherwise punish
                # our own polling gap), then drain whatever else is queued
                pull_one(meter, sink, POLL_MS * Gst.MSECOND)
                while pull_one(meter, sink):
                    pass
            msg = bus.timed_pop_filtered(POLL_MS * Gst.MSECOND,
                                         Gst.MessageType.EOS | Gst.MessageType.ERROR)
            now = time.monotonic()

            if msg is not None:
                if msg.type == Gst.MessageType.ERROR:
                    err, dbg = msg.parse_error()
                    warn("meter: pipeline error: %s (%s)" % (err.message, (dbg or "").strip()))
                    rc = 4
                    eos_why = "error"
                    break
                if msg.type == Gst.MessageType.EOS:
                    eos_why = "eos"
                    break

            if now - win_t0 >= 1.0:
                report_window(meter, now - win_t0)
                win_t0 = now

            if deadline is not None and meter.eos_at is None and now >= deadline:
                meter.eos_at = now
                pipe.send_event(Gst.Event.new_eos())     # clean stop: sinks post EOS, we leave
            if meter.eos_at is not None and now - meter.eos_at > EOS_GRACE_S:
                eos_why = "eos-timeout"
                break
    except KeyboardInterrupt:
        eos_why = "interrupted"
        say("meter: interrupted (SIGINT) -- shutting down")
    finally:
        end = time.monotonic()
        pipe.set_state(Gst.State.NULL)

    dur = end - start
    total = "meter: %.1f s · %d frames · %.2f fps" % (dur, meter.arrived, meter.arrived / dur if dur else 0.0)
    if meter.is_app:
        total += " · appsink pulled %d · dropped %d" % (meter.pulled, meter.arrived - meter.pulled)
        if meter.hand_n:
            total += " · handover mean %.2f ms over %d frames" % (meter.hand_sum / meter.hand_n, meter.hand_n)
        if meter.channels:
            total += " · frame %dx%dx%d · format %s" % (meter.width, meter.height, meter.channels, meter.fmt)
    if eos_why:
        total += " · stop=%s" % eos_why
    say(total)
    return rc


def main(argv):
    args = [a for a in argv[1:]]
    path = None
    seconds = 0
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help"):
            say("usage: meter.py <pipeline.gst> [--seconds N]")
            return 0
        if a == "--seconds":
            i += 1
            if i >= len(args) or not re.match(r"^-?\d+$", args[i]):
                warn("meter: --seconds needs an integer")
                return 3
            seconds = int(args[i])
        elif a.startswith("--seconds="):
            val = a.split("=", 1)[1]
            if not re.match(r"^-?\d+$", val):
                warn("meter: --seconds needs an integer")
                return 3
            seconds = int(val)
        elif a.startswith("-"):
            warn("meter: unknown option %s" % a)
            return 3
        elif path is None:
            path = a
        else:
            warn("meter: unexpected argument (only one .gst path)")
            return 3
        i += 1
    if path is None:
        warn("usage: meter.py <pipeline.gst> [--seconds N]")
        return 3
    return run(path, seconds)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
