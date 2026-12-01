"""Camera sources: named RTSP streams the service pulls, the page polls.

A browser cannot play RTSP, so the service decodes the stream in a background thread and
keeps only the newest frame. The page asks for that frame as a JPEG. Latest-frame-wins is
deliberate: a door gate wants "what is in front of the camera now", never a backlog.

Two decoders, picked with FRA_DECODER / config.json service.decoder (default `opencv`,
so nothing changes unless set):

    opencv  cv2.VideoCapture(url, CAP_FFMPEG)          CPU decode (the original path)
    gst     cv2.VideoCapture(pipeline, CAP_GSTREAMER)  NVDEC decode + VIC scale on the Jetson:
            rtspsrc ! rtph264depay ! nvv4l2decoder ! nvvideoconvert (BGRx, WxH)
            ! videoconvert ! BGR ! appsink max-buffers=1 drop=true sync=false
            (same line as ds/scripts/make_gst.sh's `appsink` variant). Size from YUZ_DS_SIZE.

If the gst pipeline does not open, the source logs ONE masked line, falls back to the opencv
path and stays there (it does not retry gst).

URLs (with credentials) live in a JSON file on the machine that runs the service,
`sources.json` next to app.py or the path in YUZ_SOURCES:

    {"kapi1": "rtsp://user:pass@192.168.1.x:554/stream1"}
    {"kapi1": {"url": "rtsp://192.168.1.x:554/stream1", "user": "u", "password": "p@ss:word"}}

The file is never sent to the page; the page only sees names and status.
"""
import json
import os
import re
import sys
import threading
import time
from urllib.parse import quote

import gst_tls

gst_tls.preload()       # FRA_DECODER=gst: libGLdispatch must land before cv2/numpy take TLS space

import cv2

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

JPEG_Q = 92             # what /frame has always served; /video and /frame?q= pick their own
IDLE_STOP_S = 30.0      # no frame request for this long -> release the camera
RETRY_S = 2.0           # opencv: retry a stream that will not open after this long
GST_RETRY_S = 5.0       # gst: never re-attempt faster than this
GST_OPEN_S = 10.0       # a gst open that has not returned by now is abandoned (a good one: ~1.5 s)
DEFAULT_SIZE = "640x360"

# a credential in `rtsp://user:pass@host` -> `rtsp://***:***@host`; nothing else is touched
MASK_RE = re.compile(r"(rtsp://)[^@/\s]*@")


def mask(text):
    """No line this module writes may carry the camera password."""
    return MASK_RE.sub(r"\1***:***@", str(text))


def decoder():
    """`gst` or `opencv`; anything else (and the unset case) means the original opencv path."""
    import config as cfgmod
    return "gst" if str(cfgmod.cfg("FRA_DECODER", "decoder", "")).strip().lower() == "gst" else "opencv"


def size():
    """FRA_DS_SIZE (legacy YUZ_DS_SIZE) as (w, h); a malformed value falls back and says so once."""
    import config as cfgmod
    raw = str(cfgmod.cfg("FRA_DS_SIZE", "ds_size", DEFAULT_SIZE)).strip().lower()
    m = re.match(r"^([1-9][0-9]*)x([1-9][0-9]*)$", raw)
    if not m:
        _warn_once("FRA_DS_SIZE=%r is not WxH, using %s" % (raw, DEFAULT_SIZE))
        raw = DEFAULT_SIZE
        m = re.match(r"^([1-9][0-9]*)x([1-9][0-9]*)$", raw)
    return int(m.group(1)), int(m.group(2))


def pipeline(url, wh=None):
    """The gst-launch line `appsink` variant, with this camera's URL and size baked in.

    Same elements as ds/scripts/make_gst.sh's `appsink` case: NVDEC decodes, nvvideoconvert
    (VIC) scales to WxH and emits BGRx, videoconvert makes it BGR for OpenCV, and appsink
    holds exactly one frame (`max-buffers=1 drop=true`) so a slow reader can never build a
    queue. The sink is named `appsink` because cv2's manual-pipeline path looks the element up
    by exactly that name (`sink0` is what ds/scripts/meter.py probes; this is the service).
    The result is any `rtsp://` URL: it carries credentials, never log it unmasked.
    """
    w, h = wh or size()
    return ("rtspsrc location=%s latency=200 drop-on-latency=true protocols=tcp ! "
            "rtph264depay ! nvv4l2decoder enable-max-performance=1 ! "
            "nvvideoconvert ! video/x-raw,format=BGRx,width=%d,height=%d ! "
            "videoconvert ! video/x-raw,format=BGR ! "
            "appsink name=appsink max-buffers=1 drop=true sync=false emit-signals=false"
            % (url, w, h))


_WARNED = set()


def _warn_once(line):
    if line in _WARNED:
        return
    _WARNED.add(line)
    sys.stderr.write("source: %s\n" % mask(line))
    sys.stderr.flush()


class Source:
    def __init__(self, name, url, role="recognition"):
        self.name, self.url = name, url
        # "recognition" | "recorder": the pane a camera belongs to. The client builds its two camera
        # lists from this field (via /v1/sources), so a recorder camera never lands in the recognition
        # pane and vice versa. Explicit `role` in sources.json wins; the name prefix is the fallback.
        self.role = role
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)   # notified on every new frame (analyze waits on it)
        self.frame = None            # the newest BGR frame (a reference, no copy: read() allocates a new one)
        self._jc = {}                # (q, w) -> (frame_id, jpeg): encoded on demand, never when nobody watches
        self.claimed = (0, 0.0)      # (frame_id, time) newest frame an analyze call took; spreads concurrent callers
        self.frame_id = 0
        self.size = None
        self.error = "not started"
        self.last_request = time.time()
        self.thread = None
        self.decoder = decoder()     # configured: opencv | gst
        self.active = None           # what actually opened (set on the first good open)
        self.frame_ts = None         # time.time() of the newest frame
        self.gst_next = 0.0          # gst is never re-attempted before this time

    def touch(self):
        self.last_request = time.time()
        if self.thread is None or not self.thread.is_alive():
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        try:
            self._loop()
        except Exception as e:      # a dead thread must say why, not just return 503
            line = "%s: %s" % (type(e).__name__, str(e)[:160])
            with self.lock:
                self.frame, self._jc, self.error = None, {}, mask(line)
                self.cond.notify_all()

    def _open_gst(self):
        """Open the gst pipeline; (cap, "open" | "failed" | "timeout").

        cv2.VideoCapture(pipeline, CAP_GSTREAMER) has no open timeout and does block: a missing
        element or an element that never negotiates leaves the call in there forever. So the open
        runs in a throwaway daemon thread and is abandoned after GST_OPEN_S -- one stuck thread,
        never a wedged camera.
        """
        box = {}
        def work():
            try:
                box["cap"] = cv2.VideoCapture(pipeline(self.url), cv2.CAP_GSTREAMER)
                box["opened"] = box["cap"].isOpened()
            except Exception as e:                       # cv2 can raise instead of returning
                box["exc"] = "%s: %s" % (type(e).__name__, str(e)[:120])
        t = threading.Thread(target=work, daemon=True)
        t.start()
        t.join(GST_OPEN_S)
        if t.is_alive():
            return None, "timeout"
        cap = box.get("cap")
        if box.get("opened"):
            return cap, "open"
        if cap is not None:
            cap.release()
        if box.get("exc"):
            _warn_once("source %s: gst open raised (%s)" % (self.name, box["exc"]))
        return None, "failed"

    def _open(self):
        """Open the configured decoder. A gst failure falls back to opencv and is not re-attempted
        for GST_RETRY_S (a gst open that *hangs* is abandoned for good). Returns an opened capture
        or None; never raises and never logs the URL (the one failure line goes through mask()).
        """
        with self.lock:                  # a blocking open must still say what it is doing
            self.error = "opening (%s)" % self.decoder
        if self.decoder == "gst" and time.time() >= self.gst_next:
            cap, how = self._open_gst()
            if how == "open":
                self.active = "gst"
                return cap
            if how == "timeout":
                # a hung open is not retried: it would wedge this source thread every time
                self.decoder = "opencv"
                _warn_once("source %s: gst open did not return within %.1f s, staying on opencv (%s)"
                           % (self.name, GST_OPEN_S, mask(self.url)))
            else:
                self.gst_next = time.time() + GST_RETRY_S    # no faster re-attempt than this
                # one masked line; a broken pipeline must not spin on the camera
                _warn_once("source %s: gst pipeline did not open, using opencv (%s)"
                           % (self.name, mask(self.url)))
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        if cap.isOpened():
            self.active = "opencv"
            return cap
        cap.release()                    # a failed opencv open still holds the file descriptor
        return None

    def _loop(self):
        while time.time() - self.last_request < IDLE_STOP_S:
            cap = self._open()
            if cap is None:
                self.error = "cannot open stream"
                time.sleep(RETRY_S)
                continue
            self.error = ""
            try:
                while time.time() - self.last_request < IDLE_STOP_S:
                    ok, frame = cap.read()
                    if not ok:
                        self.error = "read failed, reconnecting"
                        break
                    with self.lock:                  # no JPEG here: only a watcher pays for one (jpeg_for)
                        self.size = (frame.shape[1], frame.shape[0])
                        self.frame = frame
                        self.frame_ts = time.time()
                        self.frame_id += 1
                        self.cond.notify_all()
            finally:
                cap.release()
        with self.lock:
            self.frame, self._jc, self.error = None, {}, "idle (released)"
            self.cond.notify_all()

    def jpeg_for(self, q=JPEG_Q, w=0):
        """(jpeg, frame_id, frame_ts, (w, h) of the jpeg) for the newest frame, or None before the first one.

        Encoded on demand and cached per (q, w) for that frame, so any number of viewers at one setting cost
        one encode per frame. `w` > 0 scales the width down (INTER_AREA, aspect kept); 0 = full size.
        """
        with self.lock:
            frame, fid, ts = self.frame, self.frame_id, self.frame_ts
            hit = self._jc.get((q, w))
        if frame is None:
            return None
        if hit and hit[0] == fid:
            return hit[1], fid, ts, hit[2]
        img = frame
        if 0 < w < frame.shape[1]:
            img = cv2.resize(frame, (w, max(2, int(round(frame.shape[0] * w / float(frame.shape[1]))))), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            return None
        data, wh = buf.tobytes(), (img.shape[1], img.shape[0])
        with self.lock:
            self._jc[(q, w)] = (fid, data, wh)
        return data, fid, ts, wh

    def latest(self):
        """(jpeg at q92, frame_id, size), (None, 0, None) before the first frame."""
        got = self.jpeg_for()
        if got is None:
            return None, self.frame_id, self.size
        return got[0], got[1], self.size

    def wait_jpeg(self, after, q=JPEG_Q, w=0, wait_s=0.5):
        """jpeg_for() of a frame newer than `after`; None when none arrives within `wait_s` (or no stream)."""
        t0 = time.time()
        with self.cond:
            while self.frame_id <= after and self.frame is not None and time.time() - t0 < wait_s:
                self.cond.wait(wait_s - (time.time() - t0))
        got = self.jpeg_for(q, w)
        return got if got and got[1] > after else None

    def take_newer(self, after, wait_s=0.15, first_s=6.0, claim_s=0.3):
        """(frame_bgr, frame_id, (w, h), waited_ms, frame_ts) for the newest frame, or None when there is none.

        Wants a frame newer than `after` AND newer than the one a concurrent caller took less than
        `claim_s` ago (two requests in flight must analyse two different frames). Waits up to `wait_s`
        for such a frame, then settles for the newest available regardless. With no frame yet it waits
        up to `first_s` (the first touch() wakes the pipeline, ~0.6 s). Caller has called touch().
        """
        t0 = time.time()
        with self.cond:
            if self.frame is None:
                while self.frame is None and time.time() - t0 < first_s:
                    self.cond.wait(0.05)
                if self.frame is None:
                    return None
            while True:
                cid, cts = self.claimed
                target = max(after, cid if time.time() - cts < claim_s else 0)
                left = wait_s - (time.time() - t0)
                if self.frame_id > target or left <= 0 or self.frame is None:
                    break
                self.cond.wait(left)
            if self.frame is None:
                return None
            self.claimed = (self.frame_id, time.time())
            return self.frame, self.frame_id, self.size, (time.time() - t0) * 1000.0, self.frame_ts

    def status(self):
        """Additive status for /v1/sources: the rest of the fields stay as they were."""
        with self.lock:
            age = None if self.frame_ts is None else round((time.time() - self.frame_ts) * 1000.0, 1)
            return {"decoder": self.active or self.decoder, "age_ms": age}


def load(path=None):
    import config as cfgmod
    path = path or cfgmod.as_path("FRA_SOURCES", "sources", None) \
        or os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {k: Source(k, _url(v), _role(k, v)) for k, v in raw.items()}

def _role(name, v):
    """The camera's group: "recognition" (face-recognition pane) or "recorder" (gallery enrollment).
    Explicit `role` in sources.json wins; otherwise the name convention decides: recorder* ->
    recorder, everything else (recognition*, ...) -> recognition."""
    if isinstance(v, dict) and v.get("role") in ("recognition", "recorder"):
        return v["role"]
    return "recorder" if name.startswith("recorder") else "recognition"


def _url(v):
    """plain "rtsp://..." string, or {"url", "user", "password"}: credentials are percent-encoded here,
    so characters like @ # : / in a password cannot break the URL (a 401 that VLC does not show)."""
    if isinstance(v, str):
        return v
    scheme, rest = v["url"].split("://", 1)
    return "%s://%s:%s@%s" % (scheme, quote(v["user"], safe=""), quote(v.get("password", ""), safe=""), rest)
