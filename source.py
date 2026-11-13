"""Camera sources: named RTSP streams the service pulls, the page polls.

A browser cannot play RTSP, so the service decodes the stream in a background thread and
keeps only the newest frame. The page asks for that frame as a JPEG. Latest-frame-wins is
deliberate: a door gate wants "what is in front of the camera now", never a backlog.

Two decoders, picked with YUZ_DECODER (default `opencv`, so nothing changes unless set):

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

gst_tls.preload()       # YUZ_DECODER=gst: libGLdispatch must land before cv2/numpy take TLS space

import cv2

os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")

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
    return "gst" if os.environ.get("YUZ_DECODER", "").strip().lower() == "gst" else "opencv"


def size():
    """YUZ_DS_SIZE as (w, h); a malformed value falls back to 640x360 and says so once."""
    raw = os.environ.get("YUZ_DS_SIZE", DEFAULT_SIZE).strip().lower()
    m = re.match(r"^([1-9][0-9]*)x([1-9][0-9]*)$", raw)
    if not m:
        _warn_once("YUZ_DS_SIZE=%r is not WxH, using %s" % (raw, DEFAULT_SIZE))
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
    def __init__(self, name, url):
        self.name, self.url = name, url
        self.lock = threading.Lock()
        self.jpeg = None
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
                self.jpeg, self.error = None, mask(line)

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
                    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    if ok:
                        with self.lock:
                            self.jpeg, self.size = buf.tobytes(), (frame.shape[1], frame.shape[0])
                            self.frame_ts = time.time()
                            self.frame_id += 1
            finally:
                cap.release()
        with self.lock:
            self.jpeg, self.error = None, "idle (released)"

    def latest(self):
        with self.lock:
            return self.jpeg, self.frame_id, self.size

    def status(self):
        """Additive status for /v1/sources: the rest of the fields stay as they were."""
        with self.lock:
            age = None if self.frame_ts is None else round((time.time() - self.frame_ts) * 1000.0, 1)
            return {"decoder": self.active or self.decoder, "age_ms": age}


def load(path=None):
    path = path or os.environ.get("YUZ_SOURCES") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "sources.json")
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    return {k: Source(k, _url(v)) for k, v in raw.items()}


def _url(v):
    """plain "rtsp://..." string, or {"url", "user", "password"}: credentials are percent-encoded here,
    so characters like @ # : / in a password cannot break the URL (a 401 that VLC does not show)."""
    if isinstance(v, str):
        return v
    scheme, rest = v["url"].split("://", 1)
    return "%s://%s:%s@%s" % (scheme, quote(v["user"], safe=""), quote(v.get("password", ""), safe=""), rest)
