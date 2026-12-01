"""source.py: the gst pipeline string, credential masking, decoder switch.

Offline: no camera, no GStreamer, no network. Needs only cv2 (imported by source.py).

    .venv/bin/python -I test_source.py
"""
import os, sys, re, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# the env is read at import time by some helpers; keep a clean slate for the default checks
for k in ("YUZ_DECODER", "YUZ_DS_SIZE", "FRA_DECODER", "FRA_DS_SIZE"):
    os.environ.pop(k, None)
import source

# 1. default (no YUZ_DECODER) is the original opencv path, and only the exact value "gst" switches
assert source.decoder() == "opencv"
for v in ("", "opencv", "GSTREAMER", "1", "gstx"):
    os.environ["YUZ_DECODER"] = v
    assert source.decoder() == "opencv", v
os.environ["YUZ_DECODER"] = " gst "
assert source.decoder() == "gst"
os.environ["YUZ_DECODER"] = "gst"

# 2. a Source built with the flag set carries gst, without it opencv
os.environ.pop("YUZ_DECODER", None)
assert source.Source("c", "rtsp://h/1").decoder == "opencv"
os.environ["YUZ_DECODER"] = "gst"
assert source.Source("c", "rtsp://h/1").decoder == "gst"

# 3. credentials are percent-encoded into the URL, then baked into the pipeline
url = source._url({"url": "rtsp://10.0.0.9:554/stream1", "user": "admin", "password": "p@ss:/word#1"})
assert url == "rtsp://admin:p%40ss%3A%2Fword%231@10.0.0.9:554/stream1", url
assert url.count("@") == 1, url      # a raw @ in the password would have added a second one

line = source.pipeline(url)
assert line.startswith("rtspsrc location=" + url + " latency=200"), line
for el in ("rtph264depay", "nvv4l2decoder", "nvvideoconvert", "video/x-raw,format=BGRx,width=640,height=360",
           "videoconvert", "video/x-raw,format=BGR",
           "appsink name=appsink max-buffers=1 drop=true sync=false"):
    assert el in line, el

# 4. masking: user and password are replaced, host/port/path survive, no secret remains
masked = source.mask(line)
assert masked.startswith("rtspsrc location=rtsp://***:***@10.0.0.9:554/stream1 "), masked
assert "p%40ss" not in masked and "admin" not in masked
assert source.mask("plain text, no url") == "plain text, no url"
assert source.mask("rtsp://u:p@h:554/s") == "rtsp://***:***@h:554/s"

# 5. size: YUZ_DS_SIZE, default 640x360, malformed value falls back
os.environ.pop("YUZ_DS_SIZE", None)
assert source.size() == (640, 360) and source.DEFAULT_SIZE == "640x360"
os.environ["YUZ_DS_SIZE"] = "1280x720"; assert source.size() == (1280, 720)
for bad in ("1280", "1280x", "0x360", "axb", "-1x2"):
    os.environ["YUZ_DS_SIZE"] = bad
    assert source.size() == (640, 360), bad
assert "width=640,height=360" in source.pipeline("rtsp://h/s")
os.environ["YUZ_DS_SIZE"] = "1920x1080"
assert "width=1920,height=1080" in source.pipeline("rtsp://h/s")
os.environ.pop("YUZ_DS_SIZE")

# 6. a source that was never started reports decoder + null age: /v1/sources stays additive
s = source.Source("c", "rtsp://h/1")
st = s.status()
assert st == {"decoder": "gst", "age_ms": None}, st
assert s.latest() == (None, 0, None)

# 7. a gst open failure falls back to opencv once and does not raise
os.environ.pop("YUZ_DECODER", None)
calls = []
real = source.cv2.VideoCapture
class FakeCap:
    def __init__(self, target, *a): calls.append((target, a)); self._ok = not a or a[0] != source.cv2.CAP_GSTREAMER
    def isOpened(self): return self._ok
    def release(self): pass
source.cv2.VideoCapture = FakeCap
try:
    os.environ["YUZ_DECODER"] = "gst"
    src = source.Source("cam", "rtsp://u:secret@h:554/s")
    cap = src._open()
    assert cap is not None and src.active == "opencv", src.active        # fell back
    assert len(calls) == 2 and calls[0][1] == (source.cv2.CAP_GSTREAMER,) and calls[1][1] == (source.cv2.CAP_FFMPEG,), calls
    assert source.GST_RETRY_S >= 5.0 and source.GST_OPEN_S >= 10.0
    assert src.status()["decoder"] == "opencv"      # the status reports what opened
    # second open goes straight to opencv: gst is not retried inside GST_RETRY_S
    calls.clear(); src._open()
    assert len(calls) == 1 and calls[0][1] == (source.cv2.CAP_FFMPEG,), calls
    # after the floor has passed gst is attempted again (a camera may have rebooted)
    src.gst_next = 0.0
    calls.clear(); src._open()
    assert len(calls) == 2 and calls[0][1] == (source.cv2.CAP_GSTREAMER,), calls
finally:
    source.cv2.VideoCapture = real
    os.environ.pop("YUZ_DECODER", None)

# 8. a gst open that never returns is abandoned after GST_OPEN_S and gst is not retried
import threading
os.environ.pop("YUZ_DECODER", None)
release = threading.Event()
real = source.cv2.VideoCapture
class HungCap:
    def __init__(self, target, *a): release.wait(30)      # blocks the way cv2's open does
    def isOpened(self): return False
    def release(self): pass
class FailedCap:
    def isOpened(self): return False
    def release(self): pass
def factory(target, *a):
    return HungCap(target, *a) if (a and a[0] == source.cv2.CAP_GSTREAMER) else FailedCap()
real_floor = source.GST_OPEN_S
source.GST_OPEN_S = 0.3
source.cv2.VideoCapture = factory
try:
    os.environ["YUZ_DECODER"] = "gst"
    src = source.Source("hung", "rtsp://u:secret@h/s")
    t0 = time.time()
    src._open()                                           # hangs on gst, then opencv fails too
    assert time.time() - t0 < 5.0, time.time() - t0
    assert src.decoder == "opencv", src.decoder           # abandoned for good, not retried
    assert src.gst_next == 0.0                            # the retry floor is not what saved us
finally:
    release.set()
    source.cv2.VideoCapture = real
    source.GST_OPEN_S = real_floor
    os.environ.pop("YUZ_DECODER", None)

print("TEST OK  decoder default opencv / gst switch / pipeline has appsink max-buffers=1 / credentials masked / size 640x360")
