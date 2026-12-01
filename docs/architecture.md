# Architecture

Two ways to run the same weights, one HTTP contract, no state on the server.

```
     PC or Jetson                      browser (this folder's client/)
  +----------------------+  HTTP   +-----------------------------+
  | FastAPI app.py       | <-----> | index.html + js/            |
  |  facecore:           | frames  |  gallery, threshold,        |
  |   RetinaFace+ArcFace | + emb.  |  door policy, votes         |
  |  runner:             |         | (localStorage / IndexedDB)  |
  |   OrtRunner (CPU)    |         +-----------------------------+
  |   TrtRunner (TRT)    |                 camera RTSP --+
  +----------------------+                                |
                              service pulls it, keeps the newest frame
```

## PC and Jetson

`facecore/` is a dependency-free port of the uniface pre/post-processing -- numpy + OpenCV
only, so it runs on a Jetson's 3.8 where `uniface` (3.11) cannot; `test_facecore.py` proves it
equals uniface. The network is one callable (`tensor -> raw outputs`): the whole seam.

`OrtRunner` is an ONNX Runtime session (`CPUExecutionProvider` by default, CUDA if asked) and
is what a PC uses; `TrtRunner` loads an engine built on the box by `build_engines.sh`.
`RUNNERS` in `app.py` is what `/v1/health` reports (`rknn`/`hailo` are declared not ready), so
new hardware is one runner and no route changes.

## The frame path

A browser cannot play RTSP, so the service decodes it and keeps the newest frame; the page
polls `GET /v1/sources/{name}/frame` for a JPEG. Latest-frame-wins: a gate wants "now".

Two decoders, `FRA_DECODER` (legacy `YUZ_DECODER`):

- `opencv` (default) -- `cv2.VideoCapture`, CPU decode, resize and JPEG on the CPU; the
  2.15 fps path in the measurements.
- `gst` -- hybrid, on the Jetson, `ds/`'s `appsink` variant:

```
rtspsrc ! rtph264depay ! nvv4l2decoder ! nvvideoconvert (BGRx, WxH)
        ! videoconvert ! video/x-raw,format=BGR ! appsink max-buffers=1 drop=true sync=false
```

Decode on NVDEC, scale on the VIC; only a 640x360 BGR frame crosses into Python. A pipeline
that will not open logs one masked line and opencv is used from then on. `gst_tls.py` must
preload `libGLdispatch` before cv2/numpy, or `CAP_GSTREAMER` fails with a static-TLS error.

## What stays where

The service is stateless: no gallery, no threshold, no policy, nothing on disk but the frame
it is holding. Identity lives in the page, which is why deleting `client/` leaves a working
API and why two pages can share a service without sharing a gallery. `client/` ships the page
and the 443 KB ONNX Runtime JS loader it imports at parse time, not the 11 MB `.wasm` or the
browser weights, so the page needs this service: opened on its own it reports a model error.

Under the appliance installer the tree looks like this -- code per release, everything else
per box:

```
/opt/face-recognition-app/
  releases/<version>/     one complete copy of the code; `current` points at the running one
  current -> releases/…   what the unit runs (WorkingDirectory, app.py's defaults)
  previous -> releases/…  what `deploy/rollback.sh` returns to
  .venv/  models/  engines/  pad/  metrics/   shared by every release (each release symlinks in)
  gallery.json  sources.json  zone.json       identity data, 0600, never inside a release
  VERSION                                     the release that is running
```

The split exists so an upgrade cannot lose data: a release is pruned, a box's own trees are not.
`config.py:data_home()` is the rule in code -- `{home}` and the default paths resolve to the
box's tree, not the release directory.

`engine_id` (`uniface:retinaface-mnet_v2+arcface-mnet`) travels in `/v1/health` and must
travel with any gallery: vectors from another recogniser are not comparable, and mixing them
degrades every score silently. Same weights, vector space and id, TensorRT FP16 included
(cos 0.999894 against the PC fp32 reference).
