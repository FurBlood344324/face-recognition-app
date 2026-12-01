# Performance

Measured here; the condition is part of the number and what is missing is listed last.
**Conditions:** one Jetson Xavier NX, `MODE_10W_DESKTOP` (`pmode:0005`), 4 of 6 cores online,
no `jetson_clocks`, one camera at 1080p H.264/25 fps; PC numbers CPU only; warm-up dropped.

## Decode and frame hand-over

| what | number | condition |
|---|---|---|
| hardware decode (`nvv4l2decoder`) | **24.97 fps** median | 60 s run, 52 one-second samples; camera saturated at 25 fps |
| 640x360 vs 1080p decode | 24.97 vs 24.97 | same run set; the scale costs no frames |
| hand-over to Python, 640x360 | **0.50 ms**/frame | `appsink` pull: map + reshape + copy, not inference |
| hand-over to Python, 1080p | **2.53 ms**/frame | same, +2.0 ms; also ~2.4x CPU (12.9 vs 4.9-5.4 %/core) |
| old CPU path, whole live loop | **2.15 fps**, 285.6 ms/frame | OpenCV/FFmpeg decode + JPEG, 129 frames/60 s, p95 354.8 ms |

The 2.15 fps line is the browser loop (two round trips per frame), 24.97 is decode alone: not
like for like, so the service comparison is next.

## Inside the service, `YUZ_DECODER` before and after

Four 60 s windows, one session, in order; the camera stayed saturated (24.95-24.98 fps)
throughout. Frame+analysis = upload + decode + detect + embed, timed by the page:

| run | decoder | frame | `/frame` med / max | frame+analysis | CPU %/core |
|---|---|---|---|---|---|
| old `source.py` | opencv | 1920x1080 | 6.4 / 56.4 ms | **88.6 ms** | 30.8 |
| new code, flag off | opencv | 1920x1080 | 6.6 / 57.4 ms | 84.2 ms | 28.8 |
| `YUZ_DECODER=gst` | gst | 640x360 | 6.1 / **7.8** ms | **69.8 ms** | **19.3** |
| `gst` + `YUZ_DS_SIZE=1920x1080` | gst | 1920x1080 | 6.5 / 11.3 ms | 89.6 ms | 30.1 |

640x360 is the win: **-17%** frame+analysis, **-33%** CPU, and the 55 ms `/frame` queue is gone.
Handing 1080p over buys nothing, so the scale stays on the VIC.

## Inference

| what | number | condition |
|---|---|---|
| TensorRT FP16 in-server | **52.8 ms**, p95 85.0 | `bench.py`, 250x250 image, box: det 43.7 (net 23.1, pre 10.1, post 10.9) + align 2.0 + rec 6.2 |
| TensorRT bare networks | 16.5 ms det / 3.9 ms rec | `trtexec` medians on the box |
| TensorRT FP16 vs PC fp32 | cos **0.999894** | same embedding, so `engine_id` still travels |
| ONNX CPU in-server | 84 ms total, det net 51 ms | `bench.py`, 250x250, PC CPU, no GPU |
| live page over HTTP | det 122.5 ms, rec 56.6 ms | box, 60 s measurement button; 2.8x and ~7x the bench values, reason unmeasured |
| service `/v1/analyze` | 84 ms server, 109 ms round trip | 15 requests, median, from the PC over the LAN |
| browser WASM | ~265-300 ms detect | page's own CPU path; this service from the page: 80-100 ms |

Pre/post-processing (~21 ms) is the second term after the network (~29 ms): the next cut.

## Build

| what | number | condition |
|---|---|---|
| TensorRT engine build | **14 min 17 s** | retinaface 11 min 30 s + arcface 2 min 47 s, `trtexec --fp16`; power mode unrecorded |

## Wide frames: 640x384 instead of padding

A wide frame can also skip the padding: `build_engines.sh WIDE=1` builds
`retinaface_mnet_v2_640x384.fp16.engine` (from `scripts/export_models.py --wide`, 10080 priors) and
`FaceEngine` sends frames with `w/h >= 1.5` to it, keeping the square one for the rest — absent, the
file changes nothing. On a 640x360 frame (7 rounds x 25 reps, interleaved, box at 10 W) the TensorRT
runner drops **18.05 -> 11.86 ms (-34%)** and `analyze` **29.39 -> 21.44 ms**; load costs **37 MB**.
It is built and wired but **not enabled**: against the 640x640 engine the 512-d embedding lands at
cosine **0.965-0.9996** on real frames, under the 0.995 bar, and the shortfall is measured to be the
shipped square engine's own fp16 noise (it sits 2.8 px / 0.966 from its fp32 graph on the same frame
where the wide engine sits 0.21 px / 0.9996 from its own), not the new canvas.

## Not measured

- Anything at 6 cores or with `jetson_clocks`: all of the above is the 10 W floor, and there
  is no second camera or multi-stream mux run either.
- `nvvideoconvert ! BGR` without `videoconvert` (would move the CPU conversion to the VIC), and
  an hour-long gst session, so rtspsrc recovery is unknown.
