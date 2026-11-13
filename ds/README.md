# ds — DeepStream hardware path for the camera frames

Today RTSP frames reach the model late: decode, resize and JPEG all happen on the CPU
(OpenCV/FFmpeg in `source.py`). This folder is the DeepStream/GStreamer alternative:
decode + convert on the GPU (NVDEC / VIC) instead.

Scope right now: **generator + runner**. The generator turns a camera name into a `.gst` file;
the runner executes it on the Jetson over ssh.

## Runner

    scripts/pipeline.sh <name> [seconds]

Native on the Jetson via ssh (`YUZ_HOST`, default `jetson-nx`). Docker is not used: the
device user is not in the docker group, and DS 6.3 + `gst-launch-1.0` work natively.
All three variants have run on the box: `decode` and `mux` saturate a 25 fps camera, and
`appsink` hands a 640x360 BGR frame to Python for 0.50 ms. Handing those frames to a real
consumer is not wired up yet.

## Layout

    scripts/make_gst.sh   camera name -> gst/<name>.gst
    scripts/pipeline.sh   run gst/<name>.gst on the Jetson, summarise fps
    gst/                  generated one-line pipelines (git-ignored, mode 600)
    config/               DeepStream config files, when needed

## Three variants (DeepStream 6.3 / L4T element names, 1080p H.264 source)

| variant   | pipeline end                                   | use                        |
|-----------|-----------------------------------------------|----------------------------|
| `decode`  | `fpsdisplaysink` -> `fakesink`                 | measure decode throughput   |
| `mux`     | `nvstreammux` -> `fpsdisplaysink` -> `fakesink`| prove the batch path works  |
| `appsink` | `video/x-raw,format=BGR` -> `appsink name=sink`| hand frames to Python |

## Generate

    YUZ_SOURCES=/path/to/sources.json ./scripts/make_gst.sh <name> <camera> <variant> [WxH]

`<camera>` is a key of `sources.json` (same file `source.py` reads; default
`$YUZ_SOURCES`, else `../sources.json` relative to this folder). Values may be a URL
string or `{"url","user","password"}`; credentials are percent-encoded exactly as
`source.py` does. Size defaults to `640x360`.

The script prints the pipeline **masked** (`rtsp://***:***@host`). Run it with
`gst-launch-1.0 -v $(cat gst/<name>.gst)` to see the `fpsdisplaysink` lines.

## Warning

`gst/*.gst` contains the camera URL **with credentials in plain text**. The folder is
git-ignored on purpose and the files are written mode 600; do not copy them into reports,
logs or shares.

## Known limitation

`gst-launch-1.0` takes the pipeline as command-line arguments, so while `pipeline.sh` runs,
the credentialed URL is visible in `ps` to other users of the box. Accepted on this
single-user box; the uploaded file itself is removed after the run.
