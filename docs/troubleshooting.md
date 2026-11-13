# Troubleshooting

Each entry is a trap that actually cost time here, with the symptom you would see.

## Missing GStreamer elements

`no element "h264parse"`, `no element "fpsdisplaysink"` -- this image ships `plugins-base`,
`-good` and `-ugly`, not `plugins-bad`, and it cannot be installed. The pipelines in `ds/` use
neither: `rtph264depay` already emits `byte-stream`, which `nvv4l2decoder` accepts, and fps
comes from a buffer probe in `ds/scripts/meter.py`. `doctor.sh` reports both as INFO.

## `sources.json` mode

It holds a camera password. `deploy.sh` never copies it -- create it on the box with
`umask 077`. Mode 664 is a leak surface, so `doctor.sh` fails on it. A crash can leave
`/tmp/yuz-ds*.gst` behind, which carries the credentialed URL too.

## Password characters in the RTSP URL

A password with `@`, `:` or `/` in it splits a single-file RTSP URL in the wrong place, and
the source then fails to open with a plain connection error. Put the URL without credentials
in `sources.json` and give `user`/`password` as separate keys: the service percent-encodes
them for you. If you do paste a whole URL, percent-encode the password yourself.

## Engines are device and TensorRT specific

An engine built on another box, or before a JetPack/TensorRT change, fails to load or returns
garbage. Rebuild with `build_engines.sh` (~14 min at 10 W). `YUZ_ENGINES` (default
`./engines`), `YUZ_PRECISION` (default `fp16`).

## Never deploy while engines build

`deploy.sh` rsyncs with `--delete` into the tree holding `engines/` and rewrites the venv. Run
it before or after the build, never during, and stop a service running from `engines/`. The
same `--delete` removes box-side files not in the exclude list: `sources.json` survives only
because it is excluded, so a new one belongs there too.

## `nvpmodel -q` fails on this board

It prints `NVPM ERROR` / `VDDIN_OC_LIMIT` / a permission error on `emc_iso_cap`, and `tail -1`
then reads an error line as the mode. Read the power mode from `/var/lib/nvpmodel/status`
(`pmode:0005`) and take the name from `nvpmodel -q | grep -m1 'NV Power Mode'`.

## `CAP_GSTREAMER` will not open although gst-launch works

`cannot allocate memory in static TLS block`, or a pipeline that fails once `uvicorn` is
imported: `libGLdispatch` must load before numpy claims that space. `source.py` calls
`gst_tls.preload()` before cv2; a new entry point must do the same (or `LD_PRELOAD` it).

## ONNX Runtime gives you the CPU provider only

`pip install onnxruntime` ships the CPU provider only, and `onnxruntime-gpu` is not the path on
a Jetson (TensorRT engines are). `/v1/health` reports what loaded; `CPUExecutionProvider` means
that venv has no provider package -- check with
`.venv/bin/python -c "import onnxruntime;print(onnxruntime.get_available_providers())"`.

## Small ones

- `run.sh` needs `./.venv/bin/python` or `PY=`; its fallback path only resolves in the
  original tree. The page is served only if `client/index.html` exists, else `GET /` is 404.
