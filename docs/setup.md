# Setup on a Jetson Xavier NX

Native, no Docker. Versions this was built and measured on; another TensorRT or GPU means the
engines get rebuilt and nothing else.

| component | version |
|---|---|
| L4T / JetPack | R35.6.5, kernel 5.10.216-tegra / 5.1.6 |
| TensorRT / CUDA / DeepStream | 8.5.2.2 (cuda11.4) / 11.4 / 6.3.0 |
| GStreamer | 1.16.3, plugins base/good/ugly -- **bad is absent** |
| OpenCV / Python | 4.5.4 with GStreamer / 3.8.10 aarch64 |

## 1. Flash

SDK Manager on a PC, *Jetson Xavier NX Developer Kit*, **L4T R35.6.5 / JetPack 5.1.6**, with
"Runtime", CUDA, TensorRT and **DeepStream 6.3** ticked; `nvidia-jetpack` is not needed.

```bash
ssh <ssh-host> 'cat /etc/nv_tegra_release; dpkg -l tensorrt deepstream-6.3 | tail -2'
sudo apt install -y python3.8-venv python3-pip rsync      # on the box
```

## 2. SSH alias

`~/.ssh/config` on the PC: `Host <ssh-host>`, `HostName <jetson-ip>`, `User <user>`. Scripts
assume `$HOME/face-recognition-app` on the box; the user name is free.

## 3. Deploy from the PC

```bash
python3 scripts/export_models.py   # once, on the PC: ./models/*.static.onnx
FRA_MODELS=./models FRA_CLIENT_SRC=./client ./deploy.sh <ssh-host>
```

`deploy.sh` keeps `sources.json`, `engines/`, `models/` and `client/` out of the tree sync,
copies `models/` and `client/` separately and rebuilds a half-made venv; the two variables
point it at this repo's folders instead of the old development paths. Pinned pips
(`requirements-jetson.txt`): fastapi 0.115.14, uvicorn 0.33.0, python-multipart 0.0.20,
onnxruntime 1.19.2; numpy/OpenCV from the system.

## 4. TensorRT engines -- built on the box, never copied

```bash
ssh <ssh-host> 'cd ~/face-recognition-app && ./build_engines.sh'   # FP16 default, PRECISION=fp32 for the other
```

Measured 14 min 17 s total (retinaface 11 min 30 s, arcface 2 min 47 s) with `trtexec` from
`/usr/src/tensorrt/bin`; output `engines/{retinaface,arcface}.fp16.engine` (7.1 + 7.8 MB) and a
`.log` each. An engine is bound to the GPU and TensorRT version that made it, so an image
change means a rebuild, not a copy. The build pegs the GPU: do not run `deploy.sh` (it rsyncs
into a live tree) or the service from `engines/` while it runs.

## 5. Camera settings that matter

The page polls JPEG frames, so the camera only has to deliver a stable H.264 stream:

| setting | value |
|---|---|
| encoding | H.264, Smart Codec off, CBR, 25 fps |
| streams | main 1080p 4096 kbps, sub 640x480 1024 kbps |
| I-frame interval | 50 (25 halves recovery time after a loss) |

Set on the camera's own page; nothing here configures it. Either stream works: the sub stream
is cheaper to decode, 1080p keeps small faces usable -- 1080p is the measured one.

## 6. `sources.json`

On the machine that runs the service, mode 600, never committed, never sent to the page.

```json
{"kapi1": {"url": "rtsp://192.168.1.x:554/stream1", "user": "USER", "password": "PASSWORD"}}
```

```bash
ssh <ssh-host> 'cd ~/face-recognition-app && umask 077 && cp sources.example.json sources.json'
```

`GET /v1/sources` returns names and status only. `FRA_SOURCES` points elsewhere;
`FRA_DECODER=gst` switches capture to the NVDEC pipeline, `FRA_DS_SIZE` (code default `640x360`, `config.example.json` ships `1280x720` since log 0411: at 640x360 the face reaches PAD as ~17x24 px)
sets where it scales.

## 7. Pre-flight check

```bash
ds/scripts/doctor.sh <ssh-host>     # exit code = number of FAILs, 0 = ready
```

Read-only on the box: one ssh, PASS/FAIL/WARN per prerequisite, `sources.json` only
`test -f`'d and `stat`'d. Run it before the first start and after an image change.

## Appliance install (preferred on a box that must survive reboots)

The package carries the models, so they must be produced first -- once, on a PC with network and
Python 3.11. See [models.md](models.md); in short:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/export_models.py --wide                # -> ./models/*.static.onnx
```

Then, on the PC:

```bash
ARCH=aarch64 FRA_MODELS=./models ./build_appliance.sh          # -> out/*.run (~89 MB with wheels)
scp out/face-recognition-app-*-aarch64.run <ssh-host>:~
ssh <ssh-host> 'sudo ./face-recognition-app-*-aarch64.run'
```

`install.sh` runs in nine named steps (`platform`, `service port`, `files`, `config`,
`operator data`, `python environment`, `inference engines`, `service`, `check`) and proves the
result before it reports success: `/v1/health` `ok`, the camera count, the identity count. A box
with nothing on it installs end to end; an empty gallery and an empty camera list are a valid
start, and the operator adds cameras and enrols from the page.

Two things the installer deliberately does **not** do: move existing identity data (use
`deploy/migrate-existing.sh`, it stops on any difference) and delete anything on uninstall
(`uninstall.sh` asks).

Rebuilding engines is a manual step (`./build_engines.sh`, ~14 min on an NX); they are bound to
the board and the TensorRT version. The installer builds them when `engines/` is empty, before
it enables the unit -- a 15-minute `ExecStartPre` used to make `systemctl restart` look hung.
