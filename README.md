# yuz-uniface-api

A small, stateless face service: RetinaFace (detect) + ArcFace (embed) behind a handful of
HTTP routes, plus the browser page that drives them. The gallery, the threshold and the door
policy stay in the page -- the service holds no identity, writes nothing and can be
restarted or duplicated at will. It runs on the CPU of any PC through ONNX Runtime, or on a
Jetson Xavier NX through TensorRT engines built on that box.

Measured on: one Jetson Xavier NX (JetPack 5.1.6 / L4T R35.6.5, TensorRT 8.5.2.2, DeepStream
6.3, GStreamer 1.16.3), power mode `MODE_10W_DESKTOP`, 4 of 6 cores, no `jetson_clocks`; the
PC side on CPU only. Every number, with its condition, is in
[docs/performance.md](docs/performance.md).

## Quickstart

Step 1 runs on a PC with Python 3.11, from the project root. Steps 2-6 target the Jetson,
written as `<ssh-host>` (an alias from `~/.ssh/config`, see [docs/setup.md](docs/setup.md)).

1. **Static models**, once, Python 3.11 (weights land in the `uniface` cache, never in the repo):
   ```bash
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   .venv/bin/python scripts/export_models.py   # -> ./models/*.static.onnx
   ```
2. **Deploy** the service, those models and `client/`:
   ```bash
   YUZ_MODELS=./models YUZ_CLIENT_SRC=./client ./deploy.sh <ssh-host>
   ```
   (the two variables point `deploy.sh` at the folders in this repo)
3. **Engines**, on the box, once (measured 14 min 17 s; the power mode of that run was not recorded):
   ```bash
   ssh <ssh-host> 'cd ~/yuz-uniface-api && ./build_engines.sh'
   ```
4. **Camera file**, on the box, private mode:
   ```bash
   ssh <ssh-host> 'cd ~/yuz-uniface-api && umask 077 && cp sources.example.json sources.json'
   # then edit sources.json: RTSP URL without credentials, user, password
   ```
5. **Run**:
   ```bash
   ssh <ssh-host> 'cd ~/yuz-uniface-api && YUZ_RUNNER=tensorrt YUZ_DECODER=gst HOST=0.0.0.0 ./run.sh'
   ```
6. **Open** `http://<jetson-ip>:8765/` -- that process serves the page, which selects the
   backend by itself.

CPU-only on a PC instead of 2-5: `./run.sh` then open `http://127.0.0.1:8765/`.

## Routes

| route | in | out |
|---|---|---|
| `GET /v1/health` | - | `engine_id`, `embedding_size`, `runner`, `providers`, `runners` |
| `POST /v1/detect` | `image`, `threshold` | `faces[{bbox, kps[5][2], score}]` in image pixels |
| `POST /v1/embed` | `image`, `kps` (JSON 5x2) | `embedding[512]`, L2-normalised |
| `POST /v1/analyze` | `image`, `threshold` | detect + `embedding` per face, one round trip |
| `GET /v1/sources`, `/v1/sources/{name}/frame` | - | camera names/status, then a JPEG frame |

Interactive schema at `/docs`. CORS allows localhost origins; `YUZ_ORIGINS` (a regex) adds
another page origin.

## Docs

| file | what |
|---|---|
| [docs/setup.md](docs/setup.md) | Jetson from scratch: versions, packages, venv, camera, doctor |
| [docs/architecture.md](docs/architecture.md) | PC vs Jetson runners, the decode path, what stays where |
| [docs/performance.md](docs/performance.md) | measured numbers, each with its condition |
| [docs/troubleshooting.md](docs/troubleshooting.md) | the traps that cost real time |
| [ds/README.md](ds/README.md) | the DeepStream/GStreamer frame path in this folder |
| [client/README.md](client/README.md) | what the page ships and what it deliberately does not |
