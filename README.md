# face-recognition-app

A small, near-stateless face service: RetinaFace (detect) + ArcFace (embed) behind a handful of
HTTP routes, plus the browser page that drives them. The threshold and the door lists stay in
the page -- matching runs there, and the service can be restarted or duplicated at will. The
three things it does store are box-local: the recognition zone (polygon + closeness threshold,
`zone.json`) -- door geometry, not identity, and every client must see the same one (log 0340);
the gallery (`gallery.json`, 0o600, log 0349) -- identity vectors whose ONLY storage is the box:
the page keeps nothing locally, pulls on every connect, pushes every mutation; a stale tab
cannot flatten a newer enrollment (the server rejects it by version);
and the metrics log (`metrics/metrics-<day>.jsonl`, log 0343) -- the page's own
decision/vote/feedback rows, which carry identity names and therefore never leave the box. It
runs on the CPU of any PC through ONNX Runtime, or on a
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
   FRA_MODELS=./models FRA_CLIENT_SRC=./client ./deploy.sh <ssh-host>
   ```
   (the two variables point `deploy.sh` at the folders in this repo)
3. **Engines**, on the box, once (measured 14 min 17 s; the power mode of that run was not recorded):
   ```bash
   ssh <ssh-host> 'cd ~/face-recognition-app && ./build_engines.sh'
   ```
4. **Camera file**, on the box, private mode:
   ```bash
   ssh <ssh-host> 'cd ~/face-recognition-app && umask 077 && cp sources.example.json sources.json'
   # then edit sources.json: RTSP URL without credentials, user, password
   ```
5. **Run**:
   ```bash
   ssh <ssh-host> 'cd ~/face-recognition-app && FRA_RUNNER=tensorrt FRA_DECODER=gst HOST=0.0.0.0 ./run.sh'
   ```
6. **Open** `http://<jetson-ip>:8765/` -- that process serves the page, which selects the
   backend by itself.

## Appliance install (no git, no rsync, no manual steps)

`./build_appliance.sh` produces one self-extracting installer:

```bash
ARCH=aarch64 FRA_MODELS=./models ./build_appliance.sh   # -> out/face-recognition-app-<ver>-aarch64.run
scp out/face-recognition-app-<ver>-aarch64.run <ssh-host>:~
ssh <ssh-host> 'sudo ./face-recognition-app-<ver>-aarch64.run'
```

The installer copies the code to `/opt/face-recognition-app`, creates the venv with the system
Python (`--system-site-packages`: OpenCV/numpy/TensorRT come from JetPack), writes
`/etc/face-recognition-app/config.json` on first install, installs and enables
`face-recognition-app.service`, and starts it. On a box with no `engines/`, the unit's
`ExecStartPre` builds them once (~14 min) before the service comes up. A second install is an
upgrade: `config.json`, `gallery.json`, `zone.json`, `sources.json`, `metrics/` and any built
engines are left alone. `deploy/uninstall.sh` asks before it deletes anything that is the only
copy of biometric data on the box.

On a non-Jetson box the installer flips `service.runner` to `onnx-cpu` by itself; TensorRT is
never attempted where there is no L4T.

### Many boxes: one image, per-box identity

An image cannot carry a hostname or camera passwords, so it does not try. Each box reads a JSON
file named after its board serial from a USB stick at first boot and applies its own identity
(hostname, cameras, thresholds, zone):

```bash
./build_appliance.sh --with-wheels --with-engines --provision   # a fleet image
sudo face-recognition-app-firstboot.sh --serial                 # which box is this
sudo face-recognition-app-firstboot.sh --identity kapi01.json --dry-run
```

The identity file is never deleted (one stick provisions a batch) and a mismatched serial is
refused; a box with no identity file keeps the image defaults. Full shape of the file, the
search paths and the failure behaviour: `docs/provisioning.md`.

What this does not do: it does not flash the board (that is NVIDIA's `massflash` / `flash.sh`
on a flash host) and it does not enrol faces (each box enrols its own, by contract).

### Moving data from an older checkout

The installer never moves identity data -- `gallery.json`, `sources.json`, `zone.json` and
`metrics/` are the only copies on the box, and a program upgrade must not be able to lose them.
If you already ran this service from a checkout (say `~/face-recognition-app`), bring the data
forward once:

```bash
sudo /opt/face-recognition-app/deploy/migrate-existing.sh ~/face-recognition-app --dry-run
sudo /opt/face-recognition-app/deploy/migrate-existing.sh ~/face-recognition-app
```

It compares every file on both sides and **stops on any difference** (it never picks a winner),
copies what exists only in the old tree, verifies again, and then replaces the old files with
symlinks into the prefix: one copy, two names, no divergence later. `--dry-run` prints what it
would do.

## Configuration

`/etc/face-recognition-app/config.json` (`config.example.json` in the repo) is the one file an
operator edits. Environment variables win over it, every knob has two names -- `FRA_*` and the
legacy `YUZ_*` -- and a missing or malformed file is not fatal: the service logs one line and
runs on env + defaults, so a bad config never takes the door down.

```json
{ "service": {"runner": "tensorrt", "port": 8765},
  "recognition": {"threshold": 0.4024, "pad_enabled": true} }
```

`threshold` and `pad_threshold` are still measured on this rig (`scripts/pad_probe.py`,
`scripts/metrics_report.py`); the config only pins them.

CPU-only on a PC instead of 2-5: `./run.sh` then open `http://127.0.0.1:8765/`.

## Routes

| route | in | out |
|---|---|---|
| `GET /v1/health` | - | `engine_id`, `embedding_size`, `runner`, `providers`, `runners` |
| `POST /v1/detect` | `image`, `threshold` | `faces[{bbox, kps[5][2], score}]` in image pixels |
| `POST /v1/embed` | `image`, `kps` (JSON 5x2) | `embedding[512]`, L2-normalised |
| `POST /v1/analyze` | `image`, `threshold` | detect + `embedding` per face, one round trip |
| `GET /v1/sources`, `/v1/sources/{name}/frame` | - | camera names/status, then a JPEG frame |
| `POST /v1/sources/{name}/analyze` | `after`, `threshold`, `fmt=bin` | analyse the source's newest frame; `fmt=bin` = compact binary (`wire.py`, float16 embedding) |
| `GET /v1/sources/{name}/stream`, `/video` | `threshold`, `fmt`; `q`, `w`, `fps` | long-lived responses: pushed results (u32 length + `wire.py` result) and the picture at an adjustable quality/width/fps |
| `GET /v1/zone`, `POST /v1/zone` | -; `{pts, on, minH}` | the recognition zone: `pts` = >=3 `[x,y]` pairs normalised 0-1 (null = none), `on` = filter switch, `minH` = 1-80 (% face-box height); stored in `zone.json`, atomic write |
| `POST /v1/metrics` | one JSON object | append verbatim to `metrics/metrics-<day>.jsonl`; the page's decision/vote/feedback rows; 422 non-dict, 413 over 16 KB; analysis happens on the box, never here |
| `POST /v1/metrics/frame` | JPEG + form fields | debug frame, written `metrics/frames/<day>/f<ref>.jpg` (0o600; ref = the vote row's ts, digits only); 422 non-JPEG/bad ref, 413 over 1 MB; identity images stay on the box |
| `GET /v1/gallery` | `?set=` | the stored gallery payload for one engine set, or null (the box is the gallery's single source of truth, log 0348) |
| `POST /v1/gallery` | `{set, version, payload}` | store one set's gallery, last-write-wins by version (a stale device cannot flatten a newer enrollment); 422 bad set/version/payload, 413 over 16 MB; `gallery.json`, 0o600, box-local identity data |

Interactive schema at `/docs`. CORS allows localhost origins; `FRA_ORIGINS` (a regex; the old name `YUZ_ORIGINS` still works) adds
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
