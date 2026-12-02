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

The models must exist before the package can be built -- they are **not** in the repo and nothing
downloads them automatically. One step, once, on a PC with network and Python 3.11 (see
[docs/models.md](docs/models.md) for where the weights come from):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/export_models.py --wide      # -> ./models/*.static.onnx (~38 MB)
```

Then the package. It **carries the models**, so the target box needs no network for them:

```bash
ARCH=aarch64 FRA_MODELS=./models ./build_appliance.sh   # -> out/face-recognition-app-<ver>-aarch64.run
scp out/face-recognition-app-<ver>-aarch64.run <ssh-host>:~
ssh <ssh-host> 'sudo ./face-recognition-app-<ver>-aarch64.run'
```

A `.run` is a **release artefact**: `build_appliance.sh` refuses to build on a commit that has no
tag, because an artefact named after a bare commit cannot be identified later. Cut one with
`./release.sh v0.1.1`, which tags, builds, verifies the package's own `BUILD-INFO` against HEAD,
writes `SHA256SUMS` and publishes a GitHub release.

The installer puts the code in `/opt/face-recognition-app/releases/<version>/` and points
`current` at it, creates the venv with the system Python (`--system-site-packages`: OpenCV/numpy/
TensorRT come from JetPack), writes `/etc/face-recognition-app/config.json` on first install,
installs and enables `face-recognition-app.service`, and starts it. On a box with no `engines/`
the engines are built once during install (~14 min). A second install is an upgrade: it adds a
release, moves `current`, and leaves `config.json`, `gallery.json`, `zone.json`, `sources.json`,
`metrics/`, `.venv`, `models/` and the engines untouched.

Because the previous release is still on disk, an upgrade can be undone:

```bash
sudo /opt/face-recognition-app/current/deploy/rollback.sh --list
sudo /opt/face-recognition-app/current/deploy/rollback.sh            # back to the previous release
sudo /opt/face-recognition-app/current/deploy/rollback.sh --to <ver> # to a named one
```

Identity data is never part of the package, so a fresh box has none. Putting it back is an
explicit step:

```bash
sudo /opt/face-recognition-app/current/deploy/restore.sh --from ~/backup   # --dry-run to look
```

`restore.sh` writes `gallery.json`/`zone.json`/`sources.json` as 0600 owned by the service user,
merges `metrics/` without replacing newer rows, keeps a box file that is newer than the backup
(unless `--force`), restarts the service and then *polls* `/v1/health` instead of guessing -- a
300-identity gallery takes ~9 s to load, which a fixed sleep reports as a failure. Moving data
out of an older **checkout** instead is `deploy/migrate-existing.sh`, which stops on any
difference between the two sides.

A rollback swaps the symlink and restarts: no rebuild, no data touched. Two rollbacks trade
places. Only the running release and the one it replaced are kept.

`deploy/uninstall.sh` asks before it deletes anything that is the only copy of biometric data on
the box.

On a non-Jetson box the installer flips `service.runner` to `onnx-cpu` by itself; TensorRT is
never attempted where there is no L4T.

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
| `GET /v1/stats` | - | per-route request timing over the last 200 calls: `n`, `mean`, `p50`, `p95`, `max` (ms). Operational telemetry, in memory only -- read it next to the `ms` an analyse route returns to see how much of a request is HTTP and how much is inference |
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

Every `/v1` response also carries `X-Elapsed-Ms`: the time the service spent on the request,
measured around the handler. Compare it with the `ms` in the body (decode + inference). The two
being close means the HTTP layer is not the cost.

Interactive schema at `/docs`. CORS allows localhost origins; `FRA_ORIGINS` (a regex; the old name `YUZ_ORIGINS` still works) adds
another page origin.

uvicorn runs with `--limit-concurrency 8` (installed unit). One process, one GPU and one
TensorRT context per engine mean every `analyze` serialises inside `session.run()`; letting 40
requests in (uvicorn's thread-pool default) only queues work that cannot run in parallel and
grows memory. Above the limit the service answers 503 rather than making callers wait longer.
`MAX_CONCURRENCY` in the unit sets it: a second camera does not raise it, a second GPU would.

## Docs

| file | what |
|---|---|
| [docs/models.md](docs/models.md) | the three ONNX models: where the weights come from, how to export them, why they are not in the repo |
| [docs/setup.md](docs/setup.md) | Jetson from scratch: versions, packages, venv, camera, doctor |
| [docs/architecture.md](docs/architecture.md) | PC vs Jetson runners, the decode path, what stays where |
| [docs/performance.md](docs/performance.md) | measured numbers, each with its condition |
| [docs/troubleshooting.md](docs/troubleshooting.md) | the traps that cost real time |
| [ds/README.md](ds/README.md) | the DeepStream/GStreamer frame path in this folder |
| [client/README.md](client/README.md) | what the page ships and what it deliberately does not |

## Tests

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./tests/run_all.sh          # 4 always run; 2 skip without face images / the uniface package
```

The suite is offline by design: no GPU, no camera, no network, no personal data. Two tests need
things that are deliberately absent from the repo -- face images (`YUZ_FIXTURES`, personal data)
and the `uniface` package (PC-only, used to prove `facecore` matches it) -- and they print `SKIP`
rather than fail. `python3 tests/<name>.py` runs one.
