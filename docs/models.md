# Getting the local dependencies (nothing here is in the repo)

A clean clone cannot build a `.run` or run the tests until a few things that are **deliberately**
absent have been produced or pointed at. This page is the whole list, so nobody has to reverse it
out of an error message.

| what | needed by | how to get it | in the repo? |
|---|---|---|---|
| **ONNX models** (`models/*.static.onnx`, ~38 MB) | `build_appliance.sh`, `release.sh`, `deploy.sh`, the service | `scripts/export_models.py` -- downloads weights via `uniface`, pins the shape | no (`models/` git-ignored) |
| face images for the two image tests | `tests/test_api.py`, `tests/test_facecore.py` | your own folder + `YUZ_FIXTURES=<dir>` | **never** (personal data) |
| `uniface` package | `scripts/export_models.py`, `tests/test_facecore.py` | `pip install -r requirements.txt` -- **3.11 only**, it publishes no 3.8 build | no (a PC-only dependency) |
| makeself | `build_appliance.sh` | fetched automatically into `.tools/`, pinned to `release-2.7.1` | no (downloaded once) |
| `engines/*.engine` | the running service on a Jetson | `build_engines.sh`, **on the box** (~14 min) | **never** (bound to the board) |
| camera credentials (`sources.json`) | the running service | the camera's own page; `sources.example.json` shows the shape | **never** |

Only the first row needs the network. The rest either ship inside the package (models are
copied into it), are built on the target (engines), or are the operator's own data (cameras,
face images).

## The ONNX models

The service loads three ONNX models. None of them is stored in this repository, and neither is
anything that downloads them automatically.

## Why they are not in the repo

`models/` is git-ignored. The weights belong to the `uniface` project (MIT), are downloaded into
`~/.uniface/models` by that package, and are then re-exported with a fixed input shape by
`scripts/export_models.py`. Shipping them here would mean redistributing somebody else's weights
in a repository, and pinning a copy that can drift from the package's own checksums.

## What is needed, and where it comes from

| file | shape | made by | original weights |
|---|---|---|---|
| `models/retinaface_mnet_v2.static.onnx` | `(1,3,640,640)` | `scripts/export_models.py` | `RetinaFaceWeights.MNET_V2` |
| `models/arcface_mnet.static.onnx` | `(1,3,112,112)` | `scripts/export_models.py` | `ArcFaceWeights.MNET` |
| `models/retinaface_mnet_v2_640x384.static.onnx` | `(1,3,384,640)` | `scripts/export_models.py --wide` | same as above |

The originals are fetched by the `uniface` package, which tries the GitHub release URL first and
the Hugging Face mirror second:

```
https://huggingface.co/yakhyo/uniface-weights/resolve/main/<model>.onnx
```

They land in `~/.uniface/models/`. That cache holds **many** models (525 MB here) because
`uniface` is a general library; this service uses only `retinaface_mnet_v2.onnx` (12 MB) and
`arcface_mnet.onnx` (13 MB) from it.

**This step needs the network once.** Everything after it does not.

## Producing them

On a PC with Python 3.11. The Jetson runs 3.8 and `uniface` publishes no build for it, so this
step cannot run on the box -- which is also why CI installs the export dependencies under 3.11
and the runtime ones under 3.8 (`requirements.txt` vs `requirements-runtime.txt`):

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # fastapi, uvicorn, onnx, uniface
.venv/bin/python scripts/export_models.py            # -> ./models/*.static.onnx
# .venv/bin/python scripts/export_models.py --wide   # adds the 640x384 variant
```

What the script does, and why it is a separate step: the shipped weights have **dynamic**
dimensions, and TensorRT (and `trtexec` in particular) wants the input pinned. The script pins
it, then proves the pin changed nothing -- it runs a random tensor through both graphs and
requires a bit-identical result before it writes the file. It prints the `sha256` and the tensor
facts of each output.

Runtime: under a minute. Disk: ~38 MB for the three files.

## Where they have to be

- **`./deploy.sh` install:** pass the folder, `FRA_MODELS=./models ./deploy.sh <host>`.
- **`.run` appliance build:** pass the folder, `FRA_MODELS=./models ARCH=aarch64 ./build_appliance.sh`.
  The models are **copied into the package**, so the target box needs no network for them.
- **`release.sh`:** reads `FRA_MODELS` too; it refuses to build if a model is missing rather
  than producing a package that cannot start.

The default is `./models`, so a plain `./release.sh v0.1.1` works when the export wrote there.

## On a box that already has them

`install.sh` copies `models/*.onnx` into `<prefix>/models/`. A re-install leaves an **existing**
`models/` alone only for files the new payload does not carry; the payload's copies win. That is
deliberate: the models must match the code that was built with them.

## If the download fails

`uniface` raises with the URL it tried. Two usual causes: no network on the build machine, or a
proxy that blocks `huggingface.co`. The export is the only networked step; the `.run` it produces
carries the result, so the target box never downloads anything.

## Verifying

```bash
.venv/bin/python scripts/export_models.py --out /tmp/x   # prints sha256 + facts per model
sha256sum models/*.static.onnx
```

Compare the two: the script's own output is the reference, because it computed the file in the
same run.
