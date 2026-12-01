#!/usr/bin/env bash
# face-recognition-app: start the service the browser client connects to.
#   ./run.sh                 127.0.0.1:8765, CPU
#   HOST=0.0.0.0 ./run.sh    reachable from other machines (camera / LAN)
#   YUZ_PROVIDERS=CUDAExecutionProvider,CPUExecutionProvider ./run.sh
set -euo pipefail
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then PY="${PY:-.venv/bin/python}"; else PY="${PY:-../../../../.venv/bin/python}"; fi
[ -d models ] && export FRA_MODELS="${FRA_MODELS:-${YUZ_MODELS:-$PWD/models}}"
exec "$PY" -m uvicorn app:app --host "${HOST:-127.0.0.1}" --port "${PORT:-8765}"
