#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
export PYTHONPATH="$(dirname "$HERE")${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export DO_NOT_TRACK=1
PYTHON=${PYTHON:-python}
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Python 3.11-3.13 required"'
if [[ "${SOUP_SKIP_INSTALL:-0}" != 1 ]]; then
  "$PYTHON" -m pip install --disable-pip-version-check 'pip==25.0.1'
  # Kaggle's torchao 0.10 breaks PEFT. Vision/audio wheels from the image may
  # also be tied to a different torch ABI; this is a text-only service.
  "$PYTHON" -m pip uninstall -y torchao torchvision torchaudio
  if [[ "${SOUP_DEVICES:-auto}" == cpu ]]; then
    "$PYTHON" -m pip install --no-deps 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
    "$PYTHON" -m pip install -r "$HERE/requirements.lock"
  else
    "$PYTHON" -m pip install -r "$HERE/requirements.lock" -r "$HERE/requirements-cuda.lock"
  fi
fi
# The server downloads only model assets, sets HF offline in this process and
# every spawned worker, loads one frozen base/device, and warms up before bind.
exec "$PYTHON" -m solution.server
