#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$HERE"
export PYTHONPATH="$(dirname "$HERE")${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export SOUP_COMPUTE_BACKEND="${SOUP_COMPUTE_BACKEND:-native}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export DO_NOT_TRACK=1
export TMPDIR=/tmp
export PIP_NO_CACHE_DIR=1
export XDG_CACHE_HOME=/tmp/soup-cache
export HF_HOME=/tmp/soup-cache/huggingface
export HF_XET_CACHE=/tmp/soup-cache/huggingface/xet
export TORCH_HOME=/tmp/soup-cache/torch
export TRITON_CACHE_DIR=/tmp/soup-cache/triton
export TORCHINDUCTOR_CACHE_DIR=/tmp/soup-cache/inductor
export CUDA_CACHE_PATH=/tmp/soup-cache/cuda
export SOUP_STARTUP_REPORT=/tmp/soup-startup.json
export SOUP_STARTED_AT=$(date +%s)
PYTHON=${PYTHON:-python}
"$PYTHON" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Python 3.11-3.13 required"'
if [[ "${SOUP_SKIP_INSTALL:-0}" != 1 ]]; then
  # Kaggle's torchao 0.10 breaks PEFT. Vision/audio wheels from the image may
  # also be tied to a different torch ABI; this is a text-only service.
  "$PYTHON" -m pip uninstall -y torchao torchvision torchaudio
  "$PYTHON" "$HERE/install_runtime.py"
fi
# The server downloads only model assets, sets HF offline in this process and
# every spawned worker, loads one frozen base/device, and warms up before bind.
exec "$PYTHON" -m solution.server
