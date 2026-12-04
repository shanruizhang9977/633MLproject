#!/usr/bin/env bash
# Source this file from setup/compute jobs; never use another project's venv.
module purge
module load GCCcore/13.2.0 Python/3.11.5
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
export PYTHONUNBUFFERED=1
export PIP_CACHE_DIR="/scratch/user/$USER/PIP_CACHE"
export HF_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/cache/torch"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
mkdir -p "$HF_HOME" "$TORCH_HOME"
