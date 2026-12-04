#!/usr/bin/env bash
set -euo pipefail
mode=${1:?Usage: bash run_job.sh train|evaluate}
cd "$(dirname "$0")"
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo 'Submit a Slurm GPU job; this script must not run on a login node.' >&2
    exit 1
fi
source ./grace_env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
if [[ $mode == train ]]; then
    mkdir -p output/sogclr_cc3m_g0.8_e30
    exec 9>output/sogclr_cc3m_g0.8_e30/.training.lock
    flock -n 9 || { echo 'Another training process holds the output lock.' >&2; exit 1; }
fi
python -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU available"; assert torch.cuda.device_count() == 1; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
echo "Job $SLURM_JOB_ID on $(hostname); mode=$mode"
# Small image files live on the compute node, outside the shared inode quota.
job_tmp=${TMPDIR:-/tmp/job.$SLURM_JOB_ID}
mkdir -p "$job_tmp"
local_root=$(mktemp -d "$job_tmp/sogclr.XXXXXXXX")
trap 'rm -rf -- "$local_root"' EXIT
export SOGCLR_DATA_ROOT="$local_root/datasets"
python prepare_data.py --mode "$mode" --data-root "$SOGCLR_DATA_ROOT"
python run_experiment.py "$mode"
