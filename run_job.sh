#!/usr/bin/env bash
set -euo pipefail
mode=${1:?Usage: bash run_job.sh train|evaluate}
shift
cd "$(dirname "$0")"
if [[ -z ${SLURM_JOB_ID:-} ]]; then
    echo 'Submit a Slurm GPU job; this script must not run on a login node.' >&2
    exit 1
fi
source ./grace_env.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
run_dir=$(python run_experiment.py "$mode" "$@" --print-run-dir)
log_dir=$(python run_experiment.py "$mode" "$@" --print-log-dir)
mkdir -p "$run_dir" "$log_dir"
if [[ $mode == train ]]; then
    exec 9>"$run_dir/.training.lock"
    flock -n 9 || { echo 'Another training process holds the output lock.' >&2; exit 1; }
fi
exec > >(tee -a "$log_dir/slurm_${mode}_${SLURM_JOB_ID}.log") 2>&1
python -c 'import torch; assert torch.cuda.is_available(), "No CUDA GPU available"; assert torch.cuda.device_count() == 1; print("GPU:", torch.cuda.get_device_name(0), flush=True)'
echo "Job $SLURM_JOB_ID on $(hostname); mode=$mode; run_dir=$run_dir"
# Small image files live on the compute node, outside the shared inode quota.
job_tmp=${TMPDIR:-/tmp/job.$SLURM_JOB_ID}
mkdir -p "$job_tmp"
local_root=$(mktemp -d "$job_tmp/sogclr.XXXXXXXX")
trap 'rm -rf -- "$local_root"' EXIT
export SOGCLR_DATA_ROOT="$local_root/datasets"
python prepare_data.py --mode "$mode" --data-root "$SOGCLR_DATA_ROOT"
python run_experiment.py "$mode" "$@"
