#!/bin/bash
#SBATCH --job-name=sogclr_verify
#SBATCH --account=132702698255
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --output=logs/sogclr_verify_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source ./grace_env.sh
module load WebProxy
export HF_HUB_DISABLE_XET=1
python -m pip check
SOGCLR_TEST_DEVICE=cuda python -m unittest discover -s iSogCLR/bimodal_exps -p 'test_log_contrastive.py' -v
python prefetch_models.py
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
job_tmp=${TMPDIR:-/tmp/job.$SLURM_JOB_ID}
mkdir -p "$job_tmp"
local_root=$(mktemp -d "$job_tmp/sogclr_verify.XXXXXXXX")
trap 'rm -rf -- "$local_root"' EXIT
export SOGCLR_DATA_ROOT="$local_root/datasets"
python prepare_data.py --data-root "$SOGCLR_DATA_ROOT"
python verify_resume.py fresh
python verify_resume.py resume
python verify_resume.py reject-model-only
python verify_resume.py fresh --loss isogclr_new
python verify_resume.py resume --loss isogclr_new
python verify_resume.py reject-model-only --loss isogclr_new
printf 'GPU, dataset and full-resume validation passed on %s\n' "$(hostname)" > validation/READY
echo 'VERIFICATION COMPLETE'
