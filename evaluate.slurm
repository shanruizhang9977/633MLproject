#!/bin/bash
#SBATCH --job-name=sogclr_eval
#SBATCH --account=132702698255
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=sogclr_eval_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
test -f output/sogclr_cc3m_g0.8_e30/checkpoint_30.pth
bash run_job.sh evaluate
