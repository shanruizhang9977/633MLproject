#!/bin/bash
#SBATCH --job-name=sogclr_train
#SBATCH --account=132702698255
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=sogclr_train_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
bash run_job.sh train
