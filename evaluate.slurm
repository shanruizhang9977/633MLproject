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
#SBATCH --output=logs/sogclr_eval_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
run_args=(--loss "${SOGCLR_LOSS:-sogclr}" --optimizer "${SOGCLR_OPTIMIZER:-adamw}" --seed "${SOGCLR_SEED:-42}")
[[ -n ${SOGCLR_RUN_NAME:-} ]] && run_args+=(--run-name "$SOGCLR_RUN_NAME")
[[ -n ${SOGCLR_RUN_DIR:-} ]] && run_args+=(--run-dir "$SOGCLR_RUN_DIR")
[[ -n ${SOGCLR_LR:-} ]] && run_args+=(--lr "$SOGCLR_LR")
[[ -n ${SOGCLR_WEIGHT_DECAY:-} ]] && run_args+=(--weight-decay "$SOGCLR_WEIGHT_DECAY")
[[ -n ${SOGCLR_MOMENTUM:-} ]] && run_args+=(--momentum "$SOGCLR_MOMENTUM")
[[ -n ${SOGCLR_ETA_INIT:-} ]] && run_args+=(--eta-init "$SOGCLR_ETA_INIT")
[[ -n ${SOGCLR_BETA_U:-} ]] && run_args+=(--beta-u "$SOGCLR_BETA_U")
[[ -n ${SOGCLR_GAMMA:-} ]] && run_args+=(--gamma "$SOGCLR_GAMMA")
[[ -n ${SOGCLR_GAMMA_FINAL:-} ]] && run_args+=(--gamma-final "$SOGCLR_GAMMA_FINAL")
[[ -n ${SOGCLR_GAMMA_SCHEDULE:-} ]] && run_args+=(--gamma-schedule "$SOGCLR_GAMMA_SCHEDULE")
bash run_job.sh evaluate "${run_args[@]}"
