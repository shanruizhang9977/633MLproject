#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
run_args=(train --loss "${SOGCLR_LOSS:-sogclr}" --optimizer "${SOGCLR_OPTIMIZER:-adamw}" --seed "${SOGCLR_SEED:-42}")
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
exec 8>.submit_train.lock
flock 8
source ./grace_env.sh
run_dir=$(python run_experiment.py "${run_args[@]}" --print-run-dir)
job_name="sogclr_$(basename "$run_dir")"
if [[ ${#job_name} -gt 128 ]]; then
    echo "Run name is too long for a Slurm job name: $job_name" >&2
    exit 2
fi
active=$(squeue -h -u "$USER" -n "$job_name" -o '%i|%Z')
while IFS='|' read -r job_id work_dir; do
    if [[ -n $job_id && $work_dir == "$PWD" ]]; then
        echo "Training job $job_id already exists for $run_dir; no duplicate submitted."
        exit 0
    fi
done <<< "$active"
python prepare_data.py --check-archives --mode all
if [[ -f "$run_dir/resume_latest.pth" ]]; then
    python - "$run_dir/resume_latest.pth" <<'PY'
from pathlib import Path
import sys
import torch
p = Path(sys.argv[1])
state = torch.load(p, map_location='cpu', weights_only=False)
required = {'model', 'optimizer', 'scheduler', 'scaler', 'criterion_tensors', 'next_epoch',
            'rng_torch', 'rng_cuda', 'rng_numpy', 'rng_python', 'config'}
if not isinstance(state, dict) or not required.issubset(state):
    raise SystemExit('resume_latest.pth is not a full checkpoint; inspect it before submitting')
if state['config'].get('ita_type') in {'sogclr', 'isogclr_new'} and state.get('criterion_state_version', 1) != 2:
    raise SystemExit('Legacy loss-state checkpoint: use a new run directory for corrected log-space training; old models remain evaluable.')
if state['next_epoch'] >= 30:
    raise SystemExit('All 30 epochs are already complete. Submit evaluate.slurm instead.')
print('Will resume', p, 'at epoch', state['next_epoch'] + 1)
PY
fi
sbatch --job-name="$job_name" "$@" train.slurm
