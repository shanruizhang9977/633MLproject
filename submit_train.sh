#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 8>.submit_train.lock
flock 8
active=$(squeue -h -u "$USER" -n sogclr_train -o '%i|%Z')
while IFS='|' read -r job_id work_dir; do
    if [[ -n $job_id && $work_dir == "$PWD" ]]; then
        echo "Training job $job_id already exists for $PWD; no duplicate submitted."
        exit 0
    fi
done <<< "$active"
source ./grace_env.sh
python prepare_data.py --check-archives --mode all
if [[ -f output/sogclr_cc3m_g0.8_e30/resume_latest.pth ]]; then
    python - <<'PY'
import torch
p = 'output/sogclr_cc3m_g0.8_e30/resume_latest.pth'
state = torch.load(p, map_location='cpu', weights_only=False)
required = {'model', 'optimizer', 'scheduler', 'scaler', 'criterion_tensors', 'next_epoch',
            'rng_torch', 'rng_cuda', 'rng_numpy', 'rng_python', 'config'}
if not isinstance(state, dict) or not required.issubset(state):
    raise SystemExit('resume_latest.pth is not a full checkpoint; inspect it before submitting')
if state['next_epoch'] >= 30:
    raise SystemExit('All 30 epochs are already complete. Submit evaluate.slurm instead.')
print('Will resume at epoch', state['next_epoch'] + 1)
PY
fi
sbatch "$@" train.slurm
