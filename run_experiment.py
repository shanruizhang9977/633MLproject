from pathlib import Path
import argparse
import os
import subprocess
import sys
from datetime import datetime

root = Path(__file__).resolve().parent
os.chdir(root)
parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['train', 'evaluate'])
args = parser.parse_args()
out = root / 'output' / 'sogclr_cc3m_g0.8_e30'
out.mkdir(parents=True, exist_ok=True)
script = root / 'iSogCLR' / 'bimodal_exps' / 'clip.py'
data_root = Path(os.environ.get('SOGCLR_DATA_ROOT', str(root / 'datasets'))).resolve()
command = [sys.executable, str(script),
    '--data_path', str(data_root), '--ann_path', str(root / 'clip_train'),
    '--train_file', 'cc3m_train_subset.json', '--train_image_root', 'cc3m_subset_100k',
    '--init_model', '--use_amp', '--ita_type', 'sogclr', '--tau_init', '0.01',
    '--sogclr_gamma', '0.8', '--eta_init', '0.03', '--sched', 'cosine',
    '--no-distributed', '--epochs', '30', '--warmup_steps', '500']
if args.mode == 'train':
    command += ['--output_dir', str(out)]
    resume = out / 'resume_latest.pth'
    if resume.is_file():
        print('Resuming from', resume, flush=True)
        command += ['--resume', str(resume)]
    elif list(out.glob('checkpoint_*.pth')):
        backup = out / ('model_only_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        backup.mkdir()
        for path in list(out.glob('checkpoint_*.pth')) + [out / 'args.json', out / 'coco_log.txt']:
            if path.is_file():
                path.rename(backup / path.name)
        print('No full checkpoint: preserved old model-only output in', backup, '; starting at epoch 1.', flush=True)
    else:
        print('No full checkpoint: starting at epoch 1.', flush=True)
else:
    model = out / 'checkpoint_30.pth'
    if not model.is_file():
        sys.exit(f'Final checkpoint not found: {model}. Complete training first.')
    command += ['--output_dir', str(root / 'output/evaluation'), '--evaluate', '--checkpoint', str(model), '--zs_dataset', 'imagenet', '--zs_datafolder', str(data_root / 'imagenet/val')]
print('Running:', ' '.join(command), flush=True)
subprocess.run(command, check=True)
