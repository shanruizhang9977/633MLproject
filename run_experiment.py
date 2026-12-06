from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

root = Path(__file__).resolve().parent
os.chdir(root)

parser = argparse.ArgumentParser()
parser.add_argument('mode', choices=['train', 'evaluate'])
parser.add_argument('--loss', choices=['clip', 'cyclip', 'vicreg', 'sogclr', 'isogclr_new', 'onlineclr'],
                    default='sogclr', help='implemented loss to train (default: sogclr)')
parser.add_argument('--optimizer', choices=['adamw', 'adam', 'sgd'], default='adamw',
                    help='optimizer experiment to run (default: adamw)')
parser.add_argument('--seed', type=int, default=42, help='training seed (default: 42)')
parser.add_argument('--lr', type=float, default=None,
                    help='override the optimizer-specific starting learning rate')
parser.add_argument('--weight-decay', type=float, default=None,
                    help='override the optimizer-specific weight decay')
parser.add_argument('--momentum', type=float, default=0.9,
                    help='SGD momentum (default: 0.9)')
parser.add_argument('--gamma', type=float, default=0.8,
                    help='initial SogCLR gamma (default: 0.8)')
parser.add_argument('--gamma-final', type=float, default=0.2,
                    help='final/minimum gamma for a cosine schedule (default: 0.2)')
parser.add_argument('--gamma-schedule', choices=['fixed', 'cosine'], default='fixed',
                    help='SogCLR gamma schedule (default: fixed)')
parser.add_argument('--run-name', default='',
                    help='optional readable name under runs/; otherwise generated from the configuration')
parser.add_argument('--run-dir', type=Path, default=None,
                    help='explicit run directory; use this to resume a legacy run')
parser.add_argument('--print-run-dir', action='store_true',
                    help='print the resolved run directory and exit without changing it')
args = parser.parse_args()

optimizer_configs = {
    'adamw': {'opt': 'adamW', 'lr': 2e-4, 'weight_decay': 0.02},
    'adam': {'opt': 'adam', 'lr': 2e-4, 'weight_decay': 0.02},
    'sgd': {'opt': 'sgd', 'lr': 3e-2, 'weight_decay': 1e-4},
}
optimizer = optimizer_configs[args.optimizer]
lr = args.lr if args.lr is not None else optimizer['lr']
weight_decay = args.weight_decay if args.weight_decay is not None else optimizer['weight_decay']
gamma_losses = {'sogclr', 'isogclr_new', 'onlineclr'}
if args.gamma != 0.8 and args.loss not in gamma_losses:
    parser.error('--gamma only applies to SogCLR-family losses')
if args.gamma_schedule != 'fixed' and args.loss != 'sogclr':
    parser.error('--gamma-schedule cosine is currently implemented for sogclr only')
if not 0.0 < args.gamma <= 1.0 or not 0.0 < args.gamma_final <= 1.0:
    parser.error('--gamma and --gamma-final must be in (0, 1]')


def token(value):
    """Make a compact, stable path component for numeric hyperparameters."""
    return str(value).replace('-', 'm').replace('.', 'p')


if args.run_dir is not None:
    out = args.run_dir if args.run_dir.is_absolute() else root / args.run_dir
else:
    run_name = args.run_name or f'{args.loss}__{args.optimizer}'
    if args.gamma_schedule == 'cosine':
        run_name += f'__gamma{token(args.gamma)}to{token(args.gamma_final)}_cosine'
    elif args.gamma != 0.8:
        run_name += f'__gamma{token(args.gamma)}'
    if Path(run_name).name != run_name:
        parser.error('--run-name must be a single directory name')
    out = root / 'runs' / run_name
out = out.resolve()

if args.print_run_dir:
    print(out)
    raise SystemExit(0)

out.mkdir(parents=True, exist_ok=True)
script = root / 'iSogCLR' / 'bimodal_exps' / 'clip.py'
data_root = Path(os.environ.get('SOGCLR_DATA_ROOT', str(root / 'datasets'))).resolve()
command = [sys.executable, str(script),
    '--data_path', str(data_root), '--ann_path', str(root / 'clip_train'),
    '--train_file', 'cc3m_train_subset.json', '--train_image_root', 'cc3m_subset_100k',
    '--init_model', '--use_amp', '--ita_type', args.loss, '--tau_init', '0.01',
    '--sogclr_gamma', str(args.gamma), '--sogclr_gamma_final', str(args.gamma_final),
    '--sogclr_gamma_schedule', args.gamma_schedule, '--eta_init', '0.03', '--sched', 'cosine',
    '--no-distributed', '--epochs', '30', '--warmup_steps', '500', '--seed', str(args.seed),
    '--opt', optimizer['opt'], '--lr', str(lr), '--weight_decay', str(weight_decay)]
if args.optimizer == 'sgd':
    command += ['--momentum', str(args.momentum)]

if args.mode == 'train':
    manifest = out / 'run_manifest.json'
    if not manifest.exists():
        manifest.write_text(json.dumps({
            'loss': args.loss,
            'optimizer': args.optimizer,
            'seed': args.seed,
            'learning_rate': lr,
            'weight_decay': weight_decay,
            'momentum': args.momentum if args.optimizer == 'sgd' else None,
            'gamma': args.gamma if args.loss in gamma_losses else None,
            'gamma_final': args.gamma_final if args.gamma_schedule == 'cosine' else None,
            'gamma_schedule': args.gamma_schedule,
            'command': command,
        }, indent=2) + '\n')
    command += ['--output_dir', str(out)]
    resume = out / 'resume_latest.pth'
    if resume.is_file():
        print('Resuming from', resume, flush=True)
        command += ['--resume', str(resume)]
    elif list(out.glob('checkpoint_*.pth')):
        backup = out / ('model_only_backup_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        backup.mkdir()
        for path in list(out.glob('checkpoint_*.pth')) + [out / 'args.json', out / 'coco_log.txt',
                                                           out / 'train_log.jsonl']:
            if path.is_file():
                path.rename(backup / path.name)
        print('No full checkpoint: preserved old model-only output in', backup, '; starting at epoch 1.', flush=True)
    else:
        print('No full checkpoint: starting at epoch 1.', flush=True)
else:
    model = out / 'checkpoint_30.pth'
    if not model.is_file():
        sys.exit(f'Final checkpoint not found: {model}. Complete training first.')
    command += ['--output_dir', str(out / 'evaluation'), '--evaluate', '--checkpoint', str(model),
                '--zs_dataset', 'imagenet', '--zs_datafolder', str(data_root / 'imagenet/val')]

print('Run directory:', out, flush=True)
print('Running:', ' '.join(command), flush=True)
subprocess.run(command, check=True)
