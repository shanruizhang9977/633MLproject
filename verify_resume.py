"""GPU-only check using real assignment code and one real batch per epoch.

Writes only to validation/, never to the production training directory.
The optimizer, scheduler, augmentation, loss and batch size are unmodified.
"""
import argparse
import ast
from pathlib import Path
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'iSogCLR/bimodal_exps'))
import clip
import models.losses as active_losses
from gamma_schedule import gamma_for_epoch

FULL_KEYS = {'model', 'optimizer', 'scheduler', 'scaler', 'criterion_tensors', 'next_epoch',
             'rng_torch', 'rng_cuda', 'rng_numpy', 'rng_python', 'config'}


def equal(a, b, label):
    if torch.is_tensor(a):
        assert torch.equal(a.detach().cpu(), b.detach().cpu()), label
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), label
        for key in a:
            equal(a[key], b[key], f'{label}.{key}')
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), label
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f'{label}[{i}]')
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b), label
    else:
        assert a == b, label


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['fresh', 'resume', 'reject-model-only'])
    parser.add_argument('--loss', choices=['sogclr', 'isogclr_new'], default='sogclr')
    parser.add_argument('--gamma', type=float, default=.8)
    parser.add_argument('--gamma-final', type=float, default=.2)
    parser.add_argument('--gamma-schedule', choices=['fixed', 'cosine'], default='fixed')
    parser.add_argument('--optimizer', choices=['adamw', 'sgd'], default='adamw')
    options = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID'), 'Run on a GPU compute node'
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    print('GPU:', torch.cuda.get_device_name(0), flush=True)
    output = ROOT / 'validation' / f"resume_check_{os.environ['SLURM_JOB_ID']}"
    if options.loss != 'sogclr':
        output = output.with_name(output.name + '__' + options.loss)
    if options.gamma != .8 or options.gamma_schedule != 'fixed':
        output = output.with_name(output.name + f'__gamma{options.gamma}_{options.gamma_schedule}')
    if options.optimizer != 'adamw':
        output = output.with_name(output.name + '__' + options.optimizer)
    output.mkdir(parents=True, exist_ok=True)
    full_path = output / 'resume_latest.pth'
    model_only_path = output / 'model_only_test.pth'
    reference = None
    if options.mode == 'fresh':
        assert not full_path.exists(), 'Use a new validation output directory'
    elif options.mode == 'resume':
        reference = torch.load(full_path, map_location='cpu', weights_only=False)
        assert FULL_KEYS.issubset(reference)
        assert reference['next_epoch'] == 1
        assert reference['optimizer']['state']
        assert reference['criterion_state_version'] == 2
        assert reference['criterion_config']['gamma'] == options.gamma
        assert reference['config']['sogclr_gamma_schedule'] == options.gamma_schedule
        assert {'log_s_I', 'log_s_T'}.issubset(reference['criterion_tensors'])
        assert torch.isfinite(reference['criterion_tensors']['log_s_I'][:128]).all()
        if options.loss == 'isogclr_new':
            assert {'tau_I', 'tau_T', 'u_I', 'u_T'}.issubset(reference['criterion_tensors'])
            assert reference['criterion_config']['eta_init'] == 0.03
            assert reference['criterion_config']['beta_u'] == 0.9
            assert (reference['criterion_tensors']['tau_I'][:128] != 0.01).any()
    elif options.mode == 'reject-model-only':
        # Production saves model-only checkpoints only after epoch 30.
        # Create this negative-test fixture from the real preflight weights.
        saved = torch.load(full_path, map_location='cpu', weights_only=False)
        assert FULL_KEYS.issubset(saved)
        torch.save({'model': saved['model']}, model_only_path)
        del saved
        print('Created model-only test checkpoint:', model_only_path, flush=True)

    real_create = clip.create_train_dataset
    clip.create_train_dataset = lambda *a, **kw: Subset(real_create(*a, **kw), range(128))
    real_train = clip.train

    def checked_train(model, loader, optimizer, tokenizer, epoch, max_epoch, warmup_steps, device, scheduler, scaler, args):
        if reference is not None:
            assert epoch == 1
            equal(model.state_dict(), reference['model'], 'model')
            equal(optimizer.state_dict(), reference['optimizer'], 'optimizer')
            equal(scheduler.state_dict(), reference['scheduler'], 'scheduler')
            equal(scaler.state_dict(), reference['scaler'], 'scaler')
            for key, saved in reference['criterion_tensors'].items():
                equal(getattr(model.criterion, key), saved, f'criterion.{key}')
            equal(torch.get_rng_state(), reference['rng_torch'], 'rng_torch')
            equal(torch.cuda.get_rng_state_all(), reference['rng_cuda'], 'rng_cuda')
            equal(np.random.get_state(), reference['rng_numpy'], 'rng_numpy')
            equal(random.getstate(), reference['rng_python'], 'rng_python')
            print('PASS: model, optimizer, scheduler, AMP scaler, SogCLR tensors and all RNG states restored exactly.', flush=True)
        expected_gamma = gamma_for_epoch(options.gamma, options.gamma_final, epoch,
                                         max_epoch, options.gamma_schedule)
        real_ema = active_losses.log_ema_weights
        observed_axes = set()

        def checked_ema(logits, sample_ids, log_state, dim, gamma, current_epoch, **kwargs):
            assert gamma == expected_gamma, (gamma, expected_gamma)
            assert current_epoch == epoch
            observed_axes.add(dim)
            return real_ema(logits, sample_ids, log_state, dim, gamma, current_epoch, **kwargs)

        active_losses.log_ema_weights = checked_ema
        try:
            result = real_train(model, loader, optimizer, tokenizer, epoch, max_epoch,
                                warmup_steps, device, scheduler, scaler, args)
        finally:
            active_losses.log_ema_weights = real_ema
        assert observed_axes == {0, 1}, 'Gamma must reach both normalization directions'
        print(f'PASS: epoch {epoch+1}, effective gamma={expected_gamma:.12f} in both directions.', flush=True)
        return result

    clip.train = checked_train

    class StopAfterCheckpoint(Exception):
        pass

    real_replace = os.replace

    def stop_after_checkpoint(src, dest):
        real_replace(src, dest)
        if Path(dest) == full_path:
            print('PASS: published full checkpoint to persistent storage:', dest, flush=True)
            raise StopAfterCheckpoint

    os.replace = stop_after_checkpoint
    data_root = Path(os.environ['SOGCLR_DATA_ROOT'])
    if options.mode == 'resume':
        # Exercise resubmission with a different Slurm temporary directory.
        alias = data_root.parent / ('data_after_resubmission_' + output.name)
        alias.symlink_to(data_root, target_is_directory=True)
        data_root = alias
    sys.argv = ['clip.py', '--data_path', str(data_root), '--ann_path', str(ROOT / 'clip_train'),
                '--train_file', 'cc3m_train_subset.json', '--train_image_root', 'cc3m_subset_100k',
                '--output_dir', str(output), '--init_model', '--use_amp', '--ita_type', options.loss,
                '--tau_init', '0.01', '--sogclr_gamma', str(options.gamma), '--eta_init', '0.03',
                '--sogclr_gamma_final', str(options.gamma_final),
                '--sogclr_gamma_schedule', options.gamma_schedule,
                '--sched', 'cosine', '--no-distributed', '--epochs', '30']
    if options.optimizer == 'sgd':
        sys.argv += ['--opt', 'sgd', '--lr', '0.03', '--weight_decay', '0.0001', '--momentum', '0.9']
    if options.mode != 'fresh':
        sys.argv += ['--resume', str(full_path if options.mode == 'resume' else model_only_path)]
    # Reuse the assignment's own CLI parser and path resolution verbatim.
    source = ast.parse(Path(clip.__file__).read_text())
    cli = source.body[-1]
    assert isinstance(cli, ast.If) and isinstance(cli.body[-1], ast.Expr)
    assert isinstance(cli.body[-1].value, ast.Call) and cli.body[-1].value.func.id == 'main'
    exec(compile(ast.Module(body=cli.body[:-1], type_ignores=[]), clip.__file__, 'exec'), vars(clip))
    try:
        clip.main(clip.args)
    except StopAfterCheckpoint:
        assert options.mode != 'reject-model-only'
        saved = torch.load(full_path, map_location='cpu', weights_only=False)
        assert FULL_KEYS.issubset(saved)
        assert saved['next_epoch'] == (1 if options.mode == 'fresh' else 2)
        print(f'PASS: {options.mode}, next_epoch={saved["next_epoch"]}', flush=True)
    except ValueError as exc:
        if options.mode != 'reject-model-only' or 'not a complete resume checkpoint' not in str(exc):
            raise
        print('PASS: model-only checkpoint was rejected for full resume.', flush=True)
    else:
        raise AssertionError('Validation did not exercise checkpoint save/rejection')
