"""Gamma interventions must reach both iSogCLR estimators and survive resume."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from gamma_schedule import gamma_for_epoch
from models.losses import iSogCLR_New_Loss


class ISogCLRGammaTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(37)
        self.device = torch.device(os.environ.get('SOGCLR_TEST_DEVICE', 'cpu'))
        self.ids = torch.arange(4, device=self.device)

    def criterion(self):
        return iSogCLR_New_Loss(N=8, world_size=1, bsz=4, gamma=.8,
                               tau_init=.025, eta_init=0., beta_u=.9,
                               use_temp_net=False, device=self.device)

    def features(self):
        return tuple(F.normalize(torch.randn(4, 8, device=self.device,
                                             dtype=torch.float64), dim=-1)
                     .detach().requires_grad_() for _ in range(2))

    def test_fixed_gamma_is_bitwise_compatible_with_default(self):
        original = self.criterion()
        explicit = copy.deepcopy(original)
        for epoch in range(3):
            x, y = self.features()
            a = original(x, y, self.ids, self.ids, epoch, 30)[0]
            b = explicit(x, y, self.ids, self.ids, epoch, 30, gamma=.8)[0]
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            ga = torch.autograd.grad(a, (x, y), retain_graph=True)
            gb = torch.autograd.grad(b, (x, y))
            for u, v in zip(ga, gb):
                torch.testing.assert_close(u, v, atol=0, rtol=0)
            for key, value in vars(original).items():
                if torch.is_tensor(value):
                    self.assertTrue(torch.equal(value, getattr(explicit, key)), key)

    def test_cosine_gamma_matches_direct_fp64_ema_and_resumed_update(self):
        criterion = self.criterion()
        for key, value in list(vars(criterion).items()):
            if torch.is_tensor(value) and value.is_floating_point():
                setattr(criterion, key, value.double())
        averages = [None, None]
        resumed = None
        for epoch in range(4):
            gamma = gamma_for_epoch(.8, .2, epoch, 4, 'cosine')
            x, y = self.features()
            sim = x @ y.T
            diffs = [sim - sim.diag()[:, None], sim - sim.diag()[None, :]]
            expected_terms = []
            mask = torch.eye(4, dtype=torch.bool, device=self.device)
            for axis, (dim, taus) in enumerate([(1, criterion.tau_I[self.ids]),
                                               (0, criterion.tau_T[self.ids])]):
                logits = diffs[axis].detach() / (taus[:, None] if dim == 1 else taus[None, :])
                exp = logits.exp().masked_fill(mask, 0.)
                current = exp.sum(dim)
                averages[axis] = (current if epoch == 0 else
                                  (1-gamma)*averages[axis] + gamma*current)
                denominator = averages[axis][:, None] if dim == 1 else averages[axis][None, :]
                expected_terms.append((exp/denominator * diffs[axis]).sum(dim).mean())
            expected = sum(expected_terms)
            actual = criterion(x, y, self.ids, self.ids, epoch, 4, gamma=gamma)[0]
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
            ga = torch.autograd.grad(actual, (x, y), retain_graph=True)
            ge = torch.autograd.grad(expected, (x, y))
            for u, v in zip(ga, ge):
                torch.testing.assert_close(u, v, atol=1e-10, rtol=1e-10)
            for key, expected_average in zip(['log_s_I', 'log_s_T'], averages):
                torch.testing.assert_close(getattr(criterion, key)[self.ids].exp(),
                                           expected_average, atol=1e-10, rtol=1e-10)
            # The configured initial gamma remains constant in resume metadata.
            self.assertEqual(criterion.gamma, .8)
            if resumed is not None:
                other = resumed(x, y, self.ids, self.ids, epoch, 4, gamma=gamma)[0]
                torch.testing.assert_close(other, actual, atol=0, rtol=0)
                for key, value in vars(criterion).items():
                    if torch.is_tensor(value):
                        self.assertTrue(torch.equal(value, getattr(resumed, key)), key)
            if epoch == 1:
                stream = io.BytesIO()
                torch.save({k: v for k, v in vars(criterion).items() if torch.is_tensor(v)}, stream)
                stream.seek(0)
                resumed = self.criterion()
                for key, value in torch.load(stream, weights_only=True).items():
                    setattr(resumed, key, value)

    def test_model_forwards_gamma_to_active_isogclr_loss(self):
        from models.model_clip import CLIP

        class ImageEncoder(torch.nn.Module):
            num_features = 8
            def reset_classifier(self, *_):
                pass
            def forward(self, image):
                return image

        class TextEncoder(torch.nn.Module):
            def forward(self, input_ids, **_):
                return SimpleNamespace(last_hidden_state=input_ids[:, None, :])

        criterion = self.criterion()
        with patch('models.model_clip.timm.create_model', return_value=ImageEncoder()), \
             patch('models.model_clip.AutoModel.from_pretrained', return_value=TextEncoder()), \
             patch('models.model_clip.iSogCLR_New_Loss', return_value=criterion):
            model = CLIP(image_encoder='resnet50', text_encoder='distilbert-base-uncased',
                         ita_type='isogclr_new', world_size=1, bsz=4, embed_dim=8,
                         distributed=False, use_temp_net=False).to(self.device)
        text = SimpleNamespace(input_ids=torch.randn(4, 768, device=self.device),
                               attention_mask=torch.ones(4, 768, device=self.device))
        with patch.object(criterion, 'forward', wraps=criterion.forward) as call:
            loss, _ = model(torch.randn(4, 8, device=self.device), text,
                            self.ids, self.ids, 1, 30, gamma=.2)
        self.assertEqual(call.call_args.kwargs['gamma'], .2)
        self.assertTrue(torch.isfinite(loss))

    def test_launcher_records_cosine_settings_and_isolates_all_run_folders(self):
        root = Path(__file__).resolve().parents[2]
        old_cwd = Path.cwd()
        base = ['run_experiment.py', 'train', '--loss', 'isogclr_new', '--optimizer', 'sgd',
                '--run-name', 'isogclr_new__sgd__logv2']
        variants = [(['--gamma', '.2'], '__gamma0p2'),
                    (['--gamma', '.5'], '__gamma0p5'),
                    (['--gamma', '.8', '--gamma-final', '.2', '--gamma-schedule', 'cosine'],
                     '__gamma0p8to0p2_cosine')]
        folders = []
        try:
            for flags, suffix in variants:
                resolved = []
                for mode in ['train', 'evaluate']:
                    argv = base.copy();argv[1] = mode
                    output = io.StringIO()
                    with patch.object(sys, 'argv', argv+flags+['--print-run-dir']), \
                         contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exc:
                        runpy.run_path(str(root/'run_experiment.py'), run_name='__main__')
                    self.assertEqual(exc.exception.code, 0)
                    resolved.append(output.getvalue().strip())
                self.assertEqual(resolved[0], resolved[1])
                self.assertTrue(resolved[0].endswith(suffix))
                folders.append(resolved[0])
            self.assertEqual(len(set(folders)), 3)
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.object(sys, 'argv', base+variants[-1][0]+['--run-dir', tmp]), \
                 patch('subprocess.run') as run:
                runpy.run_path(str(root/'run_experiment.py'), run_name='__main__')
                command = run.call_args.args[0]
                self.assertEqual(command[command.index('--sogclr_gamma_schedule')+1], 'cosine')
                self.assertEqual(command[command.index('--sogclr_gamma')+1], '0.8')
                self.assertEqual(command[command.index('--sogclr_gamma_final')+1], '0.2')
                manifest = json.loads((Path(tmp)/'run_manifest.json').read_text())
                self.assertEqual(manifest['gamma_schedule'], 'cosine')
                self.assertEqual(manifest['gamma_final'], .2)
                self.assertEqual(manifest['optimizer'], 'sgd')
        finally:
            os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
