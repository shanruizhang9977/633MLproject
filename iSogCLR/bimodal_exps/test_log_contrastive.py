"""Independent numerical and integration regressions for active GCL losses."""
import copy
import io
import json
import math
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from models.log_normalizer import log_ema_weights
from models.losses import CLIP_Loss, SogCLR_Loss, iSogCLR_New_Loss


class LogContrastiveTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(19)
        self.device = torch.device(os.environ.get('SOGCLR_TEST_DEVICE', 'cpu'))
        self.image_ids = torch.tensor([2, 5, 9, 12], device=self.device)
        self.text_ids = torch.tensor([4, 7, 8, 15], device=self.device)

    def make_loss(self, kind, **kwargs):
        options = dict(N=32, world_size=1, bsz=4, gamma=.8, device=self.device)
        if kind == 'sogclr':
            options['temperature'] = .07
            cls = SogCLR_Loss
        else:
            options.update(tau_init=.03, use_temp_net=False, eta_init=1e-4, beta_u=.7)
            cls = iSogCLR_New_Loss
        options.update(kwargs)
        return cls(**options)

    def features(self, dtype=torch.float64):
        return tuple(F.normalize(torch.randn(4, 8, device=self.device, dtype=dtype), dim=-1)
                     .detach().requires_grad_() for _ in range(2))

    def test_first_batch_gradients_match_logsumexp_objective(self):
        for kind in ['sogclr', 'isogclr_new']:
            with self.subTest(loss=kind):
                criterion = self.make_loss(kind, eta_init=0) if kind != 'sogclr' else self.make_loss(kind)
                x, y = self.features()
                tau = .07 if kind == 'sogclr' else criterion.tau_I[self.image_ids[0]].item()
                similarity = x @ y.T
                logits_i = (similarity - similarity.diag()[:, None]) / tau
                logits_t = (similarity - similarity.diag()[None, :]) / tau
                mask = torch.eye(4, dtype=torch.bool, device=self.device)
                objective = tau * (torch.logsumexp(logits_i.masked_fill(mask, -torch.inf), 1).mean()
                                   + torch.logsumexp(logits_t.masked_fill(mask, -torch.inf), 0).mean()
                                   - 2 * math.log(3))
                loss = criterion(x, y, self.image_ids, self.text_ids, 0,
                                 *(() if kind == 'sogclr' else (30,)))[0]
                actual = torch.autograd.grad(loss, (x, y), retain_graph=True)
                expected = torch.autograd.grad(objective, (x, y))
                for a, e in zip(actual, expected):
                    torch.testing.assert_close(a, e, atol=1e-11, rtol=1e-10)

    def test_multiepoch_values_gradients_and_tau_match_direct_fp64_reference(self):
        for kind in ['sogclr', 'isogclr_new']:
            with self.subTest(loss=kind):
                criterion = self.make_loss(kind)
                # Keep the reference state's precision independent of FP32 storage.
                for key, value in list(vars(criterion).items()):
                    if torch.is_tensor(value) and value.is_floating_point():
                        setattr(criterion, key, value.double())
                averages = [{}, {}]
                for epoch in range(3):
                    x, y = self.features()
                    sim = x @ y.T
                    diag = sim.diag()
                    ti = torch.full((4,), .07, device=self.device, dtype=torch.float64) if kind == 'sogclr' else criterion.tau_I[self.image_ids].clone()
                    tt = torch.full_like(ti, .07) if kind == 'sogclr' else criterion.tau_T[self.text_ids].clone()
                    old_ui = None if kind == 'sogclr' else criterion.u_I[self.image_ids].clone()
                    old_ut = None if kind == 'sogclr' else criterion.u_T[self.text_ids].clone()
                    axis_losses, tau_grads = [], [[], []]
                    for axis, ids, taus in [(0, self.image_ids, ti), (1, self.text_ids, tt)]:
                        terms = []
                        for j in range(4):
                            diffs = sim[j] - diag[j] if axis == 0 else sim[:, j] - diag[j]
                            negatives = torch.cat([diffs[:j], diffs[j+1:]])
                            exp = torch.exp(negatives.detach() / taus[j])
                            current = exp.mean() if kind == 'sogclr' else exp.sum()
                            previous = averages[axis].get(int(ids[j]), torch.zeros_like(current))
                            updated = current if epoch == 0 else .2 * previous + .8 * current
                            averages[axis][int(ids[j])] = updated
                            weights = exp / updated
                            terms.append((weights * negatives).mean() if kind == 'sogclr' else (weights * negatives).sum())
                            if kind != 'sogclr':
                                tau_grads[axis].append(torch.log(updated / 3) + 8 - (weights * negatives.detach() / taus[j]).sum())
                        axis_losses.append(torch.stack(terms).mean())
                    expected = sum(axis_losses)
                    actual = criterion(x, y, self.image_ids, self.text_ids, epoch,
                                       *(() if kind == 'sogclr' else (30,)))[0]
                    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
                    ga = torch.autograd.grad(actual, (x, y), retain_graph=True)
                    ge = torch.autograd.grad(expected, (x, y))
                    for a, e in zip(ga, ge):
                        torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-10)
                    if kind != 'sogclr':
                        for tau, old_u, grads, ids, name in [(ti, old_ui, tau_grads[0], self.image_ids, 'tau_I'),
                                                           (tt, old_ut, tau_grads[1], self.text_ids, 'tau_T')]:
                            u = .3 * old_u + .7 * torch.stack(grads).clamp(-5, 5)
                            expected_tau = (tau - 1e-4 * u).clamp(.005, .05)
                            torch.testing.assert_close(getattr(criterion, name)[ids], expected_tau, atol=1e-12, rtol=1e-12)

    def test_normalization_is_invariant_to_common_log_scale(self):
        logits = torch.randn(4, 4, device=self.device, dtype=torch.float64)
        initial = torch.randn(32, device=self.device, dtype=torch.float64)
        for mean in [False, True]:
            for dim in [0, 1]:
                base, log_s = log_ema_weights(logits, self.image_ids, initial.clone(), dim, .8, 1, mean=mean)
                for shift in [-1000., 1000.]:
                    shifted, shifted_s = log_ema_weights(logits + shift, self.image_ids, initial + shift, dim, .8, 1, mean=mean)
                    torch.testing.assert_close(base, shifted, atol=1e-11, rtol=1e-10)
                    torch.testing.assert_close(log_s, shifted_s - shift, atol=1e-11, rtol=1e-10)

    def test_large_negative_logits_preserve_finite_nonzero_gradients(self):
        for kind in ['sogclr', 'isogclr_new']:
            criterion = self.make_loss(kind, **({'temperature': .005} if kind == 'sogclr' else {'tau_init': .005, 'eta_init': 0}))
            x = torch.eye(4, device=self.device, requires_grad=True)
            y = torch.eye(4, device=self.device, requires_grad=True)
            loss = criterion(x, y, self.image_ids, self.text_ids, 0,
                             *(() if kind == 'sogclr' else (30,)))[0]
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertGreater(x.grad.norm().item(), .1)
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(criterion.log_s_I[self.image_ids]).all())

    def test_gamma_one_and_previously_unseen_samples(self):
        logits = torch.randn(4, 4, device=self.device)
        state = torch.full((32,), -torch.inf, device=self.device)
        weights, log_s = log_ema_weights(logits, self.image_ids, state, 1, .8, 1, mean=False)
        torch.testing.assert_close(weights.sum(1), torch.full((4,), 1/.8, device=self.device))
        weights, _ = log_ema_weights(logits, self.image_ids, state, 1, 1., 1, mean=False)
        torch.testing.assert_close(weights.sum(1), torch.ones(4, device=self.device))

    def test_autocast_keeps_normalization_in_fp32(self):
        dtype = torch.float16 if self.device.type == 'cuda' else torch.bfloat16
        for kind in ['sogclr', 'isogclr_new']:
            criterion = self.make_loss(kind)
            x, y = self.features(dtype=torch.float32)
            with torch.autocast(device_type=self.device.type, dtype=dtype):
                loss = criterion(x.to(dtype), y.to(dtype), self.image_ids, self.text_ids, 0,
                                 *(() if kind == 'sogclr' else (30,)))[0]
            self.assertEqual(loss.dtype, torch.float32)
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertEqual(criterion.log_s_I.dtype, torch.float32)

    def test_eta_and_beta_control_individualized_temperature_updates(self):
        x, y = self.features(dtype=torch.float32)
        outcomes = []
        for eta, beta in [(0., .9), (1e-4, .9), (1e-3, .9), (1e-3, .2)]:
            criterion = self.make_loss('isogclr_new', eta_init=eta, beta_u=beta, rho_I=.25, rho_T=.25)
            criterion(x, y, self.image_ids, self.text_ids, 0, 30)
            updated = criterion.tau_I[self.image_ids]
            self.assertTrue(((updated >= .005) & (updated <= .05)).all())
            self.assertEqual(criterion.tau_I[0], .03)
            outcomes.append(updated.clone())
        torch.testing.assert_close(outcomes[0], torch.full_like(outcomes[0], .03))
        self.assertFalse(torch.equal(outcomes[1], outcomes[2]))
        self.assertFalse(torch.equal(outcomes[2], outcomes[3]))
        self.assertGreater(outcomes[2].std().item(), 1e-6)

    def test_loss_state_roundtrip_restores_next_update(self):
        for kind in ['sogclr', 'isogclr_new']:
            first = self.make_loss(kind)
            x, y = self.features(dtype=torch.float32)
            first(x, y, self.image_ids, self.text_ids, 0, *(() if kind == 'sogclr' else (30,)))
            stream = io.BytesIO()
            torch.save({k: v for k, v in vars(first).items() if torch.is_tensor(v)}, stream)
            stream.seek(0)
            restored = self.make_loss(kind)
            for k, v in torch.load(stream, weights_only=True).items():
                getattr(restored, k).copy_(v)
            expected = first(x, y, self.image_ids, self.text_ids, 1, *(() if kind == 'sogclr' else (30,)))[0]
            actual = restored(x, y, self.image_ids, self.text_ids, 1, *(() if kind == 'sogclr' else (30,)))[0]
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for k, v in vars(first).items():
                if torch.is_tensor(v):
                    self.assertTrue(torch.equal(v, getattr(restored, k)))

    def test_model_forwards_temperature_settings(self):
        from models.model_clip import CLIP
        class Encoder(torch.nn.Module):
            num_features = 8
            def reset_classifier(self, *args):
                pass
        with patch('models.model_clip.timm.create_model', return_value=Encoder()), \
             patch('models.model_clip.AutoModel.from_pretrained', return_value=torch.nn.Identity()):
            model = CLIP(image_encoder='resnet50', text_encoder='distilbert-base-uncased',
                         ita_type='isogclr_new', world_size=1, bsz=4, use_temp_net=False,
                         eta_init=.003, beta_u=.83)
        self.assertEqual(model.criterion.eta_init, .003)
        self.assertEqual(model.criterion.beta_u, .83)

    def test_resume_rejects_legacy_state_and_changed_effective_settings(self):
        from clip import effective_loss_config, validate_loss_resume_state
        for kind in ['sogclr', 'isogclr_new']:
            criterion = self.make_loss(kind)
            with self.assertRaisesRegex(ValueError, 'version changed'):
                validate_loss_resume_state({}, criterion)
            state = {'criterion_state_version': 2, 'criterion_config': effective_loss_config(criterion)}
            validate_loss_resume_state(state, criterion)
            state['criterion_config'] = dict(state['criterion_config'], gamma=.2)
            with self.assertRaisesRegex(ValueError, 'Effective loss settings'):
                validate_loss_resume_state(state, criterion)
        validate_loss_resume_state({}, CLIP_Loss(world_size=1))

    def test_launcher_propagates_and_records_eta_beta(self):
        root = Path(__file__).resolve().parents[2]
        cwd = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'argv',
                    ['run_experiment.py', 'train', '--loss', 'isogclr_new', '--eta-init', '.0002',
                     '--beta-u', '.73', '--run-dir', tmp]), patch('subprocess.run') as run:
                runpy.run_path(str(root/'run_experiment.py'), run_name='__main__')
                command = run.call_args.args[0]
                self.assertEqual(command[command.index('--eta_init')+1], '0.0002')
                self.assertEqual(command[command.index('--beta_u')+1], '0.73')
                manifest = json.loads((Path(tmp)/'run_manifest.json').read_text())
                self.assertEqual(manifest['eta_init'], .0002)
                self.assertEqual(manifest['beta_u'], .73)
                self.assertEqual(manifest['loss_state_version'], 2)
        finally:
            os.chdir(cwd)


if __name__ == '__main__':
    unittest.main()
