"""Numerical correctness checks; no downloaded assets or GPU needed."""
import sys
import unittest
import os
import tempfile
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp/matplotlib'))
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
import torch
from na_rfm import (fit_pca, pca_denoise, laplace_kernel, kernel_gradients,
                    fit_rfm, activation_edit, sample_steered)
import mnist_guidance_lab as lab


class SteeringTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        torch.set_num_threads(2)

    def test_pca_matches_full_gaussian_posterior(self):
        images = torch.randn(30, 1, 2, 2)
        query = torch.randn(5, 1, 2, 2)
        stats = fit_pca(images, rank=4)
        mean, covariance = images.flatten(1).mean(0), torch.cov(images.flatten(1).T)
        expected = mean + (query.flatten(1) - mean) @ torch.linalg.solve(
            covariance + 0.7 ** 2 * torch.eye(4), covariance)
        actual = pca_denoise(query, 0.7, stats).flatten(1)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)

    def test_kernel_gradient_matches_autograd(self):
        centers = torch.randn(7, 5, dtype=torch.double)
        query = torch.randn(3, 5, dtype=torch.double, requires_grad=True)
        coefficients = torch.randn(7, dtype=torch.double)
        for factor in [None, torch.randn(3, 5, dtype=torch.double)]:
            prediction = laplace_kernel(query, centers, factor, 1.3)[0] @ coefficients
            expected = torch.autograd.grad(prediction.sum(), query)[0]
            actual = kernel_gradients(query.detach(), centers, coefficients, factor, 1.3)
            torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-8)

    def test_direction_finds_known_signal(self):
        labels = torch.cat([-torch.ones(30), torch.ones(30)])
        features = torch.randn(60, 12) * 0.2
        features[:, 0] += labels * 2
        result = fit_rfm(features, labels, iterations=3, top_k=1)
        # A finite-sample RFM need not recover the population direction exactly;
        # the known signal must dominate all nuisance components together.
        self.assertGreater(float(result['direction'][0]), float(result['direction'][1:].norm()))
        self.assertGreater(max(r['validation_balanced_accuracy'] for r in result['history']), 0.9)
        self.assertEqual(result['n_train'] + result['n_validation'], 60)

    def test_hook_removed_after_exception(self):
        layer = torch.nn.Identity()
        with self.assertRaises(RuntimeError):
            with activation_edit(layer, torch.ones(2, 3), 0.1):
                raise RuntimeError('test cleanup')
        self.assertEqual(len(layer._forward_hooks), 0)

    def test_zero_guidance_matches_course_sampler(self):
        net = lab.UNet(ch=8, emb=16).eval().requires_grad_(False)
        labels = torch.tensor([2, 7, 1])
        assets = dict(block='d3', directions=torch.zeros(10, 16, 7, 7))
        expected, count = lab.sample(net, 3, labels, 'cpu', steps=4, w=0, seed=42, batch=2)
        actual, actual_count = sample_steered(net, assets, labels, steps=4, seed=42, batch=2,
                                             na_strength=0, rfm_strength=0)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        self.assertEqual(count, actual_count)

    def test_active_steering_finite_and_batch_invariant(self):
        net = lab.UNet(ch=8, emb=16).eval().requires_grad_(False)
        directions = torch.randn(10, 16, 7, 7)
        directions /= directions.flatten(1).norm(dim=1)[:, None, None, None]
        images = torch.randn(20, 1, 28, 28)
        all_pca = fit_pca(images, rank=3)
        assets = dict(block='d3', directions=directions, all_pca=all_pca,
                      class_pca={i: fit_pca(images[i:i+5], rank=3) for i in range(10)})
        labels = torch.tensor([1, 2, 7])
        a, count = sample_steered(net, assets, labels, steps=5, batch=3)
        b, _ = sample_steered(net, assets, labels, steps=5, batch=2)
        self.assertTrue(torch.isfinite(a).all())
        self.assertGreater(count, 5)
        torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
        self.assertEqual(len(net.d3._forward_hooks), 0)

    def test_runner_writes_and_resumes_complete_evaluation(self):
        """Exercise fitting, safe serialization, six methods, metrics, and resume.

        Synthetic data and an untrained evaluator are used only to check wiring.
        The temporary outputs are never presented as experimental findings.
        """
        import run_na_rfm as runner
        class Dataset:
            targets = torch.arange(10).repeat_interleave(10)
            data = torch.randint(0, 256, (100, 28, 28), dtype=torch.uint8)
        class Evaluator(torch.nn.Module):
            def forward(self, images):
                features = images.flatten(1)[:, :16]
                return features[:, :10], features
        net = lab.UNet(ch=8, emb=16).eval().requires_grad_(False)
        with tempfile.TemporaryDirectory() as temporary:
            args = SimpleNamespace(output=Path(temporary), device='cpu', fit_per_class=10,
                fit_seed=123, reference_seed=456, block='d3', pca_rank=2, learn_ratio=0.2,
                batch=10, rfm_iterations=1, top_k=1, reg=1e-3, bandwidth=1.,
                n_eval=20, n_reference=20, steps=3, seeds=[2026],
                na_strength=1., rfm_strength=0.1, amplification=1.,
                na_end=1., rfm_low=0.05, rfm_high=1.5)
            with patch.object(runner.baseline, 'mnist_dataset', return_value=Dataset()), \
                 patch.object(runner.baseline, 'load_evaluator', return_value=Evaluator()), \
                 patch('builtins.print'):
                runner.prepare(args, net, 'synthetic-test-only')
                assets = torch.load(args.output / 'steering.pt', weights_only=True)
                runner.evaluate(args, net, 'synthetic-test-only', assets)
                # Verify resume uses all saved method/seed outputs.
                with patch.object(runner, 'sample_steered', side_effect=AssertionError('should reuse samples')):
                    runner.evaluate(args, net, 'synthetic-test-only', assets)
            result = json.loads((args.output / 'evaluation.json').read_text())
            self.assertEqual(len(result['results']), 6)
            self.assertTrue((args.output / 'comparison.png').is_file())
            self.assertTrue((args.output / 'sample_grid.png').is_file())
            self.assertEqual(len(list(args.output.glob('*.npz'))), 6)


if __name__ == '__main__':
    unittest.main()
