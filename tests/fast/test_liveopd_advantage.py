"""Unit tests for the standalone LiveOPD advantage & fixed-prefix diagnostic helpers."""

import math
import unittest

from liveopd import (
    advantage_alpha,
    centered_logit_residual,
    expected_logit_direction,
    importance_weight,
    liveopd_token_loss_torch,
    lyapunov_phi,
    lyapunov_step_derivative,
    proximal_target_u_alpha,
)

try:
    import torch as _torch

    _HAS_TORCH = True
except ImportError:
    _torch = None
    _HAS_TORCH = False


def _kl(p, q):
    return sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))


class TestLiveOPDAdvantage(unittest.TestCase):
    def test_two_token_paper_counterexample(self):
        """Matches Section 2.1 / Appendix C.1: q=(0.1,0.9), p=t=(0.4,0.6), TIS cap 2 -> +0.264."""
        q = [0.1, 0.9]
        p = [0.4, 0.6]
        t = [0.4, 0.6]
        d0 = expected_logit_direction(p, q, t, alpha=0.0, mode="tis", tis_cap=2.0)
        d05 = expected_logit_direction(p, q, t, alpha=0.5, mode="tis", tis_cap=2.0)
        d1 = expected_logit_direction(p, q, t, alpha=1.0, mode="tis", tis_cap=2.0)
        d2 = expected_logit_direction(p, q, t, alpha=2.0, mode="tis", tis_cap=2.0)

        self.assertAlmostEqual(d0[0], 0.263667, places=5)
        self.assertAlmostEqual(d05[0], 0.5 * d0[0], places=12)
        self.assertAlmostEqual(d2[0], -d0[0], places=12)
        self.assertAlmostEqual(d1[0], 0.0, places=12)
        self.assertAlmostEqual(d1[1], 0.0, places=12)

    def test_prop1_linear_scaling_at_agreement(self):
        q = [0.15, 0.35, 0.50]
        p = [0.40, 0.25, 0.35]
        t = list(p)
        d0 = expected_logit_direction(p, q, t, alpha=0.0, mode="tis")
        for alpha in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            da = expected_logit_direction(p, q, t, alpha=alpha, mode="tis")
            for a_val, base_val in zip(da, d0):
                self.assertAlmostEqual(a_val, (1.0 - alpha) * base_val, places=12)
        self.assertGreater(max(abs(x) for x in d0), 1e-3)

    def test_exact_kl_decomposition_matches_finite_diff(self):
        """Checks Eq. (3) in logit coordinates: Delta_alpha^z = -grad KL(p||t) + (1-alpha) grad KL(p||q)."""
        logits = [0.2, -0.5, 0.7]
        q = [0.12, 0.58, 0.30]
        t = [0.45, 0.20, 0.35]
        eps = 1e-6

        def softmax(z):
            m = max(z)
            ex = [math.exp(zi - m) for zi in z]
            s = sum(ex)
            return [e / s for e in ex]

        p = softmax(logits)
        for alpha in (0.0, 0.5, 1.0, 1.25, 2.0):
            got = expected_logit_direction(p, q, t, alpha=alpha, mode="exact")
            for j in range(len(logits)):
                zp = list(logits)
                zm = list(logits)
                zp[j] += eps
                zm[j] -= eps
                pp, pm = softmax(zp), softmax(zm)
                obj_p = -_kl(pp, t) + (1.0 - alpha) * _kl(pp, q)
                obj_m = -_kl(pm, t) + (1.0 - alpha) * _kl(pm, q)
                fd = (obj_p - obj_m) / (2.0 * eps)
                self.assertAlmostEqual(got[j], fd, places=6)

    def test_proximal_target_u_alpha_special_cases(self):
        q = [0.2, 0.8]
        t = [0.5, 0.5]
        u1 = proximal_target_u_alpha(q, t, alpha=1.0)
        self.assertAlmostEqual(u1[0], t[0], places=12)
        u2 = proximal_target_u_alpha(q, t, alpha=2.0)
        raw = [math.sqrt(t[0] * q[0]), math.sqrt(t[1] * q[1])]
        self.assertAlmostEqual(u2[0], raw[0] / sum(raw), places=12)

    def test_prop2_lyapunov_strictly_decreases(self):
        q = [0.1, 0.3, 0.6]
        p = [0.2, 0.5, 0.3]
        t = [0.4, 0.2, 0.4]
        self.assertGreater(lyapunov_phi(p, t), 0.0)
        self.assertAlmostEqual(lyapunov_phi(t, t), 0.0, places=12)
        for y in range(3):
            self.assertLess(lyapunov_step_derivative(p, q, t, y, mode="tis"), 0.0)
            self.assertLess(lyapunov_step_derivative(p, q, t, y, mode="tis", bounded_clip_c=0.5), 0.0)
            self.assertAlmostEqual(lyapunov_step_derivative(t, q, t, y, mode="tis"), 0.0, places=12)

    def test_centering_residual_tis_vs_unit(self):
        """Matches Appendix B.1 Eq. (6) / main text Section 4.3."""
        p_head = [0.25, 0.35]
        q_head = [0.20, 0.25]  # p_v <= 2*q_v and rho = 0.55/0.40 >= 0.5
        rho, r_tis = centered_logit_residual(p_head, q_head, mode="tis", tis_cap=2.0)
        _, r_unit = centered_logit_residual(p_head, q_head, mode="unit")
        self.assertGreaterEqual(rho, 0.5)
        for rv in r_tis:
            self.assertAlmostEqual(rv, 0.0, places=12)
        self.assertGreater(max(abs(rv) for rv in r_unit), 0.05)

    def test_advantage_alpha_identity(self):
        self.assertAlmostEqual(
            advantage_alpha(math.log(0.4), math.log(0.2), math.log(0.1), alpha=1.25),
            math.log(0.4 / 0.2) - 0.25 * math.log(0.2 / 0.1),
            places=12,
        )
        # alpha=0 / alpha=1 must not form 0.0 * (-inf) = NaN
        self.assertAlmostEqual(advantage_alpha(math.log(0.4), float("-inf"), math.log(0.1), alpha=0.0), math.log(4.0), places=12)
        self.assertAlmostEqual(advantage_alpha(math.log(0.4), math.log(0.2), float("-inf"), alpha=1.0), math.log(2.0), places=12)

    def test_importance_weight_modes_and_validation(self):
        self.assertEqual(importance_weight(0.5, 0.0, mode="unit"), 1.0)
        self.assertAlmostEqual(importance_weight(0.6, 0.2, mode="exact"), 3.0, places=12)
        self.assertAlmostEqual(importance_weight(0.6, 0.2, mode="tis", tis_cap=2.0), 2.0, places=12)
        self.assertAlmostEqual(importance_weight(0.3, 0.2, mode="tis", tis_cap=2.0), 1.5, places=12)
        with self.assertRaises(ValueError):
            importance_weight(0.5, 0.0, mode="tis")
        with self.assertRaises(ValueError):
            importance_weight(-0.1, 0.2, mode="exact")
        with self.assertRaises(ValueError):
            importance_weight(0.5, 0.2, mode="tis", tis_cap=0.0)
        with self.assertRaises(ValueError):
            importance_weight(0.5, 0.2, mode="tis", tis_cap=float("nan"))
        with self.assertRaises(ValueError):
            importance_weight(0.5, 0.2, mode="bogus")  # type: ignore[arg-type]

    def test_centered_logit_residual_active_cap_and_tail_floor(self):
        # Active cap via p_v > 2*q_v and rho < 0.5
        p_head = [0.60, 0.25]
        q_head = [0.10, 0.85]  # rho = 0.05 / 0.15 = 1/3 < 0.5 -> lam = 2/3
        rho, r_tis = centered_logit_residual(p_head, q_head, mode="tis", tis_cap=2.0)
        self.assertAlmostEqual(rho, 1.0 / 3.0, places=12)
        self.assertAlmostEqual(r_tis[0], 0.20 - (2.0 / 3.0) * 0.60, places=12)
        self.assertAlmostEqual(r_tis[1], 0.25 - (2.0 / 3.0) * 0.25, places=12)
        # Tail floor kicks in when head sums to 1.0
        rho_floor, _ = centered_logit_residual([0.5, 0.5], [0.5, 0.5], mode="tis", tail_floor=1e-4)
        self.assertAlmostEqual(rho_floor, 1.0, places=12)

    def test_lyapunov_derivative_matches_finite_diff(self):
        logits = [0.1, -0.4, 0.6]
        q = [0.15, 0.35, 0.50]
        t = [0.40, 0.20, 0.40]
        eps = 1e-6

        def softmax(z):
            m = max(z)
            ex = [math.exp(zi - m) for zi in z]
            s = sum(ex)
            return [e / s for e in ex]

        p = softmax(logits)
        for y in range(len(logits)):
            a = math.log(t[y] / p[y])
            w = importance_weight(p[y], q[y], mode="tis", tis_cap=2.0)
            got = lyapunov_step_derivative(p, q, t, y, mode="tis", tis_cap=2.0)
            zp = [logits[j] + eps * w * a * ((1.0 if j == y else 0.0) - p[j]) for j in range(len(logits))]
            zm = [logits[j] - eps * w * a * ((1.0 if j == y else 0.0) - p[j]) for j in range(len(logits))]
            fd = (lyapunov_phi(softmax(zp), t) - lyapunov_phi(softmax(zm), t)) / (2.0 * eps)
            self.assertAlmostEqual(got, fd, places=6)

    def test_prop1_uniqueness_nonzero_off_agreement(self):
        q = [0.15, 0.35, 0.50]
        p = [0.25, 0.45, 0.30]
        t = [0.50, 0.20, 0.30]
        d1 = expected_logit_direction(p, q, t, alpha=1.0, mode="tis")
        self.assertGreater(max(abs(x) for x in d1), 1e-3)

    def test_proximal_target_u_alpha_fractional_and_kl_grad(self):
        logits = [0.2, -0.3, 0.5]
        q = [0.15, 0.55, 0.30]
        t = [0.45, 0.20, 0.35]
        eps = 1e-6

        def softmax(z):
            m = max(z)
            ex = [math.exp(zi - m) for zi in z]
            s = sum(ex)
            return [e / s for e in ex]

        p = softmax(logits)
        for alpha in (0.5, 1.25, 2.0):
            u = proximal_target_u_alpha(q, t, alpha=alpha)
            self.assertAlmostEqual(sum(u), 1.0, places=12)
            got = expected_logit_direction(p, q, t, alpha=alpha, mode="exact")
            for j in range(len(logits)):
                zp, zm = list(logits), list(logits)
                zp[j] += eps
                zm[j] -= eps
                fd = -alpha * (_kl(softmax(zp), u) - _kl(softmax(zm), u)) / (2.0 * eps)
                self.assertAlmostEqual(got[j], fd, places=6)
        # Small alpha must not underflow to 0/0 in log-space implementation
        u_small = proximal_target_u_alpha(q, t, alpha=1e-3)
        self.assertAlmostEqual(sum(u_small), 1.0, places=12)

    def test_input_validation_errors(self):
        with self.assertRaises(ValueError):
            advantage_alpha(0.0, 0.0, 0.0, alpha=-0.1)
        with self.assertRaises(ValueError):
            advantage_alpha(0.0, 0.0, 0.0, alpha=float("nan"))
        with self.assertRaises(ValueError):
            proximal_target_u_alpha([0.5, 0.5], [0.5, 0.5], alpha=float("nan"))
        with self.assertRaises(ValueError):
            proximal_target_u_alpha([0.0, 1.0], [0.5, 0.5], alpha=2.0)
        with self.assertRaises(ValueError):
            lyapunov_phi([], [])
        with self.assertRaises(ValueError):
            lyapunov_step_derivative([0.5, 0.5], [0.5, 0.5], [0.5, 0.5], 2)
        # unit mode must not crash when q[sampled_idx] == 0 and bounded_clip_c is None
        self.assertIsInstance(lyapunov_step_derivative([0.4, 0.6], [0.0, 1.0], [0.5, 0.5], 0, mode="unit"), float)
        with self.assertRaises(ValueError):
            centered_logit_residual([0.6, 0.6], [0.2, 0.2])
        with self.assertRaises(ValueError):
            centered_logit_residual([0.2, 0.2], [0.2, 0.2], tail_floor=0.0)
        with self.assertRaises(ValueError):
            centered_logit_residual([0.2, 0.2], [0.2, 0.2], tis_cap=-1.0)

    @unittest.skipUnless(_HAS_TORCH, "torch not installed")
    def test_liveopd_token_loss_torch(self):
        p = _torch.tensor([-1.0, -2.0, -0.5], requires_grad=True)
        q = _torch.tensor([-1.5, -1.0, -100.0], requires_grad=True)  # large p-q triggers exp overflow if unclamped
        t = _torch.tensor([-0.8, -1.5, -0.7], requires_grad=True)
        loss = liveopd_token_loss_torch(p, q, t, alpha=1.25, mode="tis", tis_cap=2.0)
        self.assertTrue(_torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(_torch.isfinite(p.grad).all().item())
        self.assertIsNone(q.grad)
        self.assertIsNone(t.grad)
        # Masked NaN/-inf must not poison forward or backward
        pm = _torch.tensor([-1.0, float("nan")], requires_grad=True)
        qm = _torch.tensor([-1.5, float("-inf")])
        tm = _torch.tensor([-0.8, float("nan")])
        mask = _torch.tensor([1.0, 0.0])
        mloss = liveopd_token_loss_torch(pm, qm, tm, alpha=1.0, mode="tis", token_mask=mask)
        self.assertTrue(_torch.isfinite(mloss).item())
        mloss.backward()
        self.assertTrue(_torch.isfinite(pm.grad).all().item())
        self.assertEqual(pm.grad[1].item(), 0.0)
        # Shape mismatch and empty tensor handling
        with self.assertRaises(ValueError):
            liveopd_token_loss_torch(_torch.zeros(2, 1), _torch.zeros(2), _torch.zeros(2))
        empty = _torch.zeros(0, requires_grad=True)
        self.assertEqual(liveopd_token_loss_torch(empty, empty.detach(), empty.detach()).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
