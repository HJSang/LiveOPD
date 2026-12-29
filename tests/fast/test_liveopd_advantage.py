"""Unit tests for the standalone LiveOPD advantage & fixed-prefix diagnostic helpers."""

import math
import unittest

from liveopd import (
    advantage_alpha,
    centered_logit_residual,
    expected_logit_direction,
    lyapunov_phi,
    lyapunov_step_derivative,
    proximal_target_u_alpha,
)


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


if __name__ == "__main__":
    unittest.main()
