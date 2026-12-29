"""Reference implementation of the LiveOPD advantage family and fixed-prefix diagnostics.

Implements the paper's core equations on finite vocabularies in pure Python (plus an optional
PyTorch loss helper ``liveopd_token_loss_torch`` that computes the detached single-pass objective):

- Eq. (1): ``A_alpha(y) = log t(y) - alpha * log p(y) - (1 - alpha) * log q(y)``
- Eq. (2): detached importance-weighted policy-gradient surrogate (default TIS cap 2.0)
- Eq. (3): exact gradient decomposition into ``-grad KL(p || t) + (1 - alpha) * grad KL(p || q)``
- Proposition 1: agreement fixed-point check in logit space (including the two-token example)
- Proposition 2: per-draw Lyapunov direction test ``Phi(z)``
- Appendix B.1 Eq. (6): top-K head-truncated score-centering residual ``r_v`` (TIS vs. unit weight)
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

WeightMode = Literal["tis", "exact", "unit"]


def advantage_alpha(
    teacher_logp: float,
    trainer_logp: float,
    rollout_logp: float,
    alpha: float = 1.25,
) -> float:
    """Compute Eq. (1): ``A_alpha(y) = log t(y) - alpha * log p(y) - (1 - alpha) * log q(y)``."""
    return teacher_logp - alpha * trainer_logp - (1.0 - alpha) * rollout_logp


def importance_weight(
    trainer_prob: float,
    rollout_prob: float,
    mode: WeightMode = "tis",
    tis_cap: float = 2.0,
) -> float:
    """Compute detached importance weight ``w in {1, p/q, min(p/q, tis_cap)}``."""
    if mode == "unit":
        return 1.0
    if rollout_prob <= 0.0:
        raise ValueError("rollout_prob must be positive for importance weighting")
    ratio = trainer_prob / rollout_prob
    if mode == "exact":
        return ratio
    if mode == "tis":
        return min(ratio, tis_cap)
    raise ValueError(f"Unknown weight mode: {mode!r}")


def expected_logit_direction(
    p: Sequence[float],
    q: Sequence[float],
    t: Sequence[float],
    alpha: float = 1.0,
    mode: WeightMode = "tis",
    tis_cap: float = 2.0,
) -> list[float]:
    """Compute ``Delta_alpha^z = E_{y~q}[w(y) A_alpha(y) (e_y - p)]`` at a fixed prefix."""
    v = len(p)
    if not (len(q) == v and len(t) == v):
        raise ValueError("p, q, and t must have identical length")
    m_a = [
        q[j]
        * importance_weight(p[j], q[j], mode=mode, tis_cap=tis_cap)
        * advantage_alpha(math.log(t[j]), math.log(p[j]), math.log(q[j]), alpha=alpha)
        for j in range(v)
    ]
    total = sum(m_a)
    return [m_a[j] - p[j] * total for j in range(v)]


def proximal_target_u_alpha(
    q: Sequence[float],
    t: Sequence[float],
    alpha: float,
) -> list[float]:
    """Compute the induced target ``u_alpha(v) proportional to t(v)^(1/alpha) * q(v)^(1 - 1/alpha)``."""
    if alpha <= 0.0:
        raise ValueError("alpha must be positive to form u_alpha")
    if len(q) != len(t):
        raise ValueError("q and t must have identical length")
    unnorm = [(t[j] ** (1.0 / alpha)) * (q[j] ** (1.0 - 1.0 / alpha)) for j in range(len(t))]
    z = sum(unnorm)
    return [val / z for val in unnorm]


def lyapunov_phi(p: Sequence[float], t: Sequence[float]) -> float:
    """Compute Proposition 2's potential ``Phi(z) = log(H/m) - mean_v log(t_v / p_v) >= 0``."""
    m = len(p)
    if len(t) != m:
        raise ValueError("p and t must have identical length")
    h = [t[j] / p[j] for j in range(m)]
    return math.log(sum(h) / m) - sum(math.log(x) for x in h) / m


def lyapunov_step_derivative(
    p: Sequence[float],
    q: Sequence[float],
    t: Sequence[float],
    sampled_idx: int,
    *,
    mode: WeightMode = "tis",
    tis_cap: float = 2.0,
    bounded_clip_c: float | None = None,
) -> float:
    """Compute ``D Phi(z)[u_y]`` for a single draw ``y = sampled_idx`` (Proposition 2)."""
    h = [t[j] / p[j] for j in range(len(p))]
    h_sum = sum(h)
    a = math.log(t[sampled_idx] / p[sampled_idx])
    d = math.log(p[sampled_idx] / q[sampled_idx])
    if bounded_clip_c is None:
        b = a
    else:
        if not (0.0 <= bounded_clip_c < 1.0):
            raise ValueError("bounded_clip_c must lie in [0, 1)")
        bound = bounded_clip_c * abs(a)
        b = a - max(-bound, min(bound, d))
    w = importance_weight(p[sampled_idx], q[sampled_idx], mode=mode, tis_cap=tis_cap)
    return -(w * b / h_sum) * (h[sampled_idx] - 1.0)


def centered_logit_residual(
    p_head: Sequence[float],
    q_head: Sequence[float],
    *,
    mode: Literal["tis", "unit"] = "tis",
    tis_cap: float = 2.0,
    tail_floor: float = 1e-6,
) -> tuple[float, list[float]]:
    """Compute top-K tail ratio ``rho`` and residual ``r_v`` from Appendix B.1 Eqs. (4)-(6)."""
    if len(p_head) != len(q_head):
        raise ValueError("p_head and q_head must have identical length")
    rho = max(1.0 - sum(q_head), tail_floor) / max(1.0 - sum(p_head), tail_floor)
    if mode == "tis":
        lam = min(tis_cap * rho, 1.0)
        res = [min(p_v, tis_cap * q_v) - lam * p_v for p_v, q_v in zip(p_head, q_head)]
    elif mode == "unit":
        res = [q_v - rho * p_v for p_v, q_v in zip(p_head, q_head)]
    else:
        raise ValueError(f"Unsupported mode for residual: {mode!r}")
    return rho, res


def liveopd_token_loss_torch(
    trainer_log_probs,
    rollout_log_probs,
    teacher_log_probs,
    *,
    alpha: float = 1.25,
    mode: WeightMode = "tis",
    tis_cap: float = 2.0,
    token_mask=None,
):
    """Single-pass detached LiveOPD surrogate loss (Eq. 2) in PyTorch.

    Computes ``log p_theta`` once inside the caller's forward/backward pass and detaches
    both the importance weight ``w`` and the advantage ``A_alpha``.
    """
    import torch

    with torch.no_grad():
        p_log = trainer_log_probs.detach()
        q_log = rollout_log_probs.detach()
        t_log = teacher_log_probs.detach()
        adv = t_log - alpha * p_log - (1.0 - alpha) * q_log
        if mode == "unit":
            weight = torch.ones_like(adv)
        elif mode == "exact":
            weight = torch.exp(p_log - q_log)
        elif mode == "tis":
            weight = torch.exp(p_log - q_log).clamp(max=tis_cap)
        else:
            raise ValueError(f"Unknown weight mode: {mode!r}")
        coeff = weight * adv

    per_token = -coeff * trainer_log_probs
    if token_mask is None:
        return per_token.mean()
    mask = token_mask.to(per_token.dtype)
    return (per_token * mask).sum() / mask.sum().clamp_min(1.0)
