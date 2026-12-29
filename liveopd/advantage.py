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


def _require_finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _require_positive_probs(values: Sequence[float], name: str) -> None:
    if not values:
        raise ValueError(f"{name} must be non-empty")
    for idx, val in enumerate(values):
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"{name}[{idx}] must be finite and positive, got {val!r}")


def _require_tis_cap(tis_cap: float) -> float:
    if not (math.isfinite(tis_cap) and tis_cap > 0.0):
        raise ValueError(f"tis_cap must be finite and positive, got {tis_cap!r}")
    return tis_cap


def advantage_alpha(
    teacher_logp: float,
    trainer_logp: float,
    rollout_logp: float,
    alpha: float = 1.25,
) -> float:
    """Compute Eq. (1): ``A_alpha(y) = log t(y) - alpha * log p(y) - (1 - alpha) * log q(y)``."""
    _require_finite(alpha, "alpha")
    if alpha < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha!r}")
    _require_finite(teacher_logp, "teacher_logp")
    if alpha == 0.0:
        _require_finite(rollout_logp, "rollout_logp")
        return teacher_logp - rollout_logp
    if alpha == 1.0:
        _require_finite(trainer_logp, "trainer_logp")
        return teacher_logp - trainer_logp
    _require_finite(trainer_logp, "trainer_logp")
    _require_finite(rollout_logp, "rollout_logp")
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
    if mode not in ("exact", "tis"):
        raise ValueError(f"Unknown weight mode: {mode!r}")
    _require_finite(trainer_prob, "trainer_prob")
    if trainer_prob < 0.0:
        raise ValueError(f"trainer_prob must be non-negative, got {trainer_prob!r}")
    if not (math.isfinite(rollout_prob) and rollout_prob > 0.0):
        raise ValueError("rollout_prob must be finite and positive for importance weighting")
    ratio = trainer_prob / rollout_prob
    if mode == "exact":
        return ratio
    _require_tis_cap(tis_cap)
    return min(ratio, tis_cap)


def expected_logit_direction(
    p: Sequence[float],
    q: Sequence[float],
    t: Sequence[float],
    alpha: float = 1.0,
    mode: WeightMode = "tis",
    tis_cap: float = 2.0,
) -> list[float]:
    """Compute ``Delta_alpha^z = E_{y~q}[w(y) A_alpha(y) (e_y - p)]`` at a fixed prefix."""
    _require_positive_probs(p, "p")
    v = len(p)
    if not (len(q) == v and len(t) == v):
        raise ValueError("p, q, and t must have identical length")
    _require_positive_probs(q, "q")
    _require_positive_probs(t, "t")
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
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError("alpha must be finite and positive to form u_alpha")
    if not q or len(q) != len(t):
        raise ValueError("q and t must be non-empty and have identical length")
    _require_positive_probs(t, "t")
    if alpha != 1.0:
        _require_positive_probs(q, "q")
        log_unnorm = [(1.0 / alpha) * math.log(t[j]) + (1.0 - 1.0 / alpha) * math.log(q[j]) for j in range(len(t))]
    else:
        log_unnorm = [math.log(t[j]) for j in range(len(t))]
    shift = max(log_unnorm)
    unnorm = [math.exp(x - shift) for x in log_unnorm]
    z = sum(unnorm)
    return [val / z for val in unnorm]


def lyapunov_phi(p: Sequence[float], t: Sequence[float]) -> float:
    """Compute Proposition 2's potential ``Phi(z) = log(H/m) - mean_v log(t_v / p_v) >= 0``."""
    _require_positive_probs(p, "p")
    m = len(p)
    if len(t) != m:
        raise ValueError("p and t must have identical length")
    _require_positive_probs(t, "t")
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
    _require_positive_probs(p, "p")
    v = len(p)
    if not (len(q) == v and len(t) == v):
        raise ValueError("p, q, and t must have identical length")
    if not (0 <= sampled_idx < v):
        raise ValueError(f"sampled_idx must be in [0, {v}), got {sampled_idx!r}")
    _require_positive_probs(t, "t")
    h = [t[j] / p[j] for j in range(v)]
    h_sum = sum(h)
    a = math.log(t[sampled_idx] / p[sampled_idx])
    if bounded_clip_c is None:
        b = a
    else:
        if not (math.isfinite(bounded_clip_c) and 0.0 <= bounded_clip_c < 1.0):
            raise ValueError("bounded_clip_c must be finite and lie in [0, 1)")
        if not (math.isfinite(q[sampled_idx]) and q[sampled_idx] > 0.0):
            raise ValueError("q[sampled_idx] must be finite and positive when bounded_clip_c is set")
        d = math.log(p[sampled_idx] / q[sampled_idx])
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
    """Compute top-K tail ratio ``rho`` and residual ``r_v`` from Appendix B.1 Eqs. (5)-(6)."""
    if len(p_head) != len(q_head):
        raise ValueError("p_head and q_head must have identical length")
    if not (math.isfinite(tail_floor) and tail_floor > 0.0):
        raise ValueError(f"tail_floor must be finite and positive, got {tail_floor!r}")
    if mode not in ("tis", "unit"):
        raise ValueError(f"Unsupported mode for residual: {mode!r}")
    if mode == "tis":
        _require_tis_cap(tis_cap)
    for idx, (p_v, q_v) in enumerate(zip(p_head, q_head)):
        if not (math.isfinite(p_v) and p_v >= 0.0):
            raise ValueError(f"p_head[{idx}] must be finite and non-negative, got {p_v!r}")
        if not (math.isfinite(q_v) and q_v >= 0.0):
            raise ValueError(f"q_head[{idx}] must be finite and non-negative, got {q_v!r}")
    p_mass = sum(p_head)
    q_mass = sum(q_head)
    if p_mass > 1.0 + 1e-9:
        raise ValueError(f"sum(p_head) must be <= 1, got {p_mass!r}")
    if q_mass > 1.0 + 1e-9:
        raise ValueError(f"sum(q_head) must be <= 1, got {q_mass!r}")
    rho = max(1.0 - q_mass, tail_floor) / max(1.0 - p_mass, tail_floor)
    if mode == "tis":
        lam = min(tis_cap * rho, 1.0)
        res = [min(p_v, tis_cap * q_v) - lam * p_v for p_v, q_v in zip(p_head, q_head)]
    else:
        res = [q_v - rho * p_v for p_v, q_v in zip(p_head, q_head)]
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

    if not (math.isfinite(alpha) and alpha >= 0.0):
        raise ValueError(f"alpha must be finite and non-negative, got {alpha!r}")
    if mode == "tis":
        _require_tis_cap(tis_cap)
    elif mode not in ("exact", "unit"):
        raise ValueError(f"Unknown weight mode: {mode!r}")

    shape = trainer_log_probs.shape
    if rollout_log_probs.shape != shape or teacher_log_probs.shape != shape:
        raise ValueError(
            f"Log-prob tensors must share the same shape, got "
            f"trainer={tuple(shape)}, rollout={tuple(rollout_log_probs.shape)}, "
            f"teacher={tuple(teacher_log_probs.shape)}"
        )
    if token_mask is not None and token_mask.shape != shape:
        raise ValueError(f"token_mask shape {tuple(token_mask.shape)} must match log-probs shape {tuple(shape)}")

    device = trainer_log_probs.device
    if token_mask is None:
        mask_bool = torch.ones(shape, dtype=torch.bool, device=device)
        mask_weights = torch.ones(shape, dtype=torch.float32, device=device)
    else:
        mask_t = token_mask.detach().to(device=device)
        if mask_t.dtype == torch.bool:
            mask_bool = mask_t
            mask_weights = mask_t.to(torch.float32)
        else:
            mask_bool = mask_t != 0
            mask_weights = torch.where(mask_bool, mask_t.to(torch.float32), torch.zeros((), dtype=torch.float32, device=device))

    with torch.no_grad():
        zero = torch.zeros(shape, dtype=torch.float32, device=device)
        p_log = torch.where(mask_bool, trainer_log_probs.detach().to(torch.float32), zero)
        q_log = torch.where(mask_bool, rollout_log_probs.detach().to(device=device, dtype=torch.float32), zero)
        t_log = torch.where(mask_bool, teacher_log_probs.detach().to(device=device, dtype=torch.float32), zero)

        if alpha == 0.0:
            adv = t_log - q_log
        elif alpha == 1.0:
            adv = t_log - p_log
        else:
            adv = t_log - alpha * p_log - (1.0 - alpha) * q_log

        if mode == "unit":
            weight = torch.ones(shape, dtype=torch.float32, device=device)
        elif mode == "exact":
            weight = torch.exp(p_log - q_log)
        else:
            # Clamp in log-space before exp to prevent fp16/bf16/fp32 overflow.
            weight = torch.exp((p_log - q_log).clamp(max=math.log(tis_cap)))
        coeff = torch.where(mask_bool, weight * adv, zero)

    safe_trainer_logp = torch.where(mask_bool, trainer_log_probs.to(torch.float32), torch.zeros(shape, dtype=torch.float32, device=device))
    per_token = -coeff * safe_trainer_logp
    if per_token.numel() == 0:
        return per_token.sum()
    return (per_token * mask_weights).sum() / mask_weights.sum().clamp_min(1.0)
