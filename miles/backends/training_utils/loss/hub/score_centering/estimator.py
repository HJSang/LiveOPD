"""Score centering from arXiv:2609.20807, Appendix A.

The sampler distribution is fixed data. Both the importance weights and the
head residual must be detached: differentiating either changes the estimator.
"""

import os
from dataclasses import dataclass, fields

import torch

from miles.backends.training_utils.loss.hub.score_centering.importance_sampling import importance_sampling
from miles.backends.training_utils.loss.hub.score_centering.masks import (
    drop_inactive_nan,
    head_probs,
    sanitize_head_log_probs,
    scored_log_probs,
)


@dataclass(frozen=True)
class ScoreCenteringInputs:
    """Sample tensors are [tokens]; head tensors and mask are [tokens, candidates]."""

    train_log_probs: torch.Tensor
    train_head_log_probs: torch.Tensor
    rollout_log_probs: torch.Tensor
    rollout_head_log_probs: torch.Tensor
    head_mask: torch.Tensor
    advantages: torch.Tensor
    mode: str = "none"
    tis_clip: float = 2.0
    mis_low: float = 0.5
    mis_high: float = 5.0
    eps: float = 1e-6
    # [tokens] 0/1 mask ANDed into the centering keep mask (ablation); None keeps every token
    center_keep: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if (
            self.train_log_probs.ndim != 1
            or self.rollout_log_probs.shape != self.train_log_probs.shape
            or self.advantages.shape != self.train_log_probs.shape
            or self.train_head_log_probs.ndim != 2
            or self.train_head_log_probs.shape[0] != self.train_log_probs.shape[0]
            or self.rollout_head_log_probs.shape != self.train_head_log_probs.shape
            or self.head_mask.shape != self.train_head_log_probs.shape
        ):
            raise ValueError("Score-centering sample tensors must be [tokens] and head tensors [tokens, candidates]")


@dataclass(frozen=True)
class ScoreCenteringMetrics:
    """Detached per-token diagnostics before the training loss reducer."""

    correction: torch.Tensor
    train_head_mass: torch.Tensor
    rollout_head_mass: torch.Tensor
    tail_ratio: torch.Tensor
    importance_weight: torch.Tensor
    # Diagnostics for the staleness-drift ablation (logit space, head candidates only):
    # rev_kl = log p_theta - log t at the sampled token, whose batch mean estimates the reverse KL;
    # center_norm = |r - p sum(r)|, the logit gradient of the centering term per unit advantage;
    # drift_share = center_norm / |w (e_y - p)|, its size relative to the sampled-token score.
    rev_kl: torch.Tensor
    center_norm: torch.Tensor
    drift_share: torch.Tensor
    # |w (e_y - p)| per token, so the drift share can be read as a ratio of means: center_norm / score_norm.
    score_norm: torch.Tensor
    # Drift gate (MILES_SC_DRIFT_GATE=1): drift = KL(q || p) at the token's context over the head plus one tail bucket;
    # gate_keep = 1 where centering is applied. Logged (gate_keep all ones) with the gate off too.
    drift: torch.Tensor
    gate_keep: torch.Tensor
    # MILES_SC_INSTRUMENT=1 only (None otherwise). A is the token advantage, a one-sample unbiased estimate of
    # Abar(x) = E_q[A | x], so means of A * f(x) estimate E[Abar(x) f(x)] for any context function f:
    # clip_mass = D(x) = sum_v (p - c q)_+ over the head plus one tail bucket; clipped = 1[D > 1e-3];
    # adv_clip_mass = A * D and adv_clipped = A * clipped (divide by mean clipped for Abar on clipped contexts);
    # center_signed = A * center_norm (signed size of the centering shift); update_norm = |A| * score_norm.
    clip_mass: torch.Tensor | None = None
    clipped: torch.Tensor | None = None
    adv_clip_mass: torch.Tensor | None = None
    adv_clipped: torch.Tensor | None = None
    center_signed: torch.Tensor | None = None
    update_norm: torch.Tensor | None = None

    def as_log_dict(self) -> dict[str, torch.Tensor]:
        """Map existing log names to the tensors without copying their storage."""
        return {
            f"sc_{field.name}": getattr(self, field.name) for field in fields(self) if getattr(self, field.name) is not None
        }  # config-access-exempt: metric field name comes from dataclasses.fields on this record


def score_centering_loss(inputs: ScoreCenteringInputs) -> tuple[torch.Tensor, ScoreCenteringMetrics]:
    """Return unreduced token losses and detached token metrics.

    Inputs have shape [tokens], except head tensors/mask [tokens, candidates].
    Missing head slots have a false mask. Tail masses use the appendix's floor;
    cancellation is exact for a full distribution, approximate for a true tail
    that differs from the modeled, rescaled trainer tail.
    """
    sampling = importance_sampling(
        inputs.mode, tis_clip=inputs.tis_clip, mis_low=inputs.mis_low, mis_high=inputs.mis_high
    )
    active = inputs.advantages.detach() != 0
    train_head = sanitize_head_log_probs(inputs.train_head_log_probs, inputs.head_mask, active)
    rollout_head = sanitize_head_log_probs(inputs.rollout_head_log_probs, inputs.head_mask, active)
    with torch.no_grad():
        p, q = head_probs(train_head, inputs.head_mask), head_probs(rollout_head, inputs.head_mask)
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (1 - q_mass).clamp_min(inputs.eps) / (1 - p_mass).clamp_min(inputs.eps)
        alpha = sampling.tail_scale(rho, p.dtype)
        residual = sampling.head_mass(p, q, train_head - rollout_head) - alpha.unsqueeze(-1) * p
        weight = sampling.sample_weight(
            drop_inactive_nan(inputs.train_log_probs - inputs.rollout_log_probs, active, 0.0)
        )
        drift, keep = _drift_gate(p, q, train_head, rollout_head, p_mass, q_mass, inputs.advantages, active, inputs.eps)
        if inputs.center_keep is not None:
            keep = keep * inputs.center_keep.to(keep.dtype)
    correction = (residual * scored_log_probs(train_head, residual)).sum(-1)
    # Ablation: drop the centering term but still log it, so the uncentered run reports the drift it keeps.
    centered = correction * keep if os.environ.get("MILES_SC_DISABLE_CENTERING", "") != "1" else correction.detach() * 0
    loss = -inputs.advantages.detach() * (weight * scored_log_probs(inputs.train_log_probs, weight) - centered)
    with torch.no_grad():
        center_norm = (residual - p * residual.sum(-1, keepdim=True)).square().sum(-1).sqrt()
        p_y = inputs.train_log_probs.detach().exp()
        score_norm = weight * (1 - 2 * p_y + p.square().sum(-1)).clamp_min(0).sqrt()
        zero = torch.zeros_like(center_norm)
        rev_kl = torch.where(active, -inputs.advantages.detach(), zero)
        drift_share = torch.where(active, center_norm / score_norm.clamp_min(inputs.eps), zero)
        center_norm = torch.where(active, center_norm, zero)
        score_norm = torch.where(active, score_norm, zero)
        extra = {}
        if os.environ.get("MILES_SC_INSTRUMENT", "") == "1":
            adv = torch.where(active, inputs.advantages.detach(), zero)
            c = inputs.tis_clip
            tail = ((1 - p_mass).clamp_min(0) - c * (1 - q_mass).clamp_min(0)).clamp_min(0)
            clip_mass = torch.where(active, (p - c * q).clamp_min(0).sum(-1) + tail, zero)
            clipped = torch.where(active, (clip_mass > 1e-3).to(zero.dtype), zero)
            extra = dict(
                clip_mass=clip_mass,
                clipped=clipped,
                adv_clip_mass=adv * clip_mass,
                adv_clipped=adv * clipped,
                center_signed=adv * center_norm,
                update_norm=adv.abs() * score_norm,
            )
    return loss, ScoreCenteringMetrics(
        correction=correction.detach(),
        train_head_mass=p_mass,
        rollout_head_mass=q_mass,
        tail_ratio=rho,
        importance_weight=weight,
        rev_kl=rev_kl,
        center_norm=center_norm,
        drift_share=drift_share,
        score_norm=score_norm,
        drift=drift,
        gate_keep=torch.where(active, keep, zero),
        **extra,
    )


def _drift_gate(p, q, train_head, rollout_head, p_mass, q_mass, advantages, active, eps):
    """Per-token KL(q || p) at the context and the centering keep mask.

    In expectation centering adds Abar(x) * sum_v delta_v grad log p_v with Abar(x) = KL(q||p)(x) - KL(q||t)(x):
    where the trainer has drifted from the sampler further than the teacher is (Abar > 0) it raises the tokens the
    trainer already over-weights, a feedback loop under heavy staleness. Abar(x) needs the teacher's distribution,
    so the gate keeps centering where KL(q||p)(x) <= tau, tau = batch mean KL(q||t) = mean KL(q||p) - mean A.
    """
    log_ratio = torch.nan_to_num(rollout_head - train_head, nan=0.0, posinf=0.0, neginf=0.0)
    head_kl = torch.where(q > 0, q * log_ratio, 0.0).sum(-1)
    q_tail, p_tail = (1 - q_mass).clamp_min(eps), (1 - p_mass).clamp_min(eps)
    drift = torch.where(active, (head_kl + q_tail * (q_tail.log() - p_tail.log())).clamp_min(0), 0.0)
    random_keep = os.environ.get("MILES_SC_RANDOM_GATE", "")
    if random_keep:  # control for the drift gate: drop centering on a random subset of the same size
        return drift, (torch.rand_like(drift) < float(random_keep)).to(drift.dtype)
    if os.environ.get("MILES_SC_DRIFT_GATE", "") != "1":
        return drift, torch.ones_like(drift)
    # shortcut: tau is the microbatch mean on this rank, not a global batch mean; reduce across ranks if it is noisy.
    n = active.sum().clamp_min(1)
    tau = drift.sum() / n - torch.where(active, advantages.detach(), 0.0).sum() / n
    return drift, (drift <= tau).to(drift.dtype)
