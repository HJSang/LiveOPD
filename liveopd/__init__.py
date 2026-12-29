"""Standalone reference utilities for LiveOPD (advantage freshness & diagnostics)."""

from liveopd.advantage import (
    advantage_alpha,
    centered_logit_residual,
    expected_logit_direction,
    importance_weight,
    liveopd_token_loss_torch,
    lyapunov_phi,
    lyapunov_step_derivative,
    proximal_target_u_alpha,
)

__all__ = [
    "advantage_alpha",
    "centered_logit_residual",
    "expected_logit_direction",
    "importance_weight",
    "liveopd_token_loss_torch",
    "lyapunov_phi",
    "lyapunov_step_derivative",
    "proximal_target_u_alpha",
]
