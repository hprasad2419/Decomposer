"""Phase schedule for PINN curriculum training."""

from __future__ import annotations

from dataclasses import dataclass

from trainer.loss_functions import LossWeights


@dataclass
class CurriculumConfig:
    phase2_start: int
    phase3_start: int
    phase4_start: int
    lambda1_phase2: float
    lambda2_phase2: float
    lambda3_phase2: float
    lambda1_phase3_end: float
    lambda2_phase3_end: float
    lambda3_phase3_end: float
    lambda1_phase4: float
    lambda2_phase4: float
    lambda3_phase4: float


def _lerp(start: float, end: float, t: float) -> float:
    return start + (end - start) * t


def _phase3_weights(epoch: int, cfg: CurriculumConfig) -> LossWeights:
    span = max(1, cfg.phase4_start - cfg.phase3_start)
    t = min(max((epoch - cfg.phase3_start) / span, 0.0), 1.0)
    return LossWeights(
        lambda_heur=_lerp(cfg.lambda1_phase2, cfg.lambda1_phase3_end, t),
        lambda_nuwro=_lerp(cfg.lambda2_phase2, cfg.lambda2_phase3_end, t),
        lambda_smooth=_lerp(cfg.lambda3_phase2, cfg.lambda3_phase3_end, t),
    )


def get_loss_weights(epoch: int, cfg: CurriculumConfig) -> LossWeights:
    """Return loss weights for given epoch according to phase boundaries."""
    if epoch < cfg.phase2_start:
        return LossWeights(lambda_heur=0.0, lambda_nuwro=0.0, lambda_smooth=0.0)
    if epoch < cfg.phase3_start:
        return LossWeights(
            lambda_heur=cfg.lambda1_phase2,
            lambda_nuwro=cfg.lambda2_phase2,
            lambda_smooth=cfg.lambda3_phase2,
        )
    if epoch < cfg.phase4_start:
        return _phase3_weights(epoch, cfg)
    return LossWeights(
        lambda_heur=cfg.lambda1_phase4,
        lambda_nuwro=cfg.lambda2_phase4,
        lambda_smooth=cfg.lambda3_phase4,
    )
