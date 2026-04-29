"""Loss terms for PINN decomposition training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import tensorflow as tf


def _weighted_mean(
    values: tf.Tensor, sample_weight: tf.Tensor | None, eps: float = 1e-8
) -> tf.Tensor:
    """Compute a weighted mean over the batch dimension."""
    values = tf.convert_to_tensor(values)
    if sample_weight is None:
        return tf.reduce_mean(values)
    w = tf.reshape(sample_weight, (-1,))
    w_sum = tf.reduce_sum(w) + eps
    return tf.reduce_sum(values * w) / w_sum


def heuristic_loss_per_sample(
    fractions: tf.Tensor, heuristic_fractions: tf.Tensor
) -> tf.Tensor:
    """Per-sample MSE anchor loss against heuristic channel fractions."""
    # Reduce over channels, keep batch dimension.
    return tf.reduce_mean(tf.square(fractions - heuristic_fractions), axis=-1)


def heuristic_loss(fractions: tf.Tensor, heuristic_fractions: tf.Tensor) -> tf.Tensor:
    """MSE anchor loss against heuristic channel fractions."""
    return tf.reduce_mean(tf.square(fractions - heuristic_fractions))


def dead_zone_nuwro_loss_per_sample(
    fractions: tf.Tensor,
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    sigma_std: tf.Tensor,
    alpha: float = 1.0,
    eps: float = 1e-8,
) -> tf.Tensor:
    """Per-sample epsilon-insensitive QE loss with uncertainty-scaled dead zone."""
    x_qe = fractions[:, 0]
    mu_sigma = tf.reshape(mu_sigma, (-1,))
    sigma_qe_nuwro = tf.reshape(sigma_qe_nuwro, (-1,))
    sigma_std = tf.reshape(sigma_std, (-1,))

    residual = tf.abs(x_qe * mu_sigma - sigma_qe_nuwro) - alpha * sigma_std
    clipped = tf.maximum(0.0, residual)
    return tf.square(clipped)  # (batch,)


def dead_zone_nuwro_loss(
    fractions: tf.Tensor,
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    sigma_std: tf.Tensor,
    alpha: float = 1.0,
) -> tf.Tensor:
    """Epsilon-insensitive QE loss with uncertainty-scaled dead zone."""
    return tf.reduce_mean(
        dead_zone_nuwro_loss_per_sample(
            fractions=fractions,
            mu_sigma=mu_sigma,
            sigma_qe_nuwro=sigma_qe_nuwro,
            sigma_std=sigma_std,
            alpha=alpha,
        )
    )


def smoothness_loss(
    fractions: tf.Tensor,
    omega: tf.Tensor,
    q2: tf.Tensor,
    eps: float = 1e-6,
) -> tf.Tensor:
    """Finite-difference smoothness penalty over sorted (Q2, omega) batches."""
    omega = tf.reshape(omega, (-1,))
    q2 = tf.reshape(q2, (-1,))
    key = q2 * 1.0e4 + omega
    order = tf.argsort(key, direction="ASCENDING")
    f_sorted = tf.gather(fractions, order)
    o_sorted = tf.gather(omega, order)
    q_sorted = tf.gather(q2, order)

    df = f_sorted[1:] - f_sorted[:-1]
    do = o_sorted[1:] - o_sorted[:-1]
    dq = q_sorted[1:] - q_sorted[:-1]
    dist = tf.sqrt(tf.square(do) + tf.square(dq) + eps)
    dist = tf.reshape(dist, (-1, 1))
    grad = df / dist
    return tf.reduce_mean(tf.square(grad))


@dataclass
class LossWeights:
    lambda_heur: float
    lambda_nuwro: float
    lambda_smooth: float


def _overshoot_strength(
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    overshoot_tau: float,
    eps: float = 1e-8,
) -> tf.Tensor:
    """Soft overshoot regime indicator based on R_QE = sigma_qe_nuwro / mu_sigma."""
    mu_sigma = tf.reshape(mu_sigma, (-1,))
    sigma_qe_nuwro = tf.reshape(sigma_qe_nuwro, (-1,))
    r_qe = sigma_qe_nuwro / (mu_sigma + eps)
    return tf.math.sigmoid((r_qe - 1.0) / overshoot_tau)  # (batch,)


def total_loss(
    fractions: tf.Tensor,
    heuristic_fractions: tf.Tensor,
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    sigma_std: tf.Tensor,
    omega: tf.Tensor,
    q2: tf.Tensor,
    alpha: float,
    weights: LossWeights,
    omega_peak: tf.Tensor,
    overshoot_tau: float,
    lambda_overshoot_qe: float,
    lambda_overshoot_channels: float,
    lambda_mec_spp_suppress: float,
    peak_mask_tau: float,
    sample_weight: tf.Tensor | None = None,
    eps: float = 1e-8,
) -> Dict[str, tf.Tensor]:
    overshoot = _overshoot_strength(
        mu_sigma=mu_sigma,
        sigma_qe_nuwro=sigma_qe_nuwro,
        overshoot_tau=overshoot_tau,
        eps=eps,
    )  # (batch,)
    physical = 1.0 - overshoot

    x_qe = fractions[:, 0]
    x_mec = fractions[:, 1]
    x_spp = fractions[:, 2]

    # 1) Heuristic anchor (BC-like imitation).
    l_heur = _weighted_mean(
        heuristic_loss_per_sample(
            fractions=fractions,
            heuristic_fractions=heuristic_fractions,
        ),
        sample_weight=sample_weight,
        eps=eps,
    )

    # 2) QE consistency in physical regime (retain existing NuWro dead-zone).
    l_dead_zone = dead_zone_nuwro_loss_per_sample(
        fractions=fractions,
        mu_sigma=mu_sigma,
        sigma_qe_nuwro=sigma_qe_nuwro,
        sigma_std=sigma_std,
        alpha=alpha,
        eps=eps,
    )
    l_nuwro_physical = _weighted_mean(physical * l_dead_zone, sample_weight, eps=eps)

    # 3) Explicit overshoot regime.
    l_qe_overshoot = _weighted_mean(
        overshoot * tf.square(x_qe - 1.0),
        sample_weight,
        eps=eps,
    )
    l_channels_overshoot = _weighted_mean(
        overshoot * (tf.square(x_mec) + tf.square(x_spp)),
        sample_weight,
        eps=eps,
    )

    # 4) Conditional MEC/SPP suppression before QE peak, only when overshoot is active.
    omega = tf.reshape(omega, (-1,))
    omega_peak = tf.reshape(omega_peak, (-1,))
    before_peak = tf.math.sigmoid((omega_peak - omega) / peak_mask_tau)  # (batch,)
    l_channels_peak = _weighted_mean(
        overshoot * before_peak * (tf.square(x_mec) + tf.square(x_spp)),
        sample_weight,
        eps=eps,
    )

    l_smooth = smoothness_loss(fractions=fractions, omega=omega, q2=q2)

    l_total = (
        weights.lambda_heur * l_heur
        + weights.lambda_nuwro * l_nuwro_physical
        + lambda_overshoot_qe * l_qe_overshoot
        + lambda_overshoot_channels * l_channels_overshoot
        + lambda_mec_spp_suppress * l_channels_peak
        + weights.lambda_smooth * l_smooth
    )
    return {
        "total": l_total,
        "heur": l_heur,
        "nuwro": l_nuwro_physical,
        "overshoot_qe": l_qe_overshoot,
        "overshoot_channels": l_channels_overshoot,
        "channels_peak": l_channels_peak,
        "smooth": l_smooth,
    }


def _expected_fractions_from_alpha(alpha: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
    alpha = tf.convert_to_tensor(alpha)
    alpha0 = tf.reduce_sum(alpha, axis=-1, keepdims=True)
    return alpha / tf.maximum(alpha0, eps)


def dirichlet_kl_divergence(
    a: tf.Tensor, b: tf.Tensor, eps: float = 1e-8
) -> tf.Tensor:
    """KL(Dir(a) || Dir(b)) per sample.

    Shapes:
      a, b: (batch, K)
      returns: (batch,)
    """
    a = tf.convert_to_tensor(a)
    b = tf.convert_to_tensor(b)
    a0 = tf.reduce_sum(a, axis=-1)  # (batch,)
    b0 = tf.reduce_sum(b, axis=-1)  # (batch,)

    # Terms from the standard closed-form KL between Dirichlets.
    term_lgamma = tf.math.lgamma(a0) - tf.reduce_sum(tf.math.lgamma(a), axis=-1)
    term_lgamma -= tf.math.lgamma(b0) - tf.reduce_sum(tf.math.lgamma(b), axis=-1)

    digamma_a0 = tf.math.digamma(a0)  # (batch,)
    digamma_a = tf.math.digamma(a)  # (batch, K)
    term_digamma = tf.reduce_sum((a - b) * (digamma_a - tf.expand_dims(digamma_a0, -1)), axis=-1)
    kl = term_lgamma + term_digamma
    return tf.maximum(kl, 0.0)  # numerical safety


def dirichlet_entropy(alpha: tf.Tensor, eps: float = 1e-8) -> tf.Tensor:
    """Entropy H(Dir(alpha)) per sample."""
    alpha = tf.convert_to_tensor(alpha)
    k = tf.cast(tf.shape(alpha)[-1], tf.float32)
    alpha0 = tf.reduce_sum(alpha, axis=-1, keepdims=True)  # (batch,1)
    alpha0_s = tf.maximum(alpha0, eps)

    # ln B(alpha) = sum(lgamma(alpha_i)) - lgamma(sum(alpha_i))
    lnB = tf.reduce_sum(tf.math.lgamma(alpha), axis=-1) - tf.math.lgamma(tf.squeeze(alpha0_s, axis=-1))

    digamma_alpha0 = tf.math.digamma(tf.squeeze(alpha0_s, axis=-1))  # (batch,)
    digamma_alpha = tf.math.digamma(alpha)  # (batch,K)

    # H = lnB + (alpha0 - K)*digamma(alpha0) - sum((alpha_i - 1)*digamma(alpha_i))
    h = (
        lnB
        + (tf.squeeze(alpha0_s, axis=-1) - k) * digamma_alpha0
        - tf.reduce_sum((alpha - 1.0) * digamma_alpha, axis=-1)
    )
    return h


def total_loss_dirichlet(
    alpha: tf.Tensor,
    heuristic_fractions: tf.Tensor,
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    sigma_std: tf.Tensor,
    omega: tf.Tensor,
    q2: tf.Tensor,
    weights: LossWeights,
    overshoot_tau: float,
    lambda_overshoot_qe: float,
    lambda_overshoot_channels: float,
    dirichlet_prior_c: float,
    lambda_entropy: float,
    peak_mask_tau: float,  # unused (kept for signature symmetry)
    omega_peak: tf.Tensor | None = None,  # unused (kept for signature symmetry)
    sample_weight: tf.Tensor | None = None,
    eps: float = 1e-8,
) -> Dict[str, tf.Tensor]:
    """Dirichlet (Bayesian) loss using expected fractions."""
    # Expected fractions from alpha.
    x = _expected_fractions_from_alpha(alpha, eps=eps)
    x_qe = x[:, 0]
    x_mec = x[:, 1]
    x_spp = x[:, 2]

    overshoot = _overshoot_strength(
        mu_sigma=mu_sigma,
        sigma_qe_nuwro=sigma_qe_nuwro,
        overshoot_tau=overshoot_tau,
        eps=eps,
    )
    physical = 1.0 - overshoot

    # 1) BC prior as KL divergence between Dir(tilde_alpha) and Dir(alpha).
    heur = tf.convert_to_tensor(heuristic_fractions, dtype=tf.float32)
    # Avoid exact zeros which make the Dirichlet prior ill-defined.
    heur_clamped = tf.maximum(heur, 1e-6)
    tilde_alpha = dirichlet_prior_c * heur_clamped  # (batch, K)

    l_bc = _weighted_mean(
        dirichlet_kl_divergence(a=tilde_alpha, b=alpha, eps=eps),
        sample_weight=sample_weight,
        eps=eps,
    )

    # 2) QE likelihood in the physical regime (scaled by ensemble variance).
    mu_sigma = tf.reshape(mu_sigma, (-1,))
    sigma_qe_nuwro = tf.reshape(sigma_qe_nuwro, (-1,))
    sigma_std = tf.reshape(sigma_std, (-1,))

    sigma_qe_pred = x_qe * mu_sigma
    denom = tf.square(sigma_std) + eps
    l_qe_physical_per_sample = tf.square(sigma_qe_pred - sigma_qe_nuwro) / denom
    l_qe_physical = _weighted_mean(
        physical * l_qe_physical_per_sample,
        sample_weight=sample_weight,
        eps=eps,
    )

    # 3) Overshoot constraint (force QE ~ 1 and suppress MEC/SPP).
    l_qe_overshoot = _weighted_mean(
        overshoot * tf.square(x_qe - 1.0),
        sample_weight=sample_weight,
        eps=eps,
    )
    l_channels_overshoot = _weighted_mean(
        overshoot * (tf.square(x_mec) + tf.square(x_spp)),
        sample_weight=sample_weight,
        eps=eps,
    )
    l_overshoot = l_qe_overshoot + l_channels_overshoot

    # 4) Entropy regularization to avoid overconfident incorrect decompositions.
    h = dirichlet_entropy(alpha)
    l_entropy = -lambda_entropy * _weighted_mean(h, sample_weight=sample_weight, eps=eps)

    # 5) Smoothness over expected fractions.
    l_smooth = smoothness_loss(fractions=x, omega=omega, q2=q2)

    l_total = (
        weights.lambda_heur * l_bc
        + weights.lambda_nuwro * l_qe_physical
        + lambda_overshoot_qe * l_qe_overshoot
        + lambda_overshoot_channels * l_channels_overshoot
        + l_entropy
        + weights.lambda_smooth * l_smooth
    )

    return {
        "total": l_total,
        "heur": l_bc,
        "nuwro": l_qe_physical,
        "overshoot_qe": l_qe_overshoot,
        "overshoot_channels": l_channels_overshoot,
        "overshoot_total": l_overshoot,
        "entropy_term": l_entropy,
        "smooth": l_smooth,
    }
