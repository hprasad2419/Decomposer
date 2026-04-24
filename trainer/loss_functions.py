"""Loss terms for PINN decomposition training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import tensorflow as tf


def heuristic_loss(fractions: tf.Tensor, heuristic_fractions: tf.Tensor) -> tf.Tensor:
    """MSE anchor loss against heuristic channel fractions."""
    return tf.reduce_mean(tf.square(fractions - heuristic_fractions))


def dead_zone_nuwro_loss(
    fractions: tf.Tensor,
    mu_sigma: tf.Tensor,
    sigma_qe_nuwro: tf.Tensor,
    sigma_std: tf.Tensor,
    alpha: float = 1.0,
) -> tf.Tensor:
    """Epsilon-insensitive QE loss with uncertainty-scaled dead zone."""
    x_qe = fractions[:, 0]
    mu_sigma = tf.reshape(mu_sigma, (-1,))
    sigma_qe_nuwro = tf.reshape(sigma_qe_nuwro, (-1,))
    sigma_std = tf.reshape(sigma_std, (-1,))
    residual = tf.abs(x_qe * mu_sigma - sigma_qe_nuwro) - alpha * sigma_std
    clipped = tf.maximum(0.0, residual)
    return tf.reduce_mean(tf.square(clipped))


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
) -> Dict[str, tf.Tensor]:
    l_heur = heuristic_loss(fractions, heuristic_fractions)
    l_nuwro = dead_zone_nuwro_loss(
        fractions=fractions,
        mu_sigma=mu_sigma,
        sigma_qe_nuwro=sigma_qe_nuwro,
        sigma_std=sigma_std,
        alpha=alpha,
    )
    l_smooth = smoothness_loss(fractions=fractions, omega=omega, q2=q2)
    l_total = (
        weights.lambda_heur * l_heur
        + weights.lambda_nuwro * l_nuwro
        + weights.lambda_smooth * l_smooth
    )
    return {
        "total": l_total,
        "heur": l_heur,
        "nuwro": l_nuwro,
        "smooth": l_smooth,
    }
