"""Utility wrappers for inclusive ensemble outputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class EnsembleSummary:
    mu_sigma: np.ndarray
    sigma_std: np.ndarray


def summarize_ensemble_predictions(predictions: np.ndarray) -> EnsembleSummary:
    """Compute inclusive mean and uncertainty from an ensemble matrix.

    Expected shape: (n_models, n_samples) or (n_models, n_samples, 1).
    """
    preds = np.asarray(predictions)
    if preds.ndim == 3 and preds.shape[-1] == 1:
        preds = preds[..., 0]
    if preds.ndim != 2:
        raise ValueError("predictions must have shape (n_models, n_samples)")
    return EnsembleSummary(
        mu_sigma=preds.mean(axis=0),
        sigma_std=preds.std(axis=0),
    )
