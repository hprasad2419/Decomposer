"""Main entry point for TensorFlow PINN decomposer training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml

from models.decomposer_net import (
    DecomposerConfig,
    build_decomposer,
    build_dirichlet_decomposer,
    expected_fractions_from_alpha,
    recover_channel_cross_sections,
)
from trainer.curriculum import CurriculumConfig, get_loss_weights
from trainer.loss_functions import total_loss, total_loss_dirichlet

REQUIRED_COLUMNS = [
    "E_beam",
    "theta",
    "omega",
    "cos_theta",
    "Q2",
    "mu_sigma",
    "sigma_std",
    "sigma_qe_nuwro",
]
HEURISTIC_COLUMNS = ["x_qe_heur", "x_mec_heur", "x_spp_heur"]


def load_config(config_path: Path) -> Dict:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_heuristics(df: pd.DataFrame) -> np.ndarray:
    if all(col in df.columns for col in HEURISTIC_COLUMNS):
        heur = df[HEURISTIC_COLUMNS].to_numpy(dtype=np.float32)
    else:
        ratio = np.divide(
            df["sigma_qe_nuwro"].to_numpy(dtype=np.float32),
            df["mu_sigma"].to_numpy(dtype=np.float32),
            out=np.zeros(len(df), dtype=np.float32),
            where=df["mu_sigma"].to_numpy(dtype=np.float32) != 0.0,
        )
        x_qe = np.clip(ratio, 0.0, 1.0)
        rest = 1.0 - x_qe
        x_mec = rest * 0.5
        x_spp = rest * 0.5
        heur = np.stack([x_qe, x_mec, x_spp], axis=1)
    row_sums = np.sum(heur, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    return heur / row_sums


def _savgol_smooth(y: np.ndarray, window_length: int, polyorder: int) -> np.ndarray:
    """Pure-numpy Savitzky-Golay-like smoother (no SciPy dependency)."""
    if window_length % 2 == 0:
        window_length += 1
    if window_length < polyorder + 2:
        return y
    if len(y) < window_length:
        # Degrade gracefully when the group is small.
        return y

    half = window_length // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    A = np.vander(x, polyorder + 1, increasing=True)  # (window, polyorder+1)
    # Coefficients for the value at the center position (deriv=0).
    coeffs = np.linalg.pinv(A)[0]  # (window,)

    y_pad = np.pad(y.astype(np.float32), (half, half), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(y_pad, window_length)
    return win @ coeffs


def _compute_omega_peak(df: pd.DataFrame, cfg: Dict) -> np.ndarray:
    """Estimate omega_peak per (E_beam, theta) group from NuWro QE curve."""
    window_length = int(cfg.get("window_length", 11))
    polyorder = int(cfg.get("polyorder", 2))
    min_group_size = int(cfg.get("min_group_size", 5))

    omega_peak = np.zeros(len(df), dtype=np.float32)
    group_cols = ["E_beam", "theta"]

    # Group by the physical bins used in the dataset.
    for _, group in df.groupby(group_cols, sort=False):
        idx = group.index.to_numpy()
        group_sorted = group.sort_values("omega")
        omega = group_sorted["omega"].to_numpy(dtype=np.float32)
        sigma = group_sorted["sigma_qe_nuwro"].to_numpy(dtype=np.float32)

        n = len(sigma)
        if n == 0:
            continue
        if n < min_group_size:
            omega_peak[idx] = omega[int(np.argmax(sigma))]
            continue

        # Choose an odd window length <= group size.
        wl = min(window_length, n)
        if wl % 2 == 0:
            wl = max(3, wl - 1)

        sigma_smooth = _savgol_smooth(sigma, window_length=wl, polyorder=polyorder)

        if n < 3:
            omega_peak[idx] = omega[0]
            continue

        # Central finite differences derivative d(sigma)/d(omega), aligned to omega[1:-1].
        denom = (omega[2:] - omega[:-2]) + 1.0e-12
        d_sigma = (sigma_smooth[2:] - sigma_smooth[:-2]) / denom  # (n-2,)

        # Find the first positive->nonpositive zero crossing.
        peak_val = omega[int(np.argmax(sigma_smooth))]
        for i in range(1, n - 1):
            if d_sigma[i - 1] > 0.0 and d_sigma[i] <= 0.0:
                peak_val = omega[i]
                break

        omega_peak[idx] = peak_val

    return omega_peak


def load_dataset(
    csv_path: Path, omega_peak_cfg: Dict | None = None
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    features = np.column_stack(
        [
            df["E_beam"].to_numpy(dtype=np.float32) / 20.0,
            df["theta"].to_numpy(dtype=np.float32),
            df["omega"].to_numpy(dtype=np.float32) / 20.0,
            df["cos_theta"].to_numpy(dtype=np.float32),
            df["Q2"].to_numpy(dtype=np.float32) / 100.0,
            df["mu_sigma"].to_numpy(dtype=np.float32),
        ]
    ).astype(np.float32)

    data = {
        "features": features,
        "mu_sigma": df["mu_sigma"].to_numpy(dtype=np.float32),
        "sigma_std": df["sigma_std"].to_numpy(dtype=np.float32),
        "sigma_qe_nuwro": df["sigma_qe_nuwro"].to_numpy(dtype=np.float32),
        "omega": df["omega"].to_numpy(dtype=np.float32),
        "q2": df["Q2"].to_numpy(dtype=np.float32),
        "heuristic": _build_heuristics(df).astype(np.float32),
    }

    omega_peak_cfg = omega_peak_cfg or {}
    data["omega_peak"] = _compute_omega_peak(df=df, cfg=omega_peak_cfg)
    return data, df


def split_dataset(
    data: Dict[str, np.ndarray],
    frame: pd.DataFrame,
    val_fraction: float,
    seed: int,
) -> Tuple[Dict[str, np.ndarray], pd.DataFrame, Dict[str, np.ndarray], pd.DataFrame]:
    if not (0.0 <= val_fraction < 1.0):
        raise ValueError("training.val_fraction must satisfy 0.0 <= val_fraction < 1.0")
    n = len(frame)
    if n == 0:
        raise ValueError("Input dataset is empty.")

    rng = np.random.default_rng(seed)
    indices = np.arange(n)
    rng.shuffle(indices)
    val_size = int(n * val_fraction)
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    if len(train_idx) == 0:
        raise ValueError("Validation fraction too high; no training samples remain.")

    def _slice(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
        return arr[idx]

    train_data = {k: _slice(v, train_idx) for k, v in data.items()}
    train_frame = frame.iloc[train_idx].reset_index(drop=True)

    val_data = {k: _slice(v, val_idx) for k, v in data.items()}
    val_frame = frame.iloc[val_idx].reset_index(drop=True)
    return train_data, train_frame, val_data, val_frame


def _make_tf_dataset(data: Dict[str, np.ndarray], batch_size: int, shuffle: bool) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices(data)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(data["features"]), reshuffle_each_iteration=True)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def export_validation_artifacts(
    output_dir: Path,
    frame: pd.DataFrame,
    fractions: np.ndarray,
    alpha=None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sigma_pred = fractions * frame["mu_sigma"].to_numpy(dtype=np.float32)[:, None]
    sigma_total_pred = sigma_pred.sum(axis=1)
    chi2 = np.square(
        np.divide(
            sigma_total_pred - frame["mu_sigma"].to_numpy(dtype=np.float32),
            frame["sigma_std"].to_numpy(dtype=np.float32),
            out=np.zeros(len(frame), dtype=np.float32),
            where=frame["sigma_std"].to_numpy(dtype=np.float32) > 0.0,
        )
    )

    out = frame.copy()
    out["x_qe"] = fractions[:, 0]
    out["x_mec"] = fractions[:, 1]
    out["x_spp"] = fractions[:, 2]
    out["sigma_qe_pred"] = sigma_pred[:, 0]
    out["sigma_mec_pred"] = sigma_pred[:, 1]
    out["sigma_spp_pred"] = sigma_pred[:, 2]
    out["sigma_total_pred"] = sigma_total_pred
    out["chi2"] = chi2

    if alpha is not None:
        alpha = np.asarray(alpha, dtype=np.float32)
        alpha_sum = np.sum(alpha, axis=1, keepdims=True)  # (N,1)
        alpha_sum_safe = np.maximum(alpha_sum, 1e-8)
        var = (alpha * (alpha_sum_safe - alpha)) / (
            np.square(alpha_sum_safe) * (alpha_sum_safe + 1.0)
        )
        out["alpha_sum"] = alpha_sum.squeeze(axis=1)
        out["Var_x_qe"] = var[:, 0]
        out["Var_x_mec"] = var[:, 1]
        out["Var_x_spp"] = var[:, 2]

    out.to_csv(output_dir / "predictions_full.csv", index=False)

    heatmap = (
        out.groupby(["Q2", "omega"], as_index=False)["chi2"]
        .mean()
        .rename(columns={"chi2": "chi2_mean"})
    )
    heatmap.to_csv(output_dir / "chi2_heatmap.csv", index=False)

    hotspots = heatmap.sort_values("chi2_mean", ascending=False).head(5)
    hotspot_rows = []
    for _, row in hotspots.iterrows():
        mask = (out["Q2"] == row["Q2"]) & (out["omega"] == row["omega"])
        hotspot_rows.append(out.loc[mask])
    if hotspot_rows:
        pd.concat(hotspot_rows, ignore_index=True).to_csv(
            output_dir / "omega_slices_hotspots.csv",
            index=False,
        )

    stress = out[out["sigma_qe_nuwro"] > out["mu_sigma"]].copy()
    stress.to_csv(output_dir / "stress_overshoot_slices.csv", index=False)


def evaluate_dataset(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    output_mode: str,
    overshoot_tau: float,
    lambda_overshoot_qe: float,
    lambda_overshoot_channels: float,
    lambda_mec_spp_suppress: float,
    peak_mask_tau: float,
    dirichlet_prior_c: float,
    lambda_entropy: float,
    alpha: float,
    weights,
) -> Dict[str, float]:
    totals = {"total": 0.0, "heur": 0.0, "nuwro": 0.0, "smooth": 0.0}
    steps = 0
    for batch in dataset:
        sample_weight = batch["sample_weight"] if "sample_weight" in batch else None
        if output_mode == "softmax":
            fractions = model(batch["features"], training=False)
            losses = total_loss(
                fractions=fractions,
                heuristic_fractions=batch["heuristic"],
                mu_sigma=batch["mu_sigma"],
                sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                sigma_std=batch["sigma_std"],
                omega=batch["omega"],
                q2=batch["q2"],
                omega_peak=batch["omega_peak"],
                alpha=alpha,
                weights=weights,
                overshoot_tau=overshoot_tau,
                lambda_overshoot_qe=lambda_overshoot_qe,
                lambda_overshoot_channels=lambda_overshoot_channels,
                lambda_mec_spp_suppress=lambda_mec_spp_suppress,
                peak_mask_tau=peak_mask_tau,
                sample_weight=sample_weight,
            )
        elif output_mode == "dirichlet":
            alpha_pred = model(batch["features"], training=False)
            losses = total_loss_dirichlet(
                alpha=alpha_pred,
                heuristic_fractions=batch["heuristic"],
                mu_sigma=batch["mu_sigma"],
                sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                sigma_std=batch["sigma_std"],
                omega=batch["omega"],
                q2=batch["q2"],
                weights=weights,
                overshoot_tau=overshoot_tau,
                lambda_overshoot_qe=lambda_overshoot_qe,
                lambda_overshoot_channels=lambda_overshoot_channels,
                dirichlet_prior_c=dirichlet_prior_c,
                lambda_entropy=lambda_entropy,
                peak_mask_tau=peak_mask_tau,
                omega_peak=batch.get("omega_peak", None),
                sample_weight=sample_weight,
            )
        else:
            raise ValueError(f"Unknown output_mode: {output_mode}")
        for key in totals:
            totals[key] += float(losses[key].numpy())
        steps += 1
    return {k: (v / max(1, steps)) for k, v in totals.items()}


def train(config: Dict) -> None:
    data_path = Path(config["paths"]["data_csv"])
    outputs_root = Path(config["paths"]["outputs_dir"])
    checkpoints_dir = outputs_root / "checkpoints"
    validation_dir = outputs_root / "validation"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    output_mode = str(config["model"].get("output_mode", "softmax"))

    data, frame = load_dataset(
        data_path, omega_peak_cfg=config.get("omega_peak", {})
    )
    train_data, train_frame, val_data, val_frame = split_dataset(
        data=data,
        frame=frame,
        val_fraction=float(config["training"]["val_fraction"]),
        seed=int(config["training"]["seed"]),
    )

    train_ds = _make_tf_dataset(
        data=train_data,
        batch_size=config["training"]["batch_size"],
        shuffle=True,
    )
    has_val = len(val_frame) > 0
    val_ds = None
    if has_val:
        val_ds = _make_tf_dataset(
            data=val_data,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
        )

    model_cfg = DecomposerConfig(
        input_dim=config["model"]["input_dim"],
        hidden_units=config["model"]["hidden_units"],
        hidden_layers=config["model"]["hidden_layers"],
        activation=config["model"]["activation"],
        output_dim=config["model"]["output_dim"],
    )
    if output_mode == "softmax":
        model = build_decomposer(model_cfg)
    elif output_mode == "dirichlet":
        model = build_dirichlet_decomposer(model_cfg)
    else:
        raise ValueError(f"Unknown model.output_mode: {output_mode}")

    curriculum_cfg = CurriculumConfig(**config["curriculum"])
    optimizer = tf.keras.optimizers.Adam(learning_rate=config["training"]["learning_rate"])

    loss_cfg = config["loss"]
    overshoot_tau = float(loss_cfg.get("overshoot_tau", 0.2))
    lambda_overshoot_qe = float(loss_cfg.get("lambda_overshoot_qe", 1.0))
    lambda_overshoot_channels = float(loss_cfg.get("lambda_overshoot_channels", 1.0))
    lambda_mec_spp_suppress = float(loss_cfg.get("lambda_mec_spp_suppress", 0.0))
    peak_mask_tau = float(loss_cfg.get("peak_mask_tau", 1.0))

    dirichlet_prior_c = float(loss_cfg.get("dirichlet_prior_c", 50.0))
    lambda_entropy = float(loss_cfg.get("lambda_entropy", 0.0))

    enable_iterative_refinement = bool(
        config["training"].get("enable_iterative_refinement", False)
    )
    iter_refine_epochs = int(config["training"].get("iter_refine_epochs", 30))
    iter_refine_lr = float(config["training"].get("iter_refine_lr", 0.0005))
    iter_refine_patience = int(config["training"].get("iter_refine_patience", 8))
    iter_refine_k = float(config["training"].get("iter_refine_k", 2.0))
    iter_refine_wmax = float(config["training"].get("iter_refine_wmax", 5.0))

    best_score = np.inf
    best_epoch = -1
    patience = int(config["training"]["early_stopping_patience"])
    min_delta = float(config["training"]["early_stopping_min_delta"])
    epochs_without_improvement = 0
    history = []
    epochs = config["training"]["epochs"]
    alpha = float(loss_cfg["alpha"])

    for epoch in range(epochs):
        weights = get_loss_weights(epoch, curriculum_cfg)
        epoch_totals = {"total": 0.0, "heur": 0.0, "nuwro": 0.0, "smooth": 0.0}
        steps = 0

        for batch in train_ds:
            with tf.GradientTape() as tape:
                sample_weight = batch["sample_weight"] if "sample_weight" in batch else None
                if output_mode == "softmax":
                    fractions = model(batch["features"], training=True)
                    losses = total_loss(
                        fractions=fractions,
                        heuristic_fractions=batch["heuristic"],
                        mu_sigma=batch["mu_sigma"],
                        sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                        sigma_std=batch["sigma_std"],
                        omega=batch["omega"],
                        q2=batch["q2"],
                        omega_peak=batch["omega_peak"],
                        alpha=alpha,
                        weights=weights,
                        overshoot_tau=overshoot_tau,
                        lambda_overshoot_qe=lambda_overshoot_qe,
                        lambda_overshoot_channels=lambda_overshoot_channels,
                        lambda_mec_spp_suppress=lambda_mec_spp_suppress,
                        peak_mask_tau=peak_mask_tau,
                        sample_weight=sample_weight,
                    )
                elif output_mode == "dirichlet":
                    alpha_pred = model(batch["features"], training=True)
                    losses = total_loss_dirichlet(
                        alpha=alpha_pred,
                        heuristic_fractions=batch["heuristic"],
                        mu_sigma=batch["mu_sigma"],
                        sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                        sigma_std=batch["sigma_std"],
                        omega=batch["omega"],
                        q2=batch["q2"],
                        weights=weights,
                        overshoot_tau=overshoot_tau,
                        lambda_overshoot_qe=lambda_overshoot_qe,
                        lambda_overshoot_channels=lambda_overshoot_channels,
                        dirichlet_prior_c=dirichlet_prior_c,
                        lambda_entropy=lambda_entropy,
                        peak_mask_tau=peak_mask_tau,
                        omega_peak=batch["omega_peak"],
                        sample_weight=sample_weight,
                    )
                else:
                    raise ValueError(f"Unknown output_mode: {output_mode}")
            grads = tape.gradient(losses["total"], model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))

            for key in epoch_totals:
                epoch_totals[key] += float(losses[key].numpy())
            steps += 1

        metrics = {f"train_{k}": v / max(1, steps) for k, v in epoch_totals.items()}
        if has_val and val_ds is not None:
            val_metrics = evaluate_dataset(
                model=model,
                dataset=val_ds,
                output_mode=output_mode,
                overshoot_tau=overshoot_tau,
                lambda_overshoot_qe=lambda_overshoot_qe,
                lambda_overshoot_channels=lambda_overshoot_channels,
                lambda_mec_spp_suppress=lambda_mec_spp_suppress,
                peak_mask_tau=peak_mask_tau,
                dirichlet_prior_c=dirichlet_prior_c,
                lambda_entropy=lambda_entropy,
                alpha=alpha,
                weights=weights,
            )
            metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
        metrics.update(
            {
                "epoch": epoch,
                "lambda1": weights.lambda_heur,
                "lambda2": weights.lambda_nuwro,
                "lambda3": weights.lambda_smooth,
            }
        )
        history.append(metrics)
        print(json.dumps(metrics))

        monitor_key = "val_total" if has_val else "train_total"
        current_score = metrics[monitor_key]
        if current_score < (best_score - min_delta):
            best_score = current_score
            best_epoch = epoch
            epochs_without_improvement = 0
            model.save(checkpoints_dir / "best_model.keras")
        else:
            epochs_without_improvement += 1

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                json.dumps(
                    {
                        "event": "early_stopping",
                        "epoch": epoch,
                        "best_epoch": best_epoch,
                        "monitor": monitor_key,
                        "best_score": best_score,
                    }
                )
            )
            break

    pd.DataFrame(history).to_csv(outputs_root / "training_history.csv", index=False)

    best_model_path = checkpoints_dir / "best_model.keras"
    if best_model_path.exists():
        model = tf.keras.models.load_model(best_model_path)

    # Optional refinement stage: reweight high-error QE samples.
    if enable_iterative_refinement:
        refined_model_path = checkpoints_dir / "best_model_refined.keras"
        batch_size = int(config["training"]["batch_size"])
        eps = 1.0e-8

        if output_mode == "softmax":
            fractions_train = model.predict(
                train_data["features"], batch_size=batch_size, verbose=0
            )
            sigma_qe_pred = fractions_train[:, 0] * train_data["mu_sigma"]
        else:
            alpha_train = model.predict(
                train_data["features"], batch_size=batch_size, verbose=0
            )
            fractions_train = expected_fractions_from_alpha(
                tf.convert_to_tensor(alpha_train)
            ).numpy()
            sigma_qe_pred = fractions_train[:, 0] * train_data["mu_sigma"]

        residual = np.abs(sigma_qe_pred - train_data["sigma_qe_nuwro"]) / (
            train_data["sigma_std"] + eps
        )
        residual_mean = float(np.mean(residual)) + eps
        residual_norm = residual / residual_mean

        sample_weight = 1.0 + iter_refine_k * residual_norm
        sample_weight = np.clip(sample_weight, 1.0, iter_refine_wmax).astype(np.float32)

        train_data_refine = dict(train_data)
        train_data_refine["sample_weight"] = sample_weight
        train_ds_refine = _make_tf_dataset(
            data=train_data_refine, batch_size=batch_size, shuffle=True
        )

        optimizer_refine = tf.keras.optimizers.Adam(learning_rate=iter_refine_lr)
        best_score_refine = np.inf
        best_epoch_refine = -1
        epochs_without_improvement = 0
        patience_refine = int(iter_refine_patience)
        epochs_refine = int(iter_refine_epochs)

        for epoch in range(epochs_refine):
            weights = get_loss_weights(epoch, curriculum_cfg)
            epoch_totals = {"total": 0.0, "heur": 0.0, "nuwro": 0.0, "smooth": 0.0}
            steps = 0

            for batch in train_ds_refine:
                with tf.GradientTape() as tape:
                    sample_weight_batch = batch["sample_weight"]
                    if output_mode == "softmax":
                        fractions = model(batch["features"], training=True)
                        losses = total_loss(
                            fractions=fractions,
                            heuristic_fractions=batch["heuristic"],
                            mu_sigma=batch["mu_sigma"],
                            sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                            sigma_std=batch["sigma_std"],
                            omega=batch["omega"],
                            q2=batch["q2"],
                            omega_peak=batch["omega_peak"],
                            alpha=alpha,
                            weights=weights,
                            overshoot_tau=overshoot_tau,
                            lambda_overshoot_qe=lambda_overshoot_qe,
                            lambda_overshoot_channels=lambda_overshoot_channels,
                            lambda_mec_spp_suppress=lambda_mec_spp_suppress,
                            peak_mask_tau=peak_mask_tau,
                            sample_weight=sample_weight_batch,
                        )
                    else:
                        alpha_pred = model(batch["features"], training=True)
                        losses = total_loss_dirichlet(
                            alpha=alpha_pred,
                            heuristic_fractions=batch["heuristic"],
                            mu_sigma=batch["mu_sigma"],
                            sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                            sigma_std=batch["sigma_std"],
                            omega=batch["omega"],
                            q2=batch["q2"],
                            weights=weights,
                            overshoot_tau=overshoot_tau,
                            lambda_overshoot_qe=lambda_overshoot_qe,
                            lambda_overshoot_channels=lambda_overshoot_channels,
                            dirichlet_prior_c=dirichlet_prior_c,
                            lambda_entropy=lambda_entropy,
                            peak_mask_tau=peak_mask_tau,
                            omega_peak=batch["omega_peak"],
                            sample_weight=sample_weight_batch,
                        )

                grads = tape.gradient(losses["total"], model.trainable_variables)
                optimizer_refine.apply_gradients(
                    zip(grads, model.trainable_variables)
                )

                for key in epoch_totals:
                    epoch_totals[key] += float(losses[key].numpy())
                steps += 1

            metrics = {f"train_{k}": v / max(1, steps) for k, v in epoch_totals.items()}
            if has_val and val_ds is not None:
                val_metrics = evaluate_dataset(
                    model=model,
                    dataset=val_ds,
                    output_mode=output_mode,
                    overshoot_tau=overshoot_tau,
                    lambda_overshoot_qe=lambda_overshoot_qe,
                    lambda_overshoot_channels=lambda_overshoot_channels,
                    lambda_mec_spp_suppress=lambda_mec_spp_suppress,
                    peak_mask_tau=peak_mask_tau,
                    dirichlet_prior_c=dirichlet_prior_c,
                    lambda_entropy=lambda_entropy,
                    alpha=alpha,
                    weights=weights,
                )
                metrics.update({f"val_{k}": v for k, v in val_metrics.items()})

            monitor_key = "val_total" if has_val else "train_total"
            current_score = metrics[monitor_key]
            if current_score < (best_score_refine - min_delta):
                best_score_refine = current_score
                best_epoch_refine = epoch
                epochs_without_improvement = 0
                model.save(refined_model_path)
            else:
                epochs_without_improvement += 1

            if patience_refine > 0 and epochs_without_improvement >= patience_refine:
                break

        if refined_model_path.exists():
            model = tf.keras.models.load_model(refined_model_path)

    alpha_pred = None
    if output_mode == "softmax":
        fractions = model.predict(
            data["features"],
            batch_size=config["training"]["batch_size"],
            verbose=0,
        )
    else:
        alpha_pred = model.predict(
            data["features"],
            batch_size=config["training"]["batch_size"],
            verbose=0,
        )
        fractions = expected_fractions_from_alpha(tf.convert_to_tensor(alpha_pred)).numpy()
    _ = recover_channel_cross_sections(
        fractions=tf.convert_to_tensor(fractions),
        mu_sigma=tf.convert_to_tensor(data["mu_sigma"]),
    )
    export_validation_artifacts(
        validation_dir, frame, fractions, alpha=alpha_pred
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train TensorFlow PINN decomposer.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    train(config)


if __name__ == "__main__":
    main()
