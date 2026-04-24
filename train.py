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

from models.decomposer_net import DecomposerConfig, build_decomposer, recover_channel_cross_sections
from trainer.curriculum import CurriculumConfig, get_loss_weights
from trainer.loss_functions import total_loss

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


def load_dataset(csv_path: Path) -> Tuple[Dict[str, np.ndarray], pd.DataFrame]:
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
    alpha: float,
    weights,
) -> Dict[str, float]:
    totals = {"total": 0.0, "heur": 0.0, "nuwro": 0.0, "smooth": 0.0}
    steps = 0
    for batch in dataset:
        fractions = model(batch["features"], training=False)
        losses = total_loss(
            fractions=fractions,
            heuristic_fractions=batch["heuristic"],
            mu_sigma=batch["mu_sigma"],
            sigma_qe_nuwro=batch["sigma_qe_nuwro"],
            sigma_std=batch["sigma_std"],
            omega=batch["omega"],
            q2=batch["q2"],
            alpha=alpha,
            weights=weights,
        )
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

    data, frame = load_dataset(data_path)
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
    model = build_decomposer(model_cfg)

    curriculum_cfg = CurriculumConfig(**config["curriculum"])
    optimizer = tf.keras.optimizers.Adam(learning_rate=config["training"]["learning_rate"])

    best_score = np.inf
    best_epoch = -1
    patience = int(config["training"]["early_stopping_patience"])
    min_delta = float(config["training"]["early_stopping_min_delta"])
    epochs_without_improvement = 0
    history = []
    epochs = config["training"]["epochs"]
    alpha = float(config["loss"]["alpha"])

    for epoch in range(epochs):
        weights = get_loss_weights(epoch, curriculum_cfg)
        epoch_totals = {"total": 0.0, "heur": 0.0, "nuwro": 0.0, "smooth": 0.0}
        steps = 0

        for batch in train_ds:
            with tf.GradientTape() as tape:
                fractions = model(batch["features"], training=True)
                losses = total_loss(
                    fractions=fractions,
                    heuristic_fractions=batch["heuristic"],
                    mu_sigma=batch["mu_sigma"],
                    sigma_qe_nuwro=batch["sigma_qe_nuwro"],
                    sigma_std=batch["sigma_std"],
                    omega=batch["omega"],
                    q2=batch["q2"],
                    alpha=alpha,
                    weights=weights,
                )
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

    fractions = model.predict(
        data["features"],
        batch_size=config["training"]["batch_size"],
        verbose=0,
    )
    _ = recover_channel_cross_sections(
        fractions=tf.convert_to_tensor(fractions),
        mu_sigma=tf.convert_to_tensor(data["mu_sigma"]),
    )
    export_validation_artifacts(validation_dir, frame, fractions)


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
