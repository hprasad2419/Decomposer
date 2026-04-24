# TensorFlow PINN Decomposer

This project decomposes an inclusive electron-nucleus cross-section into QE/MEC/SPP channels with physics-informed constraints.

## Expected Data Schema

The training CSV path is configured in `config.yaml` under `paths.data_csv`. Required columns:

- `E_beam`
- `theta`
- `omega`
- `cos_theta`
- `Q2`
- `mu_sigma`
- `sigma_std`
- `sigma_qe_nuwro`

Optional heuristic columns:

- `x_qe_heur`
- `x_mec_heur`
- `x_spp_heur`

If heuristic columns are missing, defaults are generated from `sigma_qe_nuwro / mu_sigma` with `x_qe` clipped to `[0, 1]`, and the remainder split evenly between MEC and SPP.

## Training

Install dependencies (example):

```bash
pip install -r requirements.txt
```

Run training:

```bash
python train.py --config config.yaml
```

Validation split and early stopping are configurable in `config.yaml`:

- `training.val_fraction`
- `training.seed`
- `training.early_stopping_patience`
- `training.early_stopping_min_delta`

## Outputs

Training artifacts are saved in `outputs/`:

- `outputs/checkpoints/best_model.keras`
- `outputs/training_history.csv`
- `outputs/validation/predictions_full.csv`
- `outputs/validation/chi2_heatmap.csv`
- `outputs/validation/omega_slices_hotspots.csv`
- `outputs/validation/stress_overshoot_slices.csv`

Optional plotting (after training):

```bash
python scripts/plot_validation.py --validation-dir outputs/validation --out-dir outputs/plots
```

You can skip specific plots:

```bash
python scripts/plot_validation.py --skip-heatmap
python scripts/plot_validation.py --skip-slices
```

## Project Layout

- `models/decomposer_net.py`: Softmax MLP decomposer.
- `models/ensemble_wrapper.py`: Utility for inclusive ensemble mean/std.
- `trainer/loss_functions.py`: Heuristic, dead-zone, smoothness, total loss.
- `trainer/curriculum.py`: Phase-based lambda schedule.
- `train.py`: End-to-end train + validation export entrypoint.
