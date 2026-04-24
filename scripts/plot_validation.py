"""Optional plotting utility for validation artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_heatmap(validation_dir: Path, out_dir: Path) -> None:
    heatmap_csv = validation_dir / "chi2_heatmap.csv"
    if not heatmap_csv.exists():
        raise FileNotFoundError(f"Missing file: {heatmap_csv}")

    df = pd.read_csv(heatmap_csv)
    pivot = df.pivot(index="Q2", columns="omega", values="chi2_mean").sort_index()

    plt.figure(figsize=(8, 6))
    image = plt.imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    plt.colorbar(image, label="Mean chi2")
    plt.title("2D chi2 Heatmap")
    plt.xlabel("omega index")
    plt.ylabel("Q2 index")
    plt.tight_layout()
    plt.savefig(out_dir / "chi2_heatmap.png", dpi=160)
    plt.close()


def plot_slices(validation_dir: Path, out_dir: Path) -> None:
    slices_csv = validation_dir / "omega_slices_hotspots.csv"
    stress_csv = validation_dir / "stress_overshoot_slices.csv"

    if slices_csv.exists():
        df = pd.read_csv(slices_csv).sort_values(["Q2", "omega"])
        plt.figure(figsize=(9, 6))
        for q2_value, group in df.groupby("Q2"):
            g = group.sort_values("omega")
            plt.plot(g["omega"], g["sigma_qe_pred"], label=f"QE pred Q2={q2_value:.3g}")
            plt.plot(g["omega"], g["sigma_mec_pred"], linestyle="--", label=f"MEC pred Q2={q2_value:.3g}")
            plt.plot(g["omega"], g["sigma_spp_pred"], linestyle=":", label=f"SPP pred Q2={q2_value:.3g}")
        plt.xlabel("omega")
        plt.ylabel("sigma")
        plt.title("Hotspot omega Slices")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(out_dir / "omega_slices_hotspots.png", dpi=160)
        plt.close()

    if stress_csv.exists():
        df = pd.read_csv(stress_csv).sort_values(["Q2", "omega"])
        plt.figure(figsize=(9, 6))
        for q2_value, group in df.groupby("Q2"):
            g = group.sort_values("omega")
            plt.plot(
                g["omega"],
                g["sigma_qe_pred"],
                label=f"QE pred Q2={q2_value:.3g}",
                alpha=0.8,
            )
            plt.fill_between(
                g["omega"],
                g["mu_sigma"] - g["sigma_std"],
                g["mu_sigma"] + g["sigma_std"],
                alpha=0.2,
                label=f"mu±std Q2={q2_value:.3g}",
            )
            plt.plot(g["omega"], g["sigma_qe_nuwro"], linestyle="--", label=f"NuWro QE Q2={q2_value:.3g}")
        plt.xlabel("omega")
        plt.ylabel("sigma")
        plt.title("Dead-Zone Stress Overlay (sigma_qe_nuwro > mu_sigma)")
        plt.legend(fontsize=7, ncol=2)
        plt.tight_layout()
        plt.savefig(out_dir / "stress_overshoot_overlay.png", dpi=160)
        plt.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot validation artifacts.")
    parser.add_argument(
        "--validation-dir",
        default="outputs/validation",
        help="Directory with exported validation CSV artifacts.",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/plots",
        help="Directory where PNG plots are saved.",
    )
    parser.add_argument(
        "--skip-heatmap",
        action="store_true",
        help="Skip heatmap plotting.",
    )
    parser.add_argument(
        "--skip-slices",
        action="store_true",
        help="Skip slice plotting.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validation_dir = Path(args.validation_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_heatmap:
        plot_heatmap(validation_dir, out_dir)
    if not args.skip_slices:
        plot_slices(validation_dir, out_dir)


if __name__ == "__main__":
    main()
