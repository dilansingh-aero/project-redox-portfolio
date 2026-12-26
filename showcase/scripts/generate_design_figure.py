"""Recreate the synthetic-only caution figure for the portfolio.

This script generates invented data only. It is intentionally self-contained;
it does not read project/provider files. Requires NumPy, SciPy and Matplotlib.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "redox-mpl"))

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

plt.rcParams["svg.hashsalt"] = "project-redox-plan-b-v1"


def simulate_pseudoreplication(
    *, models: int = 12, replicates: int = 8, experiments: int = 3000, seed: int = 13
) -> tuple[float, float]:
    """Return null rejection rates from invalid row-wise and model-level tests."""
    rng = np.random.default_rng(seed)
    rho = 0.8
    naive_reject = 0
    model_reject = 0
    for _ in range(experiments):
        score = rng.normal(size=models)
        shared = rng.normal(size=models) * np.sqrt(rho)
        noise = rng.normal(size=(models, replicates)) * np.sqrt(1 - rho)
        outcomes = shared[:, None] + noise
        _, naive_p = stats.pearsonr(np.repeat(score, replicates), outcomes.ravel())
        _, model_p = stats.pearsonr(score, outcomes.mean(axis=1))
        naive_reject += int(naive_p < 0.05)
        model_reject += int(model_p < 0.05)
    return naive_reject / experiments, model_reject / experiments


def simulate_lineage_confounding(
    *, seed: int = 20261215, models_per_lineage: int = 100
) -> tuple[float, float]:
    """Return pooled and lineage-residual correlations with no within-lineage link."""
    rng = np.random.default_rng(seed)
    lineage = np.repeat(np.arange(4), models_per_lineage)
    score = 1.3 * lineage + rng.normal(size=lineage.size)
    response = 1.1 * lineage + rng.normal(size=lineage.size)
    pooled = float(np.corrcoef(score, response)[0, 1])
    design = np.column_stack([np.ones(lineage.size), np.eye(4)[lineage, 1:]])
    x_resid = score - design @ np.linalg.lstsq(design, score, rcond=None)[0]
    y_resid = response - design @ np.linalg.lstsq(design, response, rcond=None)[0]
    adjusted = float(np.corrcoef(x_resid, y_resid)[0, 1])
    return pooled, adjusted


def main() -> None:
    naive, model = simulate_pseudoreplication()
    pooled, adjusted = simulate_lineage_confounding()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    color = ["#b9473f", "#2f7185"]

    axes[0].bar([0, 1], [naive, model], color=color, width=0.64)
    axes[0].axhline(
        0.05, color="#333333", linestyle="--", linewidth=1.2, label="Nominal 0.05"
    )
    axes[0].set_xticks(
        [0, 1], ["Treat 96 technical\nrows as independent", "Analyze 12 model\nmeans"]
    )
    axes[0].set_ylabel("Fraction of 3,000 null simulations with p < 0.05")
    axes[0].set_ylim(0, 0.58)
    axes[0].set_title(
        "A. Replicate rows inflate false positives", loc="left", weight="bold"
    )
    for x, value in enumerate((naive, model)):
        axes[0].text(x, value + 0.018, f"{value:.3f}", ha="center", weight="bold")
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].bar([0, 1], [pooled, adjusted], color=color, width=0.64)
    axes[1].axhline(0, color="#333333", linewidth=0.8)
    axes[1].set_xticks(
        [0, 1], ["Pooled across\n4 synthetic lineages", "After removing\nlineage means"]
    )
    axes[1].set_ylabel("Pearson correlation")
    axes[1].set_ylim(-0.1, 0.8)
    axes[1].set_title(
        "B. Shared lineage trends can mimic association", loc="left", weight="bold"
    )
    for x, value in enumerate((pooled, adjusted)):
        axes[1].text(
            x,
            value + (0.025 if value >= 0 else -0.045),
            f"{value:.3f}",
            ha="center",
            weight="bold",
        )

    fig.suptitle(
        "SYNTHETIC ONLY — design cautions, not biological evidence",
        fontsize=14,
        weight="bold",
    )
    fig.text(
        0.5,
        -0.02,
        "Invented Gaussian data; fixed seeds. Panel B is a partial-correlation illustration, not the proposed study model.",
        ha="center",
        fontsize=9,
    )
    output = (
        Path(__file__).resolve().parents[2]
        / "assets/figures/synthetic_design_cautions.svg"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(
        output.with_suffix(".png"),
        format="png",
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "Project Redox synthetic figure generator"},
    )
    print(f"pseudoreplication_rejection_rates={naive:.6f},{model:.6f}")
    print(f"lineage_pooled_adjusted_correlations={pooled:.6f},{adjusted:.6f}")
    print(f"figure={output}")


if __name__ == "__main__":
    main()
