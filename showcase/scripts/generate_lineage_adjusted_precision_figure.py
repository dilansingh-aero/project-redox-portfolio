"""Generate the lineage-adjusted precision figure from invented data.

This standalone OLS illustration uses no provider data. The analysis package
adds checks for missing and non-estimable inputs beyond these fixed examples.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "redox-mpl"))

import matplotlib.pyplot as plt
import numpy as np
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

plt.rcParams["svg.hashsalt"] = "project-redox-plan-b-v1"


def simulate_scenario(
    *,
    lineage_sizes: tuple[int, ...],
    within_score_sds: tuple[float, ...],
    seed: int,
    repetitions: int = 500,
) -> tuple[float, float, float, float]:
    """Return mean CI width, width MCSE, Holm rejection rate, and rejection MCSE."""
    score_means = np.asarray((-1.0, -0.3, 0.4, 1.0), dtype=float)
    response_means = np.asarray((-1.5, -0.5, 0.6, 1.4), dtype=float)
    effects = np.asarray((0.30, 0.0, 0.0, 0.0), dtype=float)
    missingness = np.asarray((0.05, 0.10, 0.20, 0.15), dtype=float)
    covariance = np.full((4, 4), 0.35, dtype=float)
    np.fill_diagonal(covariance, 1.0)
    lineage = np.repeat(np.arange(4), lineage_sizes)
    n_models = len(lineage)
    rng = np.random.default_rng(seed)
    widths: list[float] = []
    rejected: list[bool] = []

    for _ in range(repetitions):
        score = (
            score_means[lineage]
            + rng.normal(size=n_models) * np.asarray(within_score_sds)[lineage]
        )
        within_score = score - score_means[lineage]
        errors = rng.multivariate_normal(np.zeros(4), covariance, size=n_models)
        response = (
            response_means[lineage, None] + within_score[:, None] * effects + errors
        )
        observed = rng.random((n_models, 4)) >= missingness
        p_values = np.ones(4, dtype=float)
        fitted: list[tuple[float, float] | None] = [None] * 4

        for compound in range(4):
            keep = observed[:, compound]
            x = score[keep]
            y = response[keep, compound]
            groups = lineage[keep]
            if len(x) < 3:
                continue
            x_sd = float(np.std(x, ddof=1))
            if not np.isfinite(x_sd) or x_sd == 0:
                continue
            x_scaled = (x - np.mean(x)) / x_sd
            design = np.column_stack((np.ones(len(x)), x_scaled, np.eye(4)[groups, 1:]))
            if np.linalg.matrix_rank(design) < design.shape[1]:
                continue
            fit = sm.OLS(y, design, hasconst=True).fit()
            coefficient = float(fit.params[1] / x_sd)
            standard_error = float(fit.bse[1] / x_sd)
            p_value = float(fit.pvalues[1])
            ci = fit.conf_int(alpha=0.05)[1] / x_sd
            if not np.isfinite([coefficient, standard_error, p_value, *ci]).all():
                continue
            p_values[compound] = p_value
            fitted[compound] = (float(ci[0]), float(ci[1]))

        adjusted = multipletests(p_values, alpha=0.05, method="holm")[1]
        if fitted[0] is not None:
            widths.append(fitted[0][1] - fitted[0][0])
            rejected.append(bool(adjusted[0] < 0.05))

    detection = float(np.mean(rejected))
    return (
        float(np.mean(widths)),
        float(np.std(widths, ddof=1) / np.sqrt(len(widths))),
        detection,
        float(np.sqrt(detection * (1 - detection) / repetitions)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    scenarios = (
        (
            "100 models; ordinary within-lineage variation",
            simulate_scenario(
                lineage_sizes=(40, 30, 20, 10),
                within_score_sds=(1.0, 0.8, 0.6, 0.4),
                seed=25,
            ),
        ),
        (
            "100 models; low within-lineage variation",
            simulate_scenario(
                lineage_sizes=(40, 30, 20, 10),
                within_score_sds=(0.18, 0.14, 0.11, 0.08),
                seed=23,
            ),
        ),
        (
            "40 models; ordinary within-lineage variation",
            simulate_scenario(
                lineage_sizes=(20, 10, 6, 4),
                within_score_sds=(1.0, 0.8, 0.6, 0.4),
                seed=24,
            ),
        ),
    )
    print(
        "scenario | mean_95_ci_width | width_MCSE | Holm_rejection_probability | rejection_MC_SE"
    )
    for label, (ci_width, width_mcse, rejection, rejection_mcse) in scenarios:
        print(
            f"{label} | {ci_width:.6f} | {width_mcse:.6f} | {rejection:.6f} | {rejection_mcse:.6f}"
        )

    labels = [item[0] for item in scenarios]
    widths = [item[1][0] for item in scenarios]
    width_mcse = [item[1][1] for item in scenarios]
    rejection = [item[1][2] for item in scenarios]
    mcse = [item[1][3] for item in scenarios]
    positions = np.arange(len(scenarios))
    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    offset = 0.17
    width_bars = ax.bar(
        positions - offset, widths, 0.34, color="#376f8e", yerr=width_mcse, capsize=3
    )
    ax.set_ylabel("Mean 95% confidence interval width (raw score-unit slope)")
    ax.set_xticks(positions, [label.replace("; ", "\n") for label in labels])
    ax.set_ylim(0, max(widths) * 1.2)
    ax.set_title("SYNTHETIC DATA — NOT BIOLOGICAL RESULTS", weight="bold", pad=16)
    second = ax.twinx()
    rejection_bars = second.bar(
        positions + offset,
        rejection,
        0.34,
        color="#c56c40",
        yerr=mcse,
        capsize=3,
    )
    second.set_ylabel("Holm rejection probability for the one active compound")
    second.set_ylim(0, 1)
    ax.bar_label(width_bars, fmt="%.2f", padding=3, fontsize=9)
    second.bar_label(rejection_bars, fmt="%.3f", padding=3, fontsize=9)
    ax.legend(
        [width_bars, rejection_bars],
        ["Mean 95% CI width", "Holm rejection probability"],
        loc="upper right",
        frameon=False,
    )
    fig.text(
        0.5,
        -0.025,
        "Common synthetic within-lineage slope = 0.30; 500 runs/scenario; whiskers ±1 Monte Carlo SE; four lineages; MCAR loss 5/10/20/15%; residual correlation 0.35.",
        ha="center",
        fontsize=8,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(
        args.output.with_suffix(".png"),
        format="png",
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "Project Redox synthetic figure generator"},
    )
    print(f"figure={args.output}")


if __name__ == "__main__":
    main()
