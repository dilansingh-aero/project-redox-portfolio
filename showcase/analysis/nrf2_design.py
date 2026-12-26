"""Synthetic-only precision demonstrations for frozen NRF2-panel designs.

All routines use invented data and are illustrations, not provider-specific
power calculations. A simulated model is the independent biological unit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import stats

PANEL_SIZE = 4
HOLM_ALPHA = 0.05


def _draw_panel_data(
    n_models: int,
    effects: tuple[float, ...],
    between_compound_correlation: float,
    missing_rates: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Draw one shared score per model and correlated compound outcomes."""
    residual_cov = np.full((PANEL_SIZE, PANEL_SIZE), between_compound_correlation)
    np.fill_diagonal(residual_cov, 1.0)
    effect_vector = np.asarray(effects, dtype=float)
    score = rng.normal(size=n_models)
    residuals = rng.multivariate_normal(
        np.zeros(PANEL_SIZE), residual_cov, size=n_models
    )
    outcomes = score[:, None] * effect_vector + residuals * np.sqrt(
        1 - effect_vector**2
    )
    observed = rng.random((n_models, PANEL_SIZE)) >= missing_rates
    return score, outcomes, observed


def fisher_correlation_ci(
    r: float, n: int, confidence: float = 0.95
) -> tuple[float, float]:
    """Fisher-z interval for a Pearson correlation from independent models."""
    if n <= 3:
        raise ValueError(
            "At least four independent models are required for this interval"
        )
    if not -1 < r < 1:
        raise ValueError("r must be strictly between -1 and 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    z = np.arctanh(r)
    half = stats.norm.ppf(0.5 + confidence / 2) / np.sqrt(n - 3)
    return tuple(np.tanh([z - half, z + half]))  # type: ignore[return-value]


def _validate_panel_inputs(
    n_models: int,
    effects: tuple[float, ...],
    repetitions: int,
    between_compound_correlation: float,
    missingness: float | tuple[float, ...],
) -> np.ndarray:
    if n_models < 4 or repetitions < 1 or len(effects) != PANEL_SIZE:
        raise ValueError(
            "n_models>=4, repetitions>=1 and four frozen compound effects are required"
        )
    if not np.isfinite(effects).all() or any(not -0.99 < rho < 0.99 for rho in effects):
        raise ValueError("each effect must be finite and between -0.99 and 0.99")
    lower_corr = -1 / (PANEL_SIZE - 1)
    if not np.isfinite(between_compound_correlation) or not (
        lower_corr <= between_compound_correlation < 1
    ):
        raise ValueError(
            "between_compound_correlation must define a valid equicorrelation matrix"
        )
    if isinstance(missingness, tuple):
        missing_rates = np.asarray(missingness, dtype=float)
        if missing_rates.size != PANEL_SIZE:
            raise ValueError("missingness tuple must have one rate per compound")
    else:
        missing_rates = np.repeat(float(missingness), PANEL_SIZE)
    if not np.isfinite(missing_rates).all():
        raise ValueError("each missingness rate must be finite")
    if np.any((missing_rates < 0) | (missing_rates >= 1)):
        raise ValueError("each missingness rate must be in [0, 1)")
    return missing_rates


def _holm_rejections(p_values: np.ndarray) -> np.ndarray:
    """Vectorized step-down Holm decisions across rows of four p-values."""
    order = np.argsort(p_values, axis=1)
    sorted_p = np.take_along_axis(p_values, order, axis=1)
    thresholds = HOLM_ALPHA / np.arange(PANEL_SIZE, 0, -1)
    sorted_reject = np.logical_and.accumulate(sorted_p <= thresholds, axis=1)
    rejected = np.zeros_like(sorted_reject)
    np.put_along_axis(rejected, order, sorted_reject, axis=1)
    return rejected


def simulate_panel_precision(
    n_models: int,
    effects: tuple[float, ...],
    repetitions: int = 5000,
    seed: int = 20261215,
    between_compound_correlation: float = 0.0,
    missingness: float | tuple[float, ...] = 0.0,
) -> dict[str, Any]:
    """Estimate illustrative precision and Holm operating characteristics.

    ``effects`` are target marginal correlations ordered to the frozen four-drug
    panel. One score vector is shared by all compounds in each replicate.
    Residuals are Gaussian and equicorrelated; missingness is independent MCAR
    within compound. Compounds with fewer than four observed models are explicitly
    marked unavailable and assigned p=1 for the fixed four-test Holm family.
    """
    rates = _validate_panel_inputs(
        n_models, effects, repetitions, between_compound_correlation, missingness
    )
    rng = np.random.default_rng(seed)
    residual_cov = np.full((PANEL_SIZE, PANEL_SIZE), between_compound_correlation)
    np.fill_diagonal(residual_cov, 1.0)
    score = rng.normal(size=(repetitions, n_models))
    residuals = rng.multivariate_normal(
        np.zeros(PANEL_SIZE), residual_cov, size=(repetitions, n_models)
    )
    effect_vector = np.asarray(effects, dtype=float)
    outcomes = score[:, :, None] * effect_vector + residuals * np.sqrt(
        1 - effect_vector**2
    )
    observed = rng.random((repetitions, n_models, PANEL_SIZE)) >= rates

    p_values = np.ones((repetitions, PANEL_SIZE), dtype=float)
    model_counts = observed.sum(axis=1)
    ci_widths = np.full((repetitions, PANEL_SIZE), np.nan)
    ci_covers = np.zeros((repetitions, PANEL_SIZE), dtype=bool)
    estimable = np.zeros((repetitions, PANEL_SIZE), dtype=bool)
    for compound in range(PANEL_SIZE):
        keep = observed[:, :, compound]
        n = model_counts[:, compound]
        valid = n >= 4
        x = np.where(keep, score, 0.0)
        y = np.where(keep, outcomes[:, :, compound], 0.0)
        x_centered = (
            x
            - np.divide(
                x.sum(axis=1, keepdims=True),
                n[:, None],
                out=np.zeros_like(x),
                where=n[:, None] > 0,
            )
            * keep
        )
        y_centered = (
            y
            - np.divide(
                y.sum(axis=1, keepdims=True),
                n[:, None],
                out=np.zeros_like(y),
                where=n[:, None] > 0,
            )
            * keep
        )
        sxx = (x_centered**2).sum(axis=1)
        syy = (y_centered**2).sum(axis=1)
        sxy = (x_centered * y_centered).sum(axis=1)
        denom = np.sqrt(sxx * syy)
        valid &= denom > 0
        r = np.zeros(repetitions, dtype=float)
        r[valid] = np.clip(sxy[valid] / denom[valid], -1 + 1e-15, 1 - 1e-15)
        t_stat = np.zeros(repetitions, dtype=float)
        t_stat[valid] = r[valid] * np.sqrt(
            (n[valid] - 2) / np.maximum(1e-15, 1 - r[valid] ** 2)
        )
        p_values[valid, compound] = 2 * stats.t.sf(np.abs(t_stat[valid]), n[valid] - 2)
        z = np.arctanh(r[valid])
        half = stats.norm.ppf(0.975) / np.sqrt(n[valid] - 3)
        lower, upper = np.tanh(z - half), np.tanh(z + half)
        ci_widths[valid, compound] = upper - lower
        ci_covers[valid, compound] = (lower <= effects[compound]) & (
            effects[compound] <= upper
        )
        estimable[:, compound] = valid

    rejected = _holm_rejections(p_values)
    per_compound = rejected.mean(axis=0)
    active = np.asarray(effects) != 0
    all_active = float(rejected[:, active].all(axis=1).mean()) if active.any() else None
    widths_by_compound: list[float | None] = []
    coverage_by_compound: list[float | None] = []
    unavailable = []
    for compound in range(PANEL_SIZE):
        available_widths = ci_widths[:, compound]
        widths_by_compound.append(
            float(np.nanmean(available_widths))
            if np.isfinite(available_widths).any()
            else None
        )
        coverage_by_compound.append(
            float(ci_covers[estimable[:, compound], compound].mean())
            if estimable[:, compound].any()
            else None
        )
        unavailable.append(float((~estimable[:, compound]).mean()))
    any_reject = float(rejected.any(axis=1).mean())
    return {
        "n_models_started": n_models,
        "mean_observed_models_per_compound": tuple(model_counts.mean(axis=0).tolist()),
        "probability_unavailable_per_compound": tuple(unavailable),
        "mean_fisher_ci_width_per_compound": tuple(widths_by_compound),
        "approximate_fisher_ci_coverage_per_compound": tuple(coverage_by_compound),
        "per_compound_holm_rejection_probability": tuple(per_compound.tolist()),
        "per_compound_holm_monte_carlo_se": tuple(
            np.sqrt(per_compound * (1 - per_compound) / repetitions).tolist()
        ),
        "probability_any_holm_rejection": any_reject,
        "probability_any_holm_rejection_monte_carlo_se": float(
            np.sqrt(any_reject * (1 - any_reject) / repetitions)
        ),
        "probability_all_active_holm_rejected": all_active,
        "global_null_fwer": any_reject if not active.any() else None,
        "repetitions": repetitions,
        "seed": seed,
    }


def simulate_precision_grid(
    model_counts: Sequence[int] = (20, 30, 50, 80, 100, 150, 250),
    effect_sizes: Sequence[float] = (0.0, 0.1, 0.2, 0.3),
    *,
    repetitions: int = 2000,
    seed: int = 20261215,
    outcome_dependence: float = 0.4,
    missingness: tuple[float, ...] = (0.05, 0.10, 0.20, 0.15),
) -> tuple[dict[str, Any], ...]:
    """Run a bounded one-active-or-global-null grid, not study-specific power."""
    rows = []
    for n_models in model_counts:
        for effect in effect_sizes:
            effects = (0.0, 0.0, 0.0, 0.0) if effect == 0 else (effect, 0.0, 0.0, 0.0)
            result = simulate_panel_precision(
                int(n_models),
                effects,
                repetitions=repetitions,
                seed=seed + int(n_models) * 100 + round(effect * 1000),
                between_compound_correlation=outcome_dependence,
                missingness=missingness,
            )
            rows.append({"effect": float(effect), **result})
    return tuple(rows)


def simulate_replicate_pseudoreplication(
    *,
    biological_models: int = 12,
    technical_replicates: int = 8,
    experiments: int = 3000,
    seed: int = 20261215,
    model_intraclass_correlation: float = 0.8,
) -> dict[str, float | int]:
    """Compare invalid row-wise inference with inference on model means under null."""
    if biological_models < 4 or technical_replicates < 2 or experiments < 1:
        raise ValueError("need >=4 models, >=2 technical replicates and >=1 experiment")
    if not 0 <= model_intraclass_correlation < 1:
        raise ValueError("model_intraclass_correlation must be in [0, 1)")
    rng = np.random.default_rng(seed)
    naive_reject = 0
    model_reject = 0
    for _ in range(experiments):
        score = rng.normal(size=biological_models)
        shared = rng.normal(size=biological_models) * np.sqrt(
            model_intraclass_correlation
        )
        noise = rng.normal(size=(biological_models, technical_replicates)) * np.sqrt(
            1 - model_intraclass_correlation
        )
        outcomes = shared[:, None] + noise
        naive_r, naive_p = stats.pearsonr(
            np.repeat(score, technical_replicates), outcomes.ravel()
        )
        del naive_r
        per_model = outcomes.mean(axis=1)
        model_r, model_p = stats.pearsonr(score, per_model)
        del model_r
        naive_reject += int(naive_p < 0.05)
        model_reject += int(model_p < 0.05)
    return {
        "biological_models": biological_models,
        "technical_replicates_per_model": technical_replicates,
        "naive_rows_tested": biological_models * technical_replicates,
        "naive_rowwise_null_rejection_rate": naive_reject / experiments,
        "model_level_null_rejection_rate": model_reject / experiments,
        "experiments": experiments,
    }


def simulate_cross_assay_overlap(
    *,
    models_per_assay: int = 80,
    overlap_fraction: float = 0.0,
    effect: float = 0.2,
    experiments: int = 2000,
    seed: int = 20261215,
    biological_residual_fraction: float = 0.5,
) -> dict[str, float | int]:
    """Show assay-estimate dependence induced by reused biological models."""
    if models_per_assay < 4 or experiments < 2:
        raise ValueError("need at least four models per assay and two experiments")
    if not 0 <= overlap_fraction <= 1:
        raise ValueError("overlap_fraction must be in [0, 1]")
    if not -0.99 < effect < 0.99:
        raise ValueError("effect must be between -0.99 and 0.99")
    if not 0 <= biological_residual_fraction <= 1:
        raise ValueError("biological_residual_fraction must be in [0, 1]")
    overlap = round(models_per_assay * overlap_fraction)
    unique_models = 2 * models_per_assay - overlap
    rng = np.random.default_rng(seed)
    estimates = np.empty((experiments, 2), dtype=float)
    biological_sd = np.sqrt(biological_residual_fraction)
    assay_sd = np.sqrt(1 - biological_residual_fraction)
    for rep in range(experiments):
        common_score = rng.normal(size=overlap)
        common_residual = rng.normal(size=overlap) * biological_sd
        scores, responses = [], []
        for assay in range(2):
            extra = models_per_assay - overlap
            x = np.concatenate([common_score, rng.normal(size=extra)])
            biological_error = np.concatenate(
                [common_residual, rng.normal(size=extra) * biological_sd]
            )
            assay_error = rng.normal(size=models_per_assay) * assay_sd
            y = effect * x + np.sqrt(1 - effect**2) * (biological_error + assay_error)
            scores.append(x)
            responses.append(y)
        estimates[rep, 0] = np.corrcoef(scores[0], responses[0])[0, 1]
        estimates[rep, 1] = np.corrcoef(scores[1], responses[1])[0, 1]
    return {
        "models_per_assay": models_per_assay,
        "overlapping_models": overlap,
        "unique_biological_models_across_assays": unique_models,
        "correlation_between_assay_effect_estimates": float(
            np.corrcoef(estimates.T)[0, 1]
        ),
        "experiments": experiments,
        "effect": effect,
    }


def simulate_lineage_confounding(
    seed: int = 20261215, models_per_lineage: int = 100
) -> tuple[float, float]:
    """Return pooled and within-lineage correlations under zero within-lineage effect."""
    rng = np.random.default_rng(seed)
    lineage = np.repeat(np.arange(4), models_per_lineage)
    x = 1.3 * lineage + rng.normal(size=lineage.size)
    y = 1.1 * lineage + rng.normal(size=lineage.size)
    pooled = float(np.corrcoef(x, y)[0, 1])
    design = np.column_stack([np.ones(lineage.size), np.eye(4)[lineage, 1:]])
    x_resid = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    y_resid = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    within = float(np.corrcoef(x_resid, y_resid)[0, 1])
    return pooled, within
