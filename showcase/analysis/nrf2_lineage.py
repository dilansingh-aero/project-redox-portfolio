"""Synthetic-ready lineage-adjusted OLS prototype for the frozen NRF2 panel.

This is an engineering demonstration, not an approved provider-data analysis.
It expects one record per biological model and compound. Technical repeats must
be summarized or handled by a separately approved repeated-measures model.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

NRF2_COMPOUNDS = ("PX-12", "erastin", "RSL3", "paclitaxel")


def _not_estimable(
    *,
    reason: str,
    n_input: int,
    n_eligible: int = 0,
    n_missing_score: int = 0,
    n_missing_response: int = 0,
    n_missing_lineage: int = 0,
    n_lineages: int = 0,
    singleton_lineages: int = 0,
) -> dict[str, Any]:
    return {
        "status": "not_estimable",
        "reason": reason,
        "n_input": n_input,
        "n_eligible_models": n_eligible,
        "n_missing_score": n_missing_score,
        "n_missing_response": n_missing_response,
        "n_missing_lineage": n_missing_lineage,
        "n_lineages": n_lineages,
        "singleton_lineages": singleton_lineages,
        "coefficient": None,
        "standard_error": None,
        "ci_lower": None,
        "ci_upper": None,
        "p_value": None,
        "df_resid": None,
        "within_lineage_score_sd": None,
        "within_lineage_response_sd": None,
        "warnings": [],
    }


def fit_lineage_adjusted(
    data: pd.DataFrame,
    *,
    model_id_col: str,
    lineage_col: str,
    score_col: str,
    response_col: str,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Fit response ~ score + lineage fixed effects on synthetic/model-level rows.

    The reported coefficient is the common within-lineage OLS slope per one raw
    score unit. Conventional homoskedastic OLS standard errors and Student-t
    intervals are an explicit provisional choice for this demonstration. A
    qualified reviewer must approve or replace the estimator and interval method
    before any real analysis. Rows missing/non-finite on score or response, or
    with absent/blank lineage, are excluded and counted. Duplicate/missing model
    identifiers fail closed. Lineage singleton rows are retained but contribute
    no within-lineage score information under fixed effects.
    """
    required = (model_id_col, lineage_col, score_col, response_col)
    absent = [column for column in required if column not in data.columns]
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(absent)}")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one")
    n_input = len(data)
    if data[model_id_col].isna().any():
        raise ValueError("biological model identifiers must be present")
    if data[model_id_col].duplicated().any():
        raise ValueError("duplicate biological model identifiers are not allowed")

    try:
        score = pd.to_numeric(data[score_col], errors="raise").to_numpy(dtype=float)
        response = pd.to_numeric(data[response_col], errors="raise").to_numpy(
            dtype=float
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("score and response values must be numeric") from exc
    lineages = data[lineage_col]
    score_ok = np.isfinite(score)
    response_ok = np.isfinite(response)
    lineage_ok = lineages.notna().to_numpy(copy=True)
    if lineages.dtype == object or pd.api.types.is_string_dtype(lineages.dtype):
        lineage_ok &= (
            lineages.astype("string")
            .str.strip()
            .ne("")
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    keep = score_ok & response_ok & lineage_ok
    n_missing_score = int((~score_ok).sum())
    n_missing_response = int((~response_ok).sum())
    n_missing_lineage = int((~lineage_ok).sum())
    if not keep.any():
        return _not_estimable(
            reason="no complete model-level rows",
            n_input=n_input,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
        )

    x = score[keep]
    y = response[keep]
    groups, _ = pd.factorize(lineages[keep], sort=False)
    n_lineages = int(np.unique(groups).size)
    group_counts = np.bincount(groups)
    singleton_lineages = int(np.count_nonzero(group_counts == 1))
    n = len(x)
    group_mean_x = np.bincount(groups, weights=x) / group_counts
    within_x = x - group_mean_x[groups]
    within_sd = float(np.sqrt(np.mean(within_x**2)))
    group_mean_y = np.bincount(groups, weights=y) / group_counts
    within_y = y - group_mean_y[groups]
    within_response_sd = float(np.sqrt(np.mean(within_y**2)))
    response_scale = max(float(np.max(np.abs(y))), np.finfo(float).tiny)
    response_tolerance = np.finfo(float).eps * response_scale * 100
    if n < 3 or n_lineages == 0:
        return _not_estimable(
            reason="too few complete biological models",
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
    if within_sd <= np.finfo(float).eps * max(float(np.std(x)), 1.0) * 100:
        result = _not_estimable(
            reason="no numerically identifiable within-lineage score variation",
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
        result["within_lineage_response_sd"] = within_response_sd
        return result
    if not np.isfinite(within_response_sd) or within_response_sd <= response_tolerance:
        result = _not_estimable(
            reason="no numerically informative within-lineage response variation",
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
        result["within_lineage_score_sd"] = within_sd
        result["within_lineage_response_sd"] = within_response_sd
        return result

    x_sd = float(np.std(x, ddof=1))
    x_centered_scaled = (x - float(np.mean(x))) / x_sd
    indicators = np.eye(n_lineages, dtype=float)[groups, 1:]
    design = np.column_stack((np.ones(n), x_centered_scaled, indicators))
    rank = int(np.linalg.matrix_rank(design))
    df_resid = n - rank
    if rank < design.shape[1]:
        reason = "score is collinear with lineage indicators"
        result = _not_estimable(
            reason=reason,
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
        result["within_lineage_score_sd"] = within_sd
        result["within_lineage_response_sd"] = within_response_sd
        result["df_resid"] = df_resid
        return result
    if df_resid <= 0:
        result = _not_estimable(
            reason="no residual degrees of freedom",
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
        result["within_lineage_score_sd"] = within_sd
        result["within_lineage_response_sd"] = within_response_sd
        result["df_resid"] = df_resid
        return result

    fit = sm.OLS(y, design, hasconst=True).fit()
    ci = fit.conf_int(alpha=1 - confidence)[1] / x_sd
    coefficient = float(fit.params[1] / x_sd)
    standard_error = float(fit.bse[1] / x_sd)
    p_value = float(fit.pvalues[1])
    ci_lower, ci_upper = float(ci[0]), float(ci[1])
    residual_sd = float(np.sqrt(fit.mse_resid))
    inference_values = np.asarray(
        [coefficient, standard_error, p_value, ci_lower, ci_upper, residual_sd],
        dtype=float,
    )
    if (
        not np.isfinite(inference_values).all()
        or standard_error <= 0
        or not 0 <= p_value <= 1
        or ci_lower > ci_upper
    ):
        reason = "non-finite or invalid OLS inference quantities"
    elif residual_sd <= response_tolerance:
        reason = "degenerate residual dispersion does not support inference"
    else:
        reason = None
    if reason is not None:
        result = _not_estimable(
            reason=reason,
            n_input=n_input,
            n_eligible=n,
            n_missing_score=n_missing_score,
            n_missing_response=n_missing_response,
            n_missing_lineage=n_missing_lineage,
            n_lineages=n_lineages,
            singleton_lineages=singleton_lineages,
        )
        result["within_lineage_score_sd"] = within_sd
        result["within_lineage_response_sd"] = within_response_sd
        result["df_resid"] = float(fit.df_resid)
        return result
    warnings: list[str] = []
    if n_lineages == 1:
        warnings.append("one lineage: estimate is an unadjusted within-lineage slope")
    if singleton_lineages:
        warnings.append(
            "singleton lineage rows add no within-lineage slope information"
        )
    return {
        "status": "estimable",
        "reason": None,
        "n_input": n_input,
        "n_eligible_models": n,
        "n_missing_score": n_missing_score,
        "n_missing_response": n_missing_response,
        "n_missing_lineage": n_missing_lineage,
        "n_lineages": n_lineages,
        "singleton_lineages": singleton_lineages,
        "coefficient": coefficient,
        "standard_error": standard_error,
        "ci_lower": float(ci[0]),
        "ci_upper": float(ci[1]),
        "p_value": float(fit.pvalues[1]),
        "df_resid": float(fit.df_resid),
        "within_lineage_score_sd": within_sd,
        "within_lineage_response_sd": within_response_sd,
        "warnings": warnings,
    }


def fit_frozen_panel(
    data: pd.DataFrame,
    *,
    compound_col: str = "compound",
    model_id_col: str = "model_id",
    lineage_col: str = "lineage",
    score_col: str = "score",
    response_col: str = "response",
    confidence: float = 0.95,
) -> tuple[dict[str, Any], ...]:
    """Fit four independent compound-specific OLS models and Holm-adjust p-values.

    A model may occur once under each of the four compounds. Duplicate
    model/compound rows are rejected to prevent technical replicate rows from
    increasing the nominal biological sample size. An absent/invalid compound
    result stays in the fixed four-test Holm family with internal p=1, but its
    reported adjusted p-value is ``None`` because no test was estimable.
    """
    required = (compound_col, model_id_col, lineage_col, score_col, response_col)
    absent = [column for column in required if column not in data.columns]
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(absent)}")
    if data[compound_col].isna().any():
        raise ValueError("compound identifiers must be present")
    unknown = set(data[compound_col].unique()) - set(NRF2_COMPOUNDS)
    if unknown:
        raise ValueError(
            f"unexpected compound identifiers: {sorted(map(str, unknown))}"
        )
    if data.duplicated([compound_col, model_id_col]).any():
        raise ValueError("duplicate model/compound rows are not allowed")

    results: list[dict[str, Any]] = []
    for compound in NRF2_COMPOUNDS:
        subset = data.loc[data[compound_col] == compound]
        result = fit_lineage_adjusted(
            subset,
            model_id_col=model_id_col,
            lineage_col=lineage_col,
            score_col=score_col,
            response_col=response_col,
            confidence=confidence,
        )
        results.append({"compound": compound, **result})
    family_p = [r["p_value"] if r["status"] == "estimable" else 1.0 for r in results]
    adjusted = multipletests(family_p, alpha=0.05, method="holm")[1]
    for result, p_adj in zip(results, adjusted, strict=True):
        result["holm_p_value"] = (
            float(p_adj) if result["status"] == "estimable" else None
        )
        result["holm_family_size"] = len(NRF2_COMPOUNDS)
        result["p_value_assumption"] = (
            "conventional homoskedastic OLS t-test; provisional"
        )
    return tuple(results)


def simulate_lineage_panel(
    *,
    lineage_sizes: Sequence[int],
    score_means: Sequence[float],
    response_means: Sequence[float],
    within_score_sds: Sequence[float],
    effects: Sequence[float],
    missingness: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    outcome_correlation: float = 0.0,
    repetitions: int = 500,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Stress-test the lineage-adjusted estimator using invented panel data.

    Effects are common within-lineage response slopes per score unit. The
    simulator creates one shared score per model, lineage-specific score and
    response means, equicorrelated residual outcomes, and compound-specific MCAR
    response missingness. It reports Monte Carlo bias, interval coverage, nominal
    Type I error, Holm rejection and their Monte Carlo standard errors.
    """
    n_lineages = len(lineage_sizes)
    if n_lineages < 1 or not (
        len(score_means) == len(response_means) == len(within_score_sds) == n_lineages
    ):
        raise ValueError("lineage parameters must have equal non-zero length")
    if len(effects) != 4 or len(missingness) != 4:
        raise ValueError(
            "effects and missingness must each have four frozen-panel values"
        )
    if any(int(n) < 1 for n in lineage_sizes) or repetitions < 1:
        raise ValueError("lineage sizes and repetitions must be positive")
    if any(
        not np.isfinite(x)
        for x in (*score_means, *response_means, *within_score_sds, *effects)
    ):
        raise ValueError("scenario values must be finite")
    if any(sd < 0 for sd in within_score_sds):
        raise ValueError("within-lineage score SD values must be non-negative")
    if any(not 0 <= p < 1 or not np.isfinite(p) for p in missingness):
        raise ValueError("missingness values must be finite and in [0, 1)")
    if not -1 / 3 <= outcome_correlation < 1 or not np.isfinite(outcome_correlation):
        raise ValueError(
            "outcome correlation must define a four-variable equicorrelation matrix"
        )

    sizes = np.asarray(lineage_sizes, dtype=int)
    score_location = np.asarray(score_means, dtype=float)
    response_location = np.asarray(response_means, dtype=float)
    score_sd = np.asarray(within_score_sds, dtype=float)
    beta = np.asarray(effects, dtype=float)
    miss = np.asarray(missingness, dtype=float)
    total_models = int(sizes.sum())
    lineage = np.repeat(np.arange(n_lineages), sizes)
    covariance = np.full((4, 4), outcome_correlation, dtype=float)
    np.fill_diagonal(covariance, 1.0)
    rng = np.random.default_rng(seed)
    estimates: list[list[float]] = [[] for _ in NRF2_COMPOUNDS]
    widths: list[list[float]] = [[] for _ in NRF2_COMPOUNDS]
    covers: list[list[bool]] = [[] for _ in NRF2_COMPOUNDS]
    rejects: list[list[bool]] = [[] for _ in NRF2_COMPOUNDS]
    nominal_rejects: list[list[bool]] = [[] for _ in NRF2_COMPOUNDS]
    unavailable = np.zeros(4, dtype=int)
    any_holm_reject = 0

    for _ in range(repetitions):
        score = (
            score_location[lineage] + rng.normal(size=total_models) * score_sd[lineage]
        )
        within_score = score - score_location[lineage]
        errors = rng.multivariate_normal(np.zeros(4), covariance, size=total_models)
        response = (
            response_location[lineage, None] + within_score[:, None] * beta + errors
        )
        observed = rng.random((total_models, 4)) >= miss
        frames = []
        for j, compound in enumerate(NRF2_COMPOUNDS):
            selected = np.flatnonzero(observed[:, j])
            frames.append(
                pd.DataFrame(
                    {
                        "compound": compound,
                        "model_id": [f"sim-{i}" for i in selected],
                        "lineage": lineage[selected],
                        "score": score[selected],
                        "response": response[selected, j],
                    }
                )
            )
        fitted = fit_frozen_panel(pd.concat(frames, ignore_index=True))
        active_p = []
        for j, result in enumerate(fitted):
            ok = result["status"] == "estimable"
            if not ok:
                unavailable[j] += 1
                estimates[j].append(float("nan"))
                widths[j].append(float("nan"))
                covers[j].append(False)
                rejects[j].append(False)
                nominal_rejects[j].append(False)
                continue
            estimates[j].append(result["coefficient"])
            width = result["ci_upper"] - result["ci_lower"]
            widths[j].append(width)
            covers[j].append(result["ci_lower"] <= beta[j] <= result["ci_upper"])
            reject = result["holm_p_value"] < 0.05
            rejects[j].append(reject)
            nominal_rejects[j].append(result["p_value"] < 0.05)
            active_p.append(bool(reject))
        any_holm_reject += int(any(active_p))

    summary = []
    for j, compound in enumerate(NRF2_COMPOUNDS):
        valid_estimates = np.asarray(estimates[j], dtype=float)
        valid_widths = np.asarray(widths[j], dtype=float)
        usable = np.isfinite(valid_estimates)
        mean_reject = float(np.mean(rejects[j]))
        mean_nominal_reject = float(np.mean(nominal_rejects[j]))
        mean_cover = (
            float(np.mean(np.asarray(covers[j])[usable])) if usable.any() else None
        )
        mean_bias = (
            float(np.mean(valid_estimates[usable]) - beta[j]) if usable.any() else None
        )
        mean_width = float(np.mean(valid_widths[usable])) if usable.any() else None
        bias_mc_se = (
            float(np.std(valid_estimates[usable], ddof=1) / np.sqrt(usable.sum()))
            if usable.sum() > 1
            else None
        )
        summary.append(
            {
                "compound": compound,
                "true_effect": float(beta[j]),
                "mean_bias": mean_bias,
                "bias_mc_se": bias_mc_se,
                "mean_ci_width": mean_width,
                "ci_coverage": mean_cover,
                "coverage_mc_se": (
                    float(np.sqrt(mean_cover * (1 - mean_cover) / usable.sum()))
                    if mean_cover is not None and usable.sum() > 0
                    else None
                ),
                "nominal_rejection_probability": mean_nominal_reject,
                "nominal_rejection_mc_se": float(
                    np.sqrt(
                        mean_nominal_reject * (1 - mean_nominal_reject) / repetitions
                    )
                ),
                "holm_rejection_probability": mean_reject,
                "rejection_mc_se": float(
                    np.sqrt(mean_reject * (1 - mean_reject) / repetitions)
                ),
                "unavailable_probability": float(unavailable[j] / repetitions),
                "estimable_repetitions": int(usable.sum()),
            }
        )
    fwer = float(any_holm_reject / repetitions) if not np.any(beta) else None
    return {
        "scenario": {
            "lineage_sizes": tuple(int(n) for n in sizes),
            "score_means": tuple(float(x) for x in score_location),
            "response_means": tuple(float(x) for x in response_location),
            "within_score_sds": tuple(float(x) for x in score_sd),
            "effects": tuple(float(x) for x in beta),
            "missingness": tuple(float(x) for x in miss),
            "outcome_correlation": float(outcome_correlation),
            "total_models": total_models,
            "repetitions": repetitions,
            "seed": seed,
        },
        "global_null_fwer": fwer,
        "fwer_mc_se": (
            float(np.sqrt(fwer * (1 - fwer) / repetitions))
            if fwer is not None
            else None
        ),
        "per_compound": tuple(summary),
    }
