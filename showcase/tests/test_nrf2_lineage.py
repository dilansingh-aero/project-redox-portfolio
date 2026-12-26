"""Synthetic-only checks for the provisional lineage-adjusted OLS prototype."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from analysis.nrf2_lineage import (
    NRF2_COMPOUNDS,
    fit_frozen_panel,
    fit_lineage_adjusted,
    simulate_lineage_panel,
)


def sample_frame(
    *,
    sizes: tuple[int, ...] = (30, 25, 20),
    beta: float = 0.7,
    seed: int = 91,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"lineage-{i}" for i in range(len(sizes))], sizes)
    score = np.concatenate(
        [rng.normal(loc=-1 + i, scale=0.7, size=n) for i, n in enumerate(sizes)]
    )
    response = beta * (score - np.repeat(np.arange(len(sizes)) - 1, sizes))
    response += np.repeat(np.arange(len(sizes)) * 1.5, sizes) + rng.normal(
        0, 0.5, len(score)
    )
    return pd.DataFrame(
        {
            "model_id": [f"synthetic-{i}" for i in range(len(score))],
            "lineage": groups,
            "score": score,
            "response": response,
        }
    )


def panel_frame(seed: int = 29) -> pd.DataFrame:
    # Keep response noise independent of the identically seeded score draws
    # inside sample_frame; otherwise the synthetic slope can be exact by
    # construction and correctly fails the zero-residual-dispersion guard.
    rng = np.random.default_rng(seed + 10_000)
    base = sample_frame(seed=seed)
    frames = []
    for index, compound in enumerate(NRF2_COMPOUNDS):
        result = base.copy()
        result["compound"] = compound
        result["response"] = (
            (0.65 if index == 0 else -0.45 if index == 1 else 0.0) * result["score"]
            + result["lineage"].map(
                {"lineage-0": -1.0, "lineage-1": 0.3, "lineage-2": 1.2}
            )
            + rng.normal(0, 0.45, len(result))
        )
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


def fit_columns(data: pd.DataFrame) -> dict[str, object]:
    return fit_lineage_adjusted(
        data,
        model_id_col="model_id",
        lineage_col="lineage",
        score_col="score",
        response_col="response",
    )


def test_known_answer_matches_independent_within_demeaning_calculation() -> None:
    data = sample_frame()
    result = fit_columns(data)
    x = data["score"].to_numpy()
    y = data["response"].to_numpy()
    groups = data["lineage"].to_numpy()
    xw = x - pd.Series(x).groupby(groups).transform("mean").to_numpy()
    yw = y - pd.Series(y).groupby(groups).transform("mean").to_numpy()
    expected = float(np.dot(xw, yw) / np.dot(xw, xw))
    residual = yw - expected * xw
    df = len(data) - data["lineage"].nunique() - 1
    se = float(np.sqrt(np.dot(residual, residual) / df / np.dot(xw, xw)))
    t_stat = expected / se
    p_expected = float(2 * stats.t.sf(abs(t_stat), df))
    critical = float(stats.t.ppf(0.975, df))
    assert result["status"] == "estimable"
    assert result["coefficient"] == pytest.approx(expected, rel=1e-11)
    assert result["standard_error"] == pytest.approx(se, rel=1e-10)
    assert result["p_value"] == pytest.approx(p_expected, rel=1e-10)
    assert result["ci_lower"] == pytest.approx(expected - critical * se, rel=1e-10)
    assert result["ci_upper"] == pytest.approx(expected + critical * se, rel=1e-10)
    assert result["n_eligible_models"] == len(data)


def test_lineage_adjustment_recovers_effect_under_strong_synthetic_confounding() -> (
    None
):
    data = sample_frame(sizes=(100, 80, 40, 20), beta=0.8, seed=23)
    shifts = {"lineage-0": -6.0, "lineage-1": -2.0, "lineage-2": 2.0, "lineage-3": 6.0}
    data["response"] += data["lineage"].map(shifts)
    result = fit_columns(data)
    assert result["coefficient"] == pytest.approx(0.8, abs=0.1)


def test_lineage_adjustment_removes_association_created_by_lineage_means() -> None:
    rng = np.random.default_rng(5)
    groups = np.repeat(["A", "B", "C", "D"], 50)
    means = np.repeat([-2.0, -0.7, 0.8, 2.1], 50)
    data = pd.DataFrame(
        {
            "model_id": [f"lineage-confound-{i}" for i in range(len(groups))],
            "lineage": groups,
            "score": means + rng.normal(0, 0.4, len(groups)),
            "response": 3 * means + rng.normal(0, 0.4, len(groups)),
        }
    )
    pooled_slope = float(
        np.cov(data["score"], data["response"], ddof=0)[0, 1]
        / data["score"].var(ddof=0)
    )
    adjusted = fit_columns(data)
    assert pooled_slope > 2.0
    assert abs(adjusted["coefficient"]) < 0.1


def test_duplicate_or_missing_biological_model_ids_fail_closed() -> None:
    data = sample_frame()
    data.loc[1, "model_id"] = data.loc[0, "model_id"]
    with pytest.raises(ValueError, match="duplicate biological model"):
        fit_columns(data)
    data = sample_frame()
    data.loc[0, "model_id"] = None
    with pytest.raises(ValueError, match="identifiers must be present"):
        fit_columns(data)


def test_empty_missing_and_nonfinite_rows_are_classified_without_fake_estimate() -> (
    None
):
    empty = fit_columns(sample_frame().iloc[0:0])
    assert empty["status"] == "not_estimable"
    assert empty["coefficient"] is None
    data = sample_frame()
    data.loc[0, "score"] = np.nan
    data.loc[1, "response"] = np.inf
    data.loc[2, "lineage"] = " "
    result = fit_columns(data)
    assert result["status"] == "estimable"
    assert result["n_missing_score"] == 1
    assert result["n_missing_response"] == 1
    assert result["n_missing_lineage"] == 1
    assert result["n_eligible_models"] == len(data) - 3


def test_too_few_models_and_all_singleton_lineages_are_not_estimable() -> None:
    data = pd.DataFrame(
        {
            "model_id": ["a", "b", "c"],
            "lineage": ["A", "A", "B"],
            "score": [0.0, 1.0, 2.0],
            "response": [0.0, 2.0, 4.0],
        }
    )
    assert fit_columns(data)["status"] == "not_estimable"
    singleton = pd.DataFrame(
        {
            "model_id": ["a", "b", "c", "d"],
            "lineage": list("ABCD"),
            "score": [0.0, 1.0, 2.0, 3.0],
            "response": [0.2, 1.0, 2.1, 2.7],
        }
    )
    out = fit_columns(singleton)
    assert out["status"] == "not_estimable"
    assert "within-lineage score variation" in out["reason"]


def test_constant_and_lineage_collinear_scores_are_not_estimable() -> None:
    data = sample_frame()
    data["score"] = 1.0
    out = fit_columns(data)
    assert out["status"] == "not_estimable"
    assert "within-lineage score variation" in out["reason"]
    data = sample_frame(sizes=(20, 20, 20))
    data["score"] = data["lineage"].map(
        {"lineage-0": -1.0, "lineage-1": 0.0, "lineage-2": 1.0}
    )
    assert fit_columns(data)["status"] == "not_estimable"


@pytest.mark.parametrize("constant", [0.0, 7.25])
def test_constant_within_lineage_response_is_not_estimable(constant: float) -> None:
    data = sample_frame()
    data["response"] = constant
    result = fit_columns(data)
    assert result["status"] == "not_estimable"
    assert "within-lineage response variation" in result["reason"]
    assert result["coefficient"] is None
    assert result["standard_error"] is None
    assert result["p_value"] is None
    assert result["ci_lower"] is None
    assert result["ci_upper"] is None
    assert result["within_lineage_response_sd"] == pytest.approx(0.0)


def test_response_with_only_between_lineage_variation_is_not_estimable() -> None:
    data = sample_frame()
    data["response"] = data["lineage"].map(
        {"lineage-0": -100.0, "lineage-1": 3.5, "lineage-2": 250.0}
    )
    result = fit_columns(data)
    assert result["status"] == "not_estimable"
    assert (
        result["reason"]
        == "no numerically informative within-lineage response variation"
    )
    assert result["coefficient"] is None
    assert result["p_value"] is None


def test_one_degenerate_panel_response_does_not_corrupt_fixed_holm_family() -> None:
    data = panel_frame()
    data.loc[data["compound"] == "erastin", "response"] = 0.0
    results = fit_frozen_panel(data)
    assert results[0]["status"] == "estimable"
    assert results[1]["status"] == "not_estimable"
    assert "within-lineage response variation" in results[1]["reason"]
    assert results[2]["status"] == "estimable"
    assert results[3]["status"] == "estimable"
    assert results[1]["holm_p_value"] is None
    family_p = [r["p_value"] if r["status"] == "estimable" else 1.0 for r in results]
    expected = multipletests(family_p, alpha=0.05, method="holm")[1]
    assert [
        r["holm_p_value"] for r in results if r["status"] == "estimable"
    ] == pytest.approx(
        [expected[i] for i, r in enumerate(results) if r["status"] == "estimable"]
    )


def test_finite_but_zero_residual_dispersion_is_not_estimable() -> None:
    data = sample_frame(sizes=(20, 20, 20), beta=1.0)
    # Construct an exact within-lineage linear response, leaving no residual
    # dispersion for a valid conventional OLS t-test.
    data["response"] = data["score"] + data["lineage"].map(
        {"lineage-0": -3.0, "lineage-1": 0.5, "lineage-2": 4.0}
    )
    result = fit_columns(data)
    assert result["status"] == "not_estimable"
    assert (
        result["reason"] == "degenerate residual dispersion does not support inference"
    )
    assert result["p_value"] is None


def test_near_collinearity_and_singleton_lineage_are_reported() -> None:
    data = sample_frame(sizes=(20, 20, 20))
    centers = data["lineage"].map(
        {"lineage-0": -1.0, "lineage-1": 0.0, "lineage-2": 1.0}
    )
    data["score"] = centers + np.tile([0.0, 1e-14], len(data) // 2)[: len(data)]
    assert fit_columns(data)["status"] == "not_estimable"
    singleton = sample_frame(sizes=(1, 30, 25))
    result = fit_columns(singleton)
    assert result["status"] == "estimable"
    assert result["singleton_lineages"] == 1
    assert any("singleton lineage" in note for note in result["warnings"])


def test_one_lineage_is_estimable_but_explicitly_warned() -> None:
    data = sample_frame(sizes=(40,))
    result = fit_columns(data)
    assert result["status"] == "estimable"
    assert result["n_lineages"] == 1
    assert any("one lineage" in note for note in result["warnings"])


def test_compound_specific_missingness_and_fixed_four_test_holm_family() -> None:
    data = panel_frame()
    data = data.loc[
        ~(
            (data["compound"] == "RSL3")
            & (data["model_id"].isin(["synthetic-0", "synthetic-1"]))
        )
    ].copy()
    data.loc[data["compound"] == "paclitaxel", "response"] = np.nan
    results = fit_frozen_panel(data)
    assert tuple(result["compound"] for result in results) == NRF2_COMPOUNDS
    assert results[0]["n_eligible_models"] == 75
    assert results[2]["n_eligible_models"] == 73
    assert results[3]["status"] == "not_estimable"
    assert results[3]["holm_p_value"] is None
    p_raw = [r["p_value"] if r["status"] == "estimable" else 1.0 for r in results]
    expected = multipletests(p_raw, method="holm")[1]
    assert [r["holm_p_value"] for r in results[:3]] == pytest.approx(expected[:3])


def test_repeated_model_compound_rows_and_unfrozen_compounds_are_rejected() -> None:
    data = panel_frame()
    duplicate = pd.concat([data, data.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate model/compound"):
        fit_frozen_panel(duplicate)
    data.loc[data.index[0], "compound"] = "unfrozen compound"
    with pytest.raises(ValueError, match="unexpected compound"):
        fit_frozen_panel(data)


def test_missing_lineage_is_excluded_but_missing_model_id_fails() -> None:
    data = sample_frame()
    data.loc[0, "lineage"] = None
    result = fit_columns(data)
    assert result["n_missing_lineage"] == 1
    assert result["n_eligible_models"] == len(data) - 1
    data.loc[1, "model_id"] = None
    with pytest.raises(ValueError, match="identifiers must be present"):
        fit_columns(data)


def test_null_and_multi_active_panel_are_fit_per_compound() -> None:
    null = panel_frame()
    for compound in NRF2_COMPOUNDS:
        rows = null["compound"] == compound
        null.loc[rows, "response"] = null.loc[rows, "lineage"].map(
            {"lineage-0": -1.0, "lineage-1": 0.2, "lineage-2": 1.1}
        ) + np.random.default_rng(12).normal(0, 1.0, int(rows.sum()))
    null_results = fit_frozen_panel(null)
    assert all(result["status"] == "estimable" for result in null_results)
    multi = panel_frame()
    estimates = {r["compound"]: r["coefficient"] for r in fit_frozen_panel(multi)}
    assert estimates["PX-12"] > 0.4
    assert estimates["erastin"] < -0.2
    assert abs(estimates["RSL3"]) < 0.2


def test_simulation_reports_bias_coverage_error_and_reproducible_mc_se() -> None:
    kwargs = {
        "lineage_sizes": (40, 30, 20, 10),
        "score_means": (-1.0, -0.3, 0.4, 1.0),
        "response_means": (-1.5, -0.5, 0.6, 1.4),
        "within_score_sds": (1.0, 0.8, 0.6, 0.4),
        "effects": (0.0, 0.0, 0.0, 0.0),
        "missingness": (0.05, 0.1, 0.2, 0.15),
        "outcome_correlation": 0.35,
        "repetitions": 160,
        "seed": 73,
    }
    first = simulate_lineage_panel(**kwargs)
    second = simulate_lineage_panel(**kwargs)
    assert first == second
    assert first["global_null_fwer"] is not None
    assert first["fwer_mc_se"] > 0
    assert all(row["mean_bias"] is not None for row in first["per_compound"])
    assert all(row["ci_coverage"] is not None for row in first["per_compound"])
    assert all(row["coverage_mc_se"] > 0 for row in first["per_compound"])
    assert all(row["nominal_rejection_mc_se"] > 0 for row in first["per_compound"])
    assert all(row["rejection_mc_se"] > 0 for row in first["per_compound"])


def test_zero_within_lineage_score_variation_is_not_estimated_in_simulation() -> None:
    result = simulate_lineage_panel(
        lineage_sizes=(10, 10, 10),
        score_means=(-1, 0, 1),
        response_means=(-1, 0, 1),
        within_score_sds=(0, 0, 0),
        effects=(0.2, 0, 0, 0),
        repetitions=5,
    )
    assert all(row["unavailable_probability"] == 1.0 for row in result["per_compound"])
