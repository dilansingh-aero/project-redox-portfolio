"""Synthetic regression tests; no provider-derived input is used."""

import numpy as np
import pandas as pd
import pytest

from analysis.nrf2_design import (
    _draw_panel_data,
    fisher_correlation_ci,
    simulate_cross_assay_overlap,
    simulate_lineage_confounding,
    simulate_panel_precision,
    simulate_precision_grid,
    simulate_replicate_pseudoreplication,
)
from analysis.nrf2_score import NRF2_GENES, nrf2_score


def frame(rows: int = 5) -> pd.DataFrame:
    data = np.arange(rows * len(NRF2_GENES), dtype=float).reshape(rows, len(NRF2_GENES))
    return pd.DataFrame(
        data, columns=NRF2_GENES, index=[f"synthetic-{i}" for i in range(rows)]
    )


def test_score_is_mean_of_gene_z_scores_and_preserves_index() -> None:
    values = frame()
    scores = nrf2_score(
        values,
        reference=values,
        expression_scale="synthetic arbitrary units (test only)",
        reference_provenance="invented test matrix",
    )
    expected = ((values - values.mean()) / values.std(ddof=1)).mean(axis=1)
    pd.testing.assert_series_equal(scores, expected.rename("nrf2_score"))
    assert scores.index.equals(values.index)
    assert scores.attrs["expression_scale"] == "synthetic arbitrary units (test only)"
    assert scores.attrs["reference_provenance"] == "invented test matrix"
    assert scores.attrs["complete_reference_n"] == len(values)
    assert scores.attrs["missing_value_rule"] == "complete case; no imputation"


def test_explicit_reference_is_used_and_missing_expression_stays_missing() -> None:
    reference = frame(6)
    query = reference.iloc[:2].copy()
    query.iloc[1, 0] = np.nan
    scores = nrf2_score(
        query,
        reference=reference,
        expression_scale="synthetic arbitrary units (test only)",
        reference_provenance="invented test matrix",
    )
    assert np.isfinite(scores.iloc[0])
    assert np.isnan(scores.iloc[1])
    assert list(scores.index) == list(query.index)


def test_incomplete_reference_rows_are_excluded_without_id_shift() -> None:
    values = frame(6)
    values.iloc[0, 1] = np.nan
    scores = nrf2_score(
        values,
        reference=values,
        expression_scale="synthetic arbitrary units (test only)",
        reference_provenance="invented test matrix",
    )
    assert np.isnan(scores.loc["synthetic-0"])
    assert np.isfinite(scores.loc["synthetic-1"])


def test_missing_gene_and_zero_variance_fail_closed() -> None:
    with pytest.raises(ValueError, match="Missing required NRF2 genes"):
        incomplete = frame().drop(columns=[NRF2_GENES[0]])
        nrf2_score(
            incomplete,
            reference=incomplete,
            expression_scale="synthetic arbitrary units",
            reference_provenance="invented incomplete matrix",
        )
    constant = pd.DataFrame(1.0, index=range(4), columns=NRF2_GENES)
    with pytest.raises(ValueError, match="zero or undefined"):
        nrf2_score(
            constant,
            reference=constant,
            expression_scale="synthetic arbitrary units",
            reference_provenance="invented constant matrix",
        )


def heterogeneous_frame(rows: int = 9) -> pd.DataFrame:
    x = np.linspace(-2.0, 2.0, rows)
    data = {
        gene: (i + 1) * x + (i % 3 + 1) * x ** (2 + i % 2) + np.sin((i + 1) * x)
        for i, gene in enumerate(NRF2_GENES)
    }
    return pd.DataFrame(data, index=[f"heterogeneous-{i}" for i in range(rows)])


def test_heterogeneous_known_answer_and_one_gene_has_exact_equal_weight() -> None:
    values = heterogeneous_frame()
    means = values.mean(axis=0)
    sds = values.std(axis=0, ddof=1)
    expected = pd.Series(
        np.mean([(values[g] - means[g]) / sds[g] for g in NRF2_GENES], axis=0),
        index=values.index,
        name="nrf2_score",
    )
    kwargs = {
        "reference": values,
        "expression_scale": "synthetic heterogeneous values",
        "reference_provenance": "invented formula fixture",
    }
    actual = nrf2_score(values, **kwargs)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    gene = NRF2_GENES[5]
    changed = values.copy()
    changed.loc[changed.index[0], gene] += sds[gene]
    changed_score = nrf2_score(changed, **kwargs)
    assert changed_score.iloc[0] - actual.iloc[0] == pytest.approx(1 / 14)


def test_score_requires_reference_scale_provenance_and_unique_model_ids() -> None:
    values = heterogeneous_frame()
    with pytest.raises(TypeError):
        nrf2_score(values)  # type: ignore[call-arg]
    dup = pd.concat([values, values.iloc[[0]]])
    with pytest.raises(ValueError, match="identifiers must be present and unique"):
        nrf2_score(
            dup,
            reference=values,
            expression_scale="test scale",
            reference_provenance="test reference",
        )
    with pytest.raises(ValueError, match="expression_scale"):
        nrf2_score(
            values, reference=values, expression_scale=" ", reference_provenance="test"
        )


@pytest.mark.parametrize("duplicate_input", ["expression", "reference"])
def test_duplicate_gene_columns_are_rejected(duplicate_input: str) -> None:
    values = heterogeneous_frame()
    duplicate = pd.concat([values, values[[NRF2_GENES[0]]]], axis=1)
    expression, reference = (
        (duplicate, values) if duplicate_input == "expression" else (values, duplicate)
    )
    with pytest.raises(ValueError, match="duplicate column labels"):
        nrf2_score(
            expression,
            reference=reference,
            expression_scale="synthetic test scale",
            reference_provenance="invented duplicate-column fixture",
        )


def test_precision_simulation_is_reproducible_and_validates_inputs() -> None:
    effects = (0.3, 0.0, 0.0, 0.0)
    first = simulate_panel_precision(50, effects, repetitions=200, seed=11)
    second = simulate_panel_precision(50, effects, repetitions=200, seed=11)
    assert first == second
    assert all(
        width is not None and width > 0
        for width in first["mean_fisher_ci_width_per_compound"]
    )
    with pytest.raises(ValueError):
        fisher_correlation_ci(0.2, 3)


def test_panel_draw_uses_one_shared_score_and_configured_outcome_dependence() -> None:
    rng = np.random.default_rng(42)
    missing = np.zeros(4)
    score, outcomes, observed = _draw_panel_data(
        10000, (0.35, 0.0, 0.0, -0.25), 0.35, missing, rng
    )
    assert outcomes.shape == (10000, 4)
    assert observed.all()
    assert np.corrcoef(score, outcomes[:, 0])[0, 1] == pytest.approx(0.35, abs=0.03)
    assert np.corrcoef(score, outcomes[:, 1])[0, 1] == pytest.approx(0.0, abs=0.03)
    assert np.corrcoef(outcomes.T)[0, 1] == pytest.approx(
        0.35 * np.sqrt(1 - 0.35**2), abs=0.03
    )


def test_panel_simulation_supports_null_multi_active_and_missingness_scenarios() -> (
    None
):
    all_null = simulate_panel_precision(
        80,
        (0.0, 0.0, 0.0, 0.0),
        repetitions=100,
        seed=9,
        between_compound_correlation=0.4,
        missingness=(0.0, 0.1, 0.2, 0.3),
    )
    multiple_active = simulate_panel_precision(
        80,
        (0.3, 0.3, 0.0, 0.0),
        repetitions=100,
        seed=9,
        between_compound_correlation=0.4,
    )
    counts = all_null["mean_observed_models_per_compound"]
    assert counts[0] == 80
    assert all(value < 80 for value in counts[1:])
    assert len(all_null["per_compound_holm_rejection_probability"]) == 4
    assert (
        multiple_active["probability_any_holm_rejection"]
        > all_null["probability_any_holm_rejection"]
    )


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_scalar_missingness_is_rejected(invalid: float) -> None:
    with pytest.raises(ValueError, match="missingness rate must be finite"):
        simulate_panel_precision(
            20, (0.0, 0.0, 0.0, 0.0), repetitions=2, missingness=invalid
        )


@pytest.mark.parametrize(
    "rates",
    [
        (0.0, np.nan, 0.0, 0.0),
        (0.0, 0.0, np.inf, 0.0),
        (0.0, 0.0, 0.0, -np.inf),
    ],
)
def test_nonfinite_per_compound_missingness_is_rejected(
    rates: tuple[float, ...],
) -> None:
    with pytest.raises(ValueError, match="missingness rate must be finite"):
        simulate_panel_precision(
            20, (0.0, 0.0, 0.0, 0.0), repetitions=2, missingness=rates
        )


def test_lineage_confounding_demo_separates_pooled_and_within_lineage_signal() -> None:
    pooled, within = simulate_lineage_confounding()
    assert pooled > 0.5
    assert abs(within) < 0.2


def test_score_reference_is_frozen_and_row_order_does_not_change_scores() -> None:
    reference = heterogeneous_frame(12)
    query = reference.iloc[:4].copy()
    kwargs = {
        "reference": reference,
        "expression_scale": "synthetic-only scale",
        "reference_provenance": "invented frozen reference",
    }
    original = nrf2_score(query, **kwargs)
    permuted = nrf2_score(query.iloc[[2, 0, 3, 1]], **kwargs).loc[query.index]
    pd.testing.assert_series_equal(original, permuted)
    shifted_reference = reference.copy()
    shifted_reference.loc[:, NRF2_GENES[0]] += np.arange(len(reference)) * 3
    changed = nrf2_score(
        query,
        reference=shifted_reference,
        **{k: v for k, v in kwargs.items() if k != "reference"},
    )
    assert not np.allclose(original, changed)


def test_nonfinite_expression_is_missing_and_never_scored() -> None:
    values = heterogeneous_frame(10)
    query = values.iloc[:2].copy()
    query.iloc[1, 4] = np.inf
    scores = nrf2_score(
        query,
        reference=values,
        expression_scale="synthetic-only scale",
        reference_provenance="invented reference",
    )
    assert np.isfinite(scores.iloc[0])
    assert np.isnan(scores.iloc[1])


def test_reference_choice_can_change_synthetic_rank_order() -> None:
    base = np.tile(np.linspace(-2, 2, 20)[:, None], (1, len(NRF2_GENES)))
    reference_a = pd.DataFrame(
        base, columns=NRF2_GENES, index=[f"ref-a-{i}" for i in range(20)]
    )
    scales_a = np.ones(len(NRF2_GENES))
    scales_a[0] = 0.2
    scales_b = np.ones(len(NRF2_GENES))
    scales_b[0] = 5.0
    reference_a = reference_a * scales_a
    reference_b = reference_a * (scales_b / scales_a)
    query = pd.DataFrame(0.0, index=["synthetic-x", "synthetic-y"], columns=NRF2_GENES)
    query.loc["synthetic-x", NRF2_GENES[0]] = 1.0
    query.loc["synthetic-x", list(NRF2_GENES[1:])] = -0.2
    query.loc["synthetic-y", NRF2_GENES[0]] = -1.0
    query.loc["synthetic-y", list(NRF2_GENES[1:])] = 0.2
    common = {
        "expression_scale": "synthetic-only scale",
        "reference_provenance": "invented reference population",
    }
    scores_a = nrf2_score(query, reference=reference_a, **common)
    scores_b = nrf2_score(query, reference=reference_b, **common)
    assert scores_a.loc["synthetic-x"] > scores_a.loc["synthetic-y"]
    assert scores_b.loc["synthetic-x"] < scores_b.loc["synthetic-y"]


def test_holm_global_null_is_within_monte_carlo_tolerance() -> None:
    result = simulate_panel_precision(
        50,
        (0.0, 0.0, 0.0, 0.0),
        repetitions=2500,
        seed=123,
        between_compound_correlation=0.7,
    )
    fwer = result["global_null_fwer"]
    mcse = result["probability_any_holm_rejection_monte_carlo_se"]
    assert fwer is not None and mcse > 0
    assert fwer <= 0.05 + 3 * mcse


def test_fisher_intervals_have_approximately_nominal_synthetic_coverage() -> None:
    result = simulate_panel_precision(
        80, (0.2, 0.0, 0.0, 0.0), repetitions=3000, seed=22
    )
    coverage = result["approximate_fisher_ci_coverage_per_compound"][0]
    assert coverage is not None
    assert 0.91 <= coverage <= 0.99


def test_no_eligible_models_are_reported_unavailable_not_negative() -> None:
    result = simulate_panel_precision(
        4, (0.0, 0.0, 0.0, 0.0), repetitions=100, seed=2, missingness=0.999999
    )
    assert result["probability_unavailable_per_compound"] == (1.0,) * 4
    assert result["mean_fisher_ci_width_per_compound"] == (None,) * 4
    assert result["approximate_fisher_ci_coverage_per_compound"] == (None,) * 4


def test_precision_grid_spans_prespecified_model_counts_and_effects() -> None:
    grid = simulate_precision_grid(
        model_counts=(20, 250), effect_sizes=(0.0, 0.2), repetitions=100, seed=71
    )
    assert [(row["n_models_started"], row["effect"]) for row in grid] == [
        (20, 0.0),
        (20, 0.2),
        (250, 0.0),
        (250, 0.2),
    ]
    assert grid[0]["mean_observed_models_per_compound"][0] < 20
    assert grid[2]["mean_observed_models_per_compound"][0] < 250


def test_repeated_assay_rows_inflate_null_rejection_in_synthetic_example() -> None:
    result = simulate_replicate_pseudoreplication(seed=13, experiments=1000)
    assert result["naive_rows_tested"] == 96
    assert result["naive_rowwise_null_rejection_rate"] > 0.20
    assert result["model_level_null_rejection_rate"] < 0.10


def test_overlap_makes_cross_assay_estimates_dependent_without_new_models() -> None:
    independent = simulate_cross_assay_overlap(
        models_per_assay=60, overlap_fraction=0, experiments=500, seed=19
    )
    reused = simulate_cross_assay_overlap(
        models_per_assay=60, overlap_fraction=1, experiments=500, seed=19
    )
    assert independent["unique_biological_models_across_assays"] == 120
    assert reused["unique_biological_models_across_assays"] == 60
    assert reused["correlation_between_assay_effect_estimates"] > 0.25
    assert abs(independent["correlation_between_assay_effect_estimates"]) < 0.2
