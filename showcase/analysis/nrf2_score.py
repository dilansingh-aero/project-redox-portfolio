"""Synthetic-safe implementation of the published unweighted 14-gene NRF2 score.

Inputs must already be on a documented expression scale. This function does not
normalize expression or infer a reference population from hidden/provider data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NRF2_GENES = (
    "ABHD4",
    "AKR1C3",
    "EPHX1",
    "FTL",
    "FTH1",
    "GCLC",
    "GCLM",
    "GSR",
    "ME1",
    "NQO1",
    "OSGIN1",
    "PIR",
    "SRXN1",
    "SLC7A11",
)


def nrf2_score(
    expression: pd.DataFrame,
    *,
    reference: pd.DataFrame,
    expression_scale: str,
    reference_provenance: str,
) -> pd.Series:
    """Return mean gene-wise z-scores using explicitly declared inputs/policies.

    Each row is a model and each required column is a gene. The reference frame
    defines gene-wise means and sample SDs (ddof=1). The caller must name the
    already-applied expression scale and document the reference's provenance;
    this function does not choose or validate a scientific scale. Rows missing
    any required value are returned as NaN and excluded from reference moments.
    No imputation is performed. IDs/indexes are retained.

    The list and scoring approach follow Luo et al. (PMID 39028025).
    This implementation preserves the original row index after omissions.
    The scale and reference cohort require separate scientific review.
    The returned Series.attrs records the declared scale/reference provenance,
    complete reference count, gene set, SD convention and missing-value rule.
    These metadata are declarations, not source authentication or approval.
    """
    if reference is None:
        raise ValueError("An explicit reference expression frame is required")
    if not isinstance(expression_scale, str) or not expression_scale.strip():
        raise ValueError("An explicit expression_scale policy is required")
    if not isinstance(reference_provenance, str) or not reference_provenance.strip():
        raise ValueError("An explicit reference_provenance is required")
    for label, frame in (("expression", expression), ("reference", reference)):
        if frame.columns.has_duplicates:
            raise ValueError(f"{label} DataFrame has duplicate column labels")
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError(f"{label} model identifiers must be present and unique")
    missing = [gene for gene in NRF2_GENES if gene not in expression.columns]
    if missing:
        raise ValueError(f"Missing required NRF2 genes: {', '.join(missing)}")
    ref = reference
    missing_ref = [gene for gene in NRF2_GENES if gene not in ref.columns]
    if missing_ref:
        raise ValueError(
            f"Reference is missing required NRF2 genes: {', '.join(missing_ref)}"
        )

    try:
        values = expression.loc[:, NRF2_GENES].astype(float)
        ref_values = ref.loc[:, NRF2_GENES].astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError("NRF2 expression values must be numeric") from exc
    values = values.replace([np.inf, -np.inf], np.nan)
    ref_values = ref_values.replace([np.inf, -np.inf], np.nan)
    complete_ref = ref_values.dropna(axis=0, how="any")
    if complete_ref.shape[0] < 2:
        raise ValueError("At least two complete reference models are required")
    means = complete_ref.mean(axis=0)
    sds = complete_ref.std(axis=0, ddof=1)
    zero_sd = sds.index[(sds == 0) | ~np.isfinite(sds)].tolist()
    if zero_sd:
        raise ValueError(f"Reference SD is zero or undefined for: {', '.join(zero_sd)}")

    complete_rows = values.notna().all(axis=1)
    result = pd.Series(np.nan, index=expression.index, name="nrf2_score", dtype=float)
    standardized = (values.loc[complete_rows] - means) / sds
    result.loc[complete_rows] = standardized.mean(axis=1).to_numpy()
    result.attrs.update(
        {
            "expression_scale": expression_scale,
            "reference_provenance": reference_provenance,
            "complete_reference_n": len(complete_ref),
            "signature_genes": NRF2_GENES,
            "standardization": "gene-wise z-score; sample SD (ddof=1)",
            "missing_value_rule": "complete case; no imputation",
        }
    )
    return result
