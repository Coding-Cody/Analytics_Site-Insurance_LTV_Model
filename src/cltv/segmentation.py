"""Value x risk segmentation and next-best-action rules.

Segments are deliberately rule-based and explainable: a retention team
must be able to say *why* a customer is in a segment before spending
money on them.  A clustering model can be layered on later, but the
operating segments should stay auditable.

Guardrail: segment actions are service / retention / cross-sell /
underwriting-review prompts.  They are not automated price or coverage
decisions, which require filed rating plans and human review.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SEGMENT_ACTIONS = {
    "Crown Jewels": "Protect: priority service, annual coverage review, referral ask.",
    "Protect & Recover": "Service recovery first: resolve complaint, save offer, senior handler.",
    "Expand": "Cross-sell / bundle: second policy, higher coverage tier, household quote.",
    "Margin Watch": "Underwriting & pricing review: verify risk, deductible and coverage fit.",
    "Nurture": "Low-cost digital nurture: renewal reminders, safety content, self-service.",
}


def assign_segments(book: pd.DataFrame) -> pd.Series:
    """``book`` must contain predicted_clv, expected_loss_ratio and the
    raw customer columns.  Rules are evaluated top-down."""
    value_pct = book["predicted_clv"].rank(pct=True)
    high_value = value_pct >= 0.80
    # Single-policy customers sit low in predicted CLV in this sample
    # (see the two-policy label artefact), so the Expand pool starts
    # at the 30th percentile to remain a usable cross-sell population.
    mid_value = (value_pct >= 0.30) & ~high_value
    high_risk = book["expected_loss_ratio"] >= book["expected_loss_ratio"].quantile(0.80)
    service_risk = (book["open_complaints"] >= 1) | (book["months_since_last_claim"] <= 3)
    single_policy = book["number_of_policies"] == 1

    segment = pd.Series("Nurture", index=book.index, dtype="string")
    segment[mid_value & single_policy & ~high_risk] = "Expand"
    segment[high_risk & ~high_value] = "Margin Watch"
    segment[high_value & ~service_risk & ~high_risk] = "Crown Jewels"
    segment[high_value & (service_risk | high_risk)] = "Protect & Recover"
    # Severe service failure overrides value tier: fix the experience
    # before any commercial conversation.
    segment[book["open_complaints"] >= 3] = "Protect & Recover"
    return segment


def segment_summary(book: pd.DataFrame) -> pd.DataFrame:
    summary = (
        book.groupby("segment", observed=True)
        .agg(customers=("customer_id", "size"),
             predicted_clv_total=("predicted_clv", "sum"),
             predicted_clv_mean=("predicted_clv", "mean"),
             forward_clv_mean=("forward_clv", "mean"),
             monthly_premium_mean=("monthly_premium", "mean"),
             expected_loss_ratio_mean=("expected_loss_ratio", "mean"),
             tenure_months_mean=("tenure_months", "mean"),
             policies_mean=("number_of_policies", "mean"),
             complaint_share=("open_complaints", lambda s: float((s > 0).mean())))
        .reset_index()
    )
    summary["customer_share"] = summary["customers"] / summary["customers"].sum()
    summary["clv_share"] = (
        summary["predicted_clv_total"] / summary["predicted_clv_total"].sum())
    summary["recommended_action"] = summary["segment"].map(SEGMENT_ACTIONS)
    order = list(SEGMENT_ACTIONS)
    summary["segment"] = pd.Categorical(summary["segment"], categories=order, ordered=True)
    return summary.sort_values("segment").reset_index(drop=True)
