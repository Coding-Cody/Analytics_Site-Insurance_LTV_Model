"""Feature engineering.

Design principles
-----------------
* Every feature must be knowable *before* the CLV outcome window opens.
  ``response`` (did the customer accept a renewal offer?) is a
  post-treatment outcome, so it is excluded from the model and used
  only as a descriptive slice.  ``customer_id`` and the effective date
  are identifiers / split keys, never features.
* ``gender`` is excluded from decision features and kept only for
  fairness slice audits.  Insurance pricing / retention decisions are
  regulated and protected-attribute use varies by jurisdiction; the
  governance table below makes the choice explicit and editable.
* Ratios carry the economics: premium burden, claim intensity and loss
  ratio proxy say more about margin than raw levels alone.
* ``number_of_policies`` enters both as a count and as a category,
  because the CLV label is sharply non-monotonic in it (exactly 2
  policies >> 1 or 3+).  That is flagged as a label artefact to
  investigate, not silently smoothed away.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COVERAGE_RANK = {"Basic": 1, "Extended": 2, "Premium": 3}
VEHICLE_SIZE_RANK = {"Small": 1, "Medsize": 2, "Large": 3}
EDUCATION_RANK = {
    "High School or Below": 1, "College": 2, "Bachelor": 3,
    "Master": 4, "Doctor": 5,
}

# Columns that must never reach the CLV model, with the reason why.
EXCLUDED_FROM_MODEL = {
    "customer_id": "identifier",
    "clv_label": "target",
    "response": "post-treatment outcome (leakage)",
    "effective_to_date": "split key only",
    "gender": "protected attribute - audit slices only",
}

FEATURE_GROUPS = {
    "Premium & affordability": [
        "monthly_premium", "annual_premium", "premium_per_policy",
        "premium_to_income", "log_income", "income_is_zero",
    ],
    "Tenure & relationship": [
        "tenure_months", "tenure_years", "tenure_band",
        "number_of_policies", "number_of_policies_cat",
        "cross_sell_2plus", "policies_eq_2", "policies_3plus",
    ],
    "Claims & risk": [
        "total_claim_amount", "months_since_last_claim",
        "claim_recency_band", "recent_claim_6m", "claim_free_24m",
        "claim_intensity_monthly", "loss_ratio_proxy",
        "claim_to_annual_premium", "claim_free_ratio",
    ],
    "Service experience": [
        "open_complaints", "has_open_complaint", "complaints_2plus",
    ],
    "Policy & vehicle": [
        "coverage", "coverage_rank", "policy_type", "policy",
        "renew_offer_type", "vehicle_class", "vehicle_size",
        "vehicle_size_rank", "premium_x_coverage",
    ],
    "Customer & channel": [
        "state", "education", "education_rank", "employment_status",
        "location_code", "marital_status", "sales_channel", "income",
    ],
    "Interactions": [
        "premium_x_policies", "tenure_x_policies",
        "premium_burden_x_complaint",
    ],
}

NUMERIC_FEATURES = [
    "income", "log_income", "income_is_zero",
    "monthly_premium", "annual_premium", "premium_per_policy",
    "premium_to_income",
    "tenure_months", "tenure_years",
    "number_of_policies", "cross_sell_2plus", "policies_eq_2",
    "policies_3plus",
    "total_claim_amount", "months_since_last_claim",
    "recent_claim_6m", "claim_free_24m", "claim_intensity_monthly",
    "loss_ratio_proxy", "claim_to_annual_premium", "claim_free_ratio",
    "open_complaints", "has_open_complaint", "complaints_2plus",
    "coverage_rank", "vehicle_size_rank", "education_rank",
    "premium_x_policies", "tenure_x_policies", "premium_x_coverage",
    "premium_burden_x_complaint",
]

CATEGORICAL_FEATURES = [
    "state", "coverage", "education", "employment_status",
    "location_code", "marital_status", "policy_type", "policy",
    "renew_offer_type", "sales_channel", "vehicle_class",
    "vehicle_size", "tenure_band", "claim_recency_band",
    "number_of_policies_cat",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Features for the expected-claim-cost model: anything derived from the
# observed claim amount is removed, otherwise the model would simply
# read its own target back.
CLAIM_MODEL_NUMERIC = [
    c for c in NUMERIC_FEATURES
    if c not in {
        "total_claim_amount", "claim_intensity_monthly", "loss_ratio_proxy",
        "claim_to_annual_premium",
    }
]
CLAIM_MODEL_FEATURES = CLAIM_MODEL_NUMERIC + CATEGORICAL_FEATURES


def _band(values: pd.Series, bins: list[float], labels: list[str]) -> pd.Series:
    return pd.cut(values, bins=bins, labels=labels, include_lowest=True).astype("string")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a feature frame aligned to ``df`` (same index)."""
    out = pd.DataFrame(index=df.index)

    # --- raw pass-through ------------------------------------------------
    for col in [
        "income", "monthly_premium", "tenure_months", "number_of_policies",
        "total_claim_amount", "months_since_last_claim", "open_complaints",
    ]:
        out[col] = df[col].astype(float)
    for col in [
        "state", "coverage", "education", "employment_status",
        "location_code", "marital_status", "policy_type", "policy",
        "renew_offer_type", "sales_channel", "vehicle_class", "vehicle_size",
    ]:
        out[col] = df[col].astype("string")

    # --- premium & affordability ----------------------------------------
    # Income is exactly 0 for every unemployed customer in this sample:
    # that is a coding convention, not a measured income, so it gets its
    # own indicator and ratios are capped instead of exploding.
    out["income_is_zero"] = (df["income"] <= 0).astype(float)
    out["log_income"] = np.log1p(df["income"].clip(lower=0))
    out["annual_premium"] = df["monthly_premium"] * 12
    out["premium_per_policy"] = df["monthly_premium"] / df["number_of_policies"].clip(lower=1)
    out["premium_to_income"] = (
        out["annual_premium"] / df["income"].replace(0, np.nan)
    ).clip(upper=0.25)
    out["premium_to_income"] = out["premium_to_income"].fillna(
        out["premium_to_income"].median()
    )

    # --- tenure & relationship depth -------------------------------------
    out["tenure_years"] = df["tenure_months"] / 12.0
    out["tenure_band"] = _band(
        df["tenure_months"], [-1, 12, 36, 60, 10_000],
        ["0-1y", "1-3y", "3-5y", "5y+"],
    )
    out["number_of_policies_cat"] = df["number_of_policies"].astype(int).astype("string")
    out["cross_sell_2plus"] = (df["number_of_policies"] >= 2).astype(float)
    out["policies_eq_2"] = (df["number_of_policies"] == 2).astype(float)
    out["policies_3plus"] = (df["number_of_policies"] >= 3).astype(float)

    # --- claims & risk ----------------------------------------------------
    # ``total_claim_amount`` has no stated accumulation window in the IBM
    # sample.  Its magnitude (mean ~$434 vs mean annual premium ~$1,118,
    # a ~39% loss ratio) is consistent with a one-year claim cost, so it
    # is treated as an annual claim-cost proxy and labelled as such
    # everywhere it is used.  Confirm the window before production use.
    out["claim_recency_band"] = _band(
        df["months_since_last_claim"], [-1, 6, 12, 24, 10_000],
        ["0-6m", "7-12m", "13-24m", "24m+"],
    )
    out["recent_claim_6m"] = (df["months_since_last_claim"] <= 6).astype(float)
    out["claim_free_24m"] = (df["months_since_last_claim"] >= 24).astype(float)
    out["claim_intensity_monthly"] = df["total_claim_amount"] / df["tenure_months"].clip(lower=6)
    out["loss_ratio_proxy"] = (df["total_claim_amount"] / out["annual_premium"]).clip(upper=3)
    out["claim_to_annual_premium"] = out["loss_ratio_proxy"]
    out["claim_free_ratio"] = (
        df["months_since_last_claim"] / (df["tenure_months"] + 1)
    ).clip(upper=2)

    # --- service experience ----------------------------------------------
    out["has_open_complaint"] = (df["open_complaints"] > 0).astype(float)
    out["complaints_2plus"] = (df["open_complaints"] >= 2).astype(float)

    # --- ordinal policy / vehicle / education -----------------------------
    out["coverage_rank"] = df["coverage"].map(COVERAGE_RANK).fillna(1).astype(float)
    out["vehicle_size_rank"] = df["vehicle_size"].map(VEHICLE_SIZE_RANK).fillna(2).astype(float)
    out["education_rank"] = df["education"].map(EDUCATION_RANK).fillna(2).astype(float)

    # --- interactions ------------------------------------------------------
    out["premium_x_policies"] = df["monthly_premium"] * df["number_of_policies"]
    out["tenure_x_policies"] = df["tenure_months"] * df["number_of_policies"]
    out["premium_x_coverage"] = df["monthly_premium"] * out["coverage_rank"]
    out["premium_burden_x_complaint"] = out["premium_to_income"] * out["has_open_complaint"]

    return out[ALL_FEATURES]


def governance_table() -> pd.DataFrame:
    """Feature-governance view for the Methodology page."""
    rows = [
        ("Premium, tenure, policies, claims history, complaints",
         "Use", "Core economics of margin and retention; knowable pre-outcome."),
        ("Coverage, policy type, vehicle, channel, renew offer",
         "Use", "Product / distribution attributes; monitor for proxy effects."),
        ("State / location code", "Use with monitoring",
         "Territory rating is normal in insurance but must follow local law."),
        ("Income, education, employment, marital status",
         "Use with monitoring",
         "Affordability signal; check proxy discrimination and explainability."),
        ("Gender", "Exclude from decisions",
         "Protected attribute; retained only for fairness slice audits."),
        ("Response to renewal offer", "Exclude (leakage)",
         "Post-treatment outcome; using it would inflate offline accuracy."),
        ("Customer ID, effective date", "Exclude",
         "Identifier / split key, not a behavioural signal."),
    ]
    return pd.DataFrame(rows, columns=["Feature group", "Policy", "Rationale"])
