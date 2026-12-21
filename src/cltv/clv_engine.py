"""Forward CLV engine: survival x margin, discounted (the DCF layer).

    CLV_i(H) = sum_{t=1..12H}  S_i(t) * m_i(t) / (1 + d)^(t/12)  -  CAC

* ``m_i(t)`` -- monthly margin: premium (growing, scenario-adjusted)
  less expenses and less expected claim cost (inflating).
* ``S_i(t)`` -- survival (still-a-customer) probability under a
  proportional-hazards form: a base annual retention assumption scaled
  by a customer hazard multiplier.
* ``d``      -- annual discount rate (cost of capital).

Honesty box: the public book has no observed lapse outcome, so the
hazard multiplier coefficients below are *transparent assumptions*,
chosen to be directionally sensible (complaints and premium burden
raise lapse hazard; tenure and cross-sell lower it), not fitted
estimates.  They live in one place so a production team can swap in a
fitted Cox / gradient-boosted survival model without touching the app.
The scenario simulator exists precisely to show how much the answer
moves when these assumptions move.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

# Log-hazard coefficients (assumptions -- see module docstring).
HAZARD_COEFFICIENTS = {
    "has_open_complaint": 0.35,
    "open_complaints_capped": 0.15,     # per complaint, capped at 3
    "recent_claim_6m": 0.10,
    "premium_burden_high": 0.25,        # premium_to_income above median
    "tenure_5y_plus": -0.20,
    "cross_sell_2plus": -0.25,
    "claim_free_24m": -0.10,
}


@dataclass(frozen=True)
class Scenario:
    horizon_years: int = config.SCENARIO.horizon_years
    annual_discount_rate: float = config.SCENARIO.annual_discount_rate
    annual_retention_base: float = config.SCENARIO.annual_retention_base
    retention_uplift_pp: float = 0.0     # percentage points, e.g. +0.02
    premium_change_pct: float = 0.0
    claim_inflation_extra_pct: float = 0.0
    expense_ratio: float = config.SCENARIO.expense_ratio
    acquisition_cost: float = config.SCENARIO.acquisition_cost


def hazard_multiplier(df: pd.DataFrame) -> pd.Series:
    """Relative lapse hazard per customer (1.0 = average book)."""
    premium_to_income = (df["monthly_premium"] * 12) / df["income"].replace(0, np.nan)
    log_hazard = (
        HAZARD_COEFFICIENTS["has_open_complaint"] * (df["open_complaints"] > 0)
        + HAZARD_COEFFICIENTS["open_complaints_capped"]
        * df["open_complaints"].clip(upper=3)
        + HAZARD_COEFFICIENTS["recent_claim_6m"]
        * (df["months_since_last_claim"] <= 6)
        + HAZARD_COEFFICIENTS["premium_burden_high"]
        * (premium_to_income > premium_to_income.median())
        + HAZARD_COEFFICIENTS["tenure_5y_plus"] * (df["tenure_months"] >= 60)
        + HAZARD_COEFFICIENTS["cross_sell_2plus"] * (df["number_of_policies"] >= 2)
        + HAZARD_COEFFICIENTS["claim_free_24m"]
        * (df["months_since_last_claim"] >= 24)
    )
    return np.exp(log_hazard.astype(float)).clip(0.45, 2.50)


def monthly_margin(
    df: pd.DataFrame, expected_annual_claim: pd.Series,
    scenario: Scenario, month: int = 1,
) -> pd.Series:
    """Expected monthly margin in a given future month (undiscounted)."""
    years_elapsed = (month - 1) / 12.0
    premium = (
        df["monthly_premium"] * (1 + scenario.premium_change_pct)
        * (1 + config.SCENARIO.annual_premium_growth) ** years_elapsed)
    claim = (
        expected_annual_claim / 12.0
        * (1 + config.SCENARIO.annual_claim_inflation
           + scenario.claim_inflation_extra_pct) ** years_elapsed)
    return premium * (1 - scenario.expense_ratio) - claim


def forward_clv(
    df: pd.DataFrame, expected_annual_claim: pd.Series,
    scenario: Scenario = Scenario(),
) -> pd.DataFrame:
    """Per-customer forward CLV under a scenario (vectorised DCF)."""
    months = scenario.horizon_years * 12
    retention = min(max(
        scenario.annual_retention_base + scenario.retention_uplift_pp,
        0.50), 0.99)
    base_monthly_hazard = -np.log(retention) / 12.0
    hazard = base_monthly_hazard * hazard_multiplier(df).to_numpy()

    t = np.arange(1, months + 1)
    survival = np.exp(-np.outer(hazard, t))                    # customers x months
    discount = (1 + scenario.annual_discount_rate) ** (-t / 12.0)

    premium0 = (df["monthly_premium"].to_numpy()
                * (1 + scenario.premium_change_pct))
    claim0 = expected_annual_claim.to_numpy() / 12.0
    years = (t - 1) / 12.0
    premium_path = premium0[:, None] * (
        (1 + config.SCENARIO.annual_premium_growth) ** years)[None, :]
    claim_path = claim0[:, None] * (
        (1 + config.SCENARIO.annual_claim_inflation
         + scenario.claim_inflation_extra_pct) ** years)[None, :]
    margin_path = premium_path * (1 - scenario.expense_ratio) - claim_path

    npv = (survival * margin_path * discount[None, :]).sum(axis=1) \
        - scenario.acquisition_cost
    return pd.DataFrame({
        "forward_clv": npv,
        "expected_remaining_months": survival.sum(axis=1),
        "survival_12m": survival[:, 11] if months >= 12 else survival[:, -1],
        "survival_36m": survival[:, 35] if months >= 36 else survival[:, -1],
        "monthly_margin_now": monthly_margin(
            df, expected_annual_claim, scenario, month=1).to_numpy(),
        "hazard_multiplier": hazard_multiplier(df).to_numpy(),
    }, index=df.index)


def portfolio_summary(forward: pd.DataFrame) -> dict:
    return {
        "portfolio_forward_clv": float(forward["forward_clv"].sum()),
        "mean_forward_clv": float(forward["forward_clv"].mean()),
        "median_forward_clv": float(forward["forward_clv"].median()),
        "share_negative_margin": float((forward["monthly_margin_now"] < 0).mean()),
        "mean_expected_remaining_months": float(
            forward["expected_remaining_months"].mean()),
    }


def sensitivity(
    df: pd.DataFrame, expected_annual_claim: pd.Series,
    base: Scenario = Scenario(),
) -> pd.DataFrame:
    """One-at-a-time sensitivity of portfolio CLV (tornado data)."""
    base_total = forward_clv(df, expected_annual_claim, base)["forward_clv"].sum()
    shocks = [
        ("Retention +2pp", Scenario(**{**base.__dict__,
                                       "retention_uplift_pp": base.retention_uplift_pp + 0.02})),
        ("Retention -2pp", Scenario(**{**base.__dict__,
                                       "retention_uplift_pp": base.retention_uplift_pp - 0.02})),
        ("Premium +3%", Scenario(**{**base.__dict__,
                                    "premium_change_pct": base.premium_change_pct + 0.03})),
        ("Premium -3%", Scenario(**{**base.__dict__,
                                    "premium_change_pct": base.premium_change_pct - 0.03})),
        ("Claim inflation +3pp", Scenario(**{**base.__dict__,
                                             "claim_inflation_extra_pct": base.claim_inflation_extra_pct + 0.03})),
        ("Discount rate +2pp", Scenario(**{**base.__dict__,
                                           "annual_discount_rate": base.annual_discount_rate + 0.02})),
        ("Expense ratio +5pp", Scenario(**{**base.__dict__,
                                           "expense_ratio": base.expense_ratio + 0.05})),
    ]
    rows = []
    for label, scenario in shocks:
        total = forward_clv(df, expected_annual_claim, scenario)["forward_clv"].sum()
        rows.append({"shock": label, "portfolio_clv": float(total),
                     "delta": float(total - base_total),
                     "delta_pct": float(total / base_total - 1)})
    return pd.DataFrame(rows)
