"""External actuarial benchmark on real claims data (freMTPL2).

French motor third-party liability: 678,013 policies, 26,639 claims
(OpenML 41214 / 41215; Noll, Salzmann & Wüthrich 2020).  Fits the
industry-standard two-part expected-loss-cost model:

    pure premium = E[claim frequency per policy-year]
                 x E[claim severity | claim]

Frequency: Poisson GLM, exposure-weighted (rate target).
Severity:  Gamma GLM on individual claims joined to policy features.
Validation: held-out Poisson / Gamma / Tweedie deviance, actual-to-
predicted ratios, and ranking Gini for the combined pure premium.

Usage:  python scripts/build_external_benchmark.py
Writes: artifacts/external_benchmark.json (small; safe to commit)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.metrics import mean_gamma_deviance, mean_poisson_deviance, mean_tweedie_deviance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cltv import config, evaluation  # noqa: E402

NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
CATEGORICAL = ["Area", "VehBrand", "VehGas", "Region"]


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]),
         CATEGORICAL),
    ])


def clean_freq(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    df["IDpol"] = df["IDpol"].astype(int)
    df["Exposure"] = df["Exposure"].clip(lower=0.01, upper=1.0)
    df["ClaimNb"] = df["ClaimNb"].clip(upper=4)
    df["VehGas"] = df["VehGas"].astype(str).str.strip("'")
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df


def main() -> None:
    freq_raw = fetch_openml(data_id=config.FREMTPL2_FREQ_OPENML_ID,
                            as_frame=True, parser="auto").frame
    sev_raw = fetch_openml(data_id=config.FREMTPL2_SEV_OPENML_ID,
                           as_frame=True, parser="auto").frame
    freq = clean_freq(freq_raw)
    sev = sev_raw.copy()
    sev["IDpol"] = sev["IDpol"].astype(int)
    # Severity GLM needs strictly positive amounts; cap extreme losses
    # at the 99.5th percentile for fitting stability (standard practice:
    # large losses are often modelled separately / reinsured).
    cap = sev["ClaimAmount"].quantile(0.995)
    sev_fit = sev[(sev["ClaimAmount"] > 0)].copy()
    sev_fit["ClaimAmount_capped"] = sev_fit["ClaimAmount"].clip(upper=cap)

    train, test = train_test_split(freq, test_size=0.2,
                                   random_state=config.RANDOM_STATE)

    # --- frequency: Poisson GLM on claim rate, exposure as weight -------
    freq_model = Pipeline([("prep", preprocessor()),
                           ("model", PoissonRegressor(alpha=0.1, max_iter=1000))])
    freq_model.fit(train[NUMERIC + CATEGORICAL],
                   train["ClaimNb"] / train["Exposure"],
                   model__sample_weight=train["Exposure"])
    test_freq_rate = np.clip(
        freq_model.predict(test[NUMERIC + CATEGORICAL]), 1e-6, None)
    expected_claims = test_freq_rate * test["Exposure"].to_numpy()

    # --- severity: Gamma GLM on individual claims ------------------------
    claims = sev_fit.merge(freq, on="IDpol", how="inner")
    sev_train, sev_test = train_test_split(
        claims, test_size=0.2, random_state=config.RANDOM_STATE)
    sev_model = Pipeline([("prep", preprocessor()),
                          ("model", GammaRegressor(alpha=0.1, max_iter=1000))])
    sev_model.fit(sev_train[NUMERIC + CATEGORICAL],
                  sev_train["ClaimAmount_capped"])
    test_severity = np.clip(
        sev_model.predict(sev_test[NUMERIC + CATEGORICAL]), 1.0, None)
    policy_severity = np.clip(
        sev_model.predict(test[NUMERIC + CATEGORICAL]), 1.0, None)

    # --- pure premium on held-out policies --------------------------------
    claim_totals = (sev.groupby("IDpol")["ClaimAmount"].sum()
                    .rename("total_claim_amount"))
    test = test.join(claim_totals, on="IDpol")
    test["total_claim_amount"] = test["total_claim_amount"].fillna(0.0)
    actual_rate = test["total_claim_amount"] / test["Exposure"]
    pure_premium_rate = test_freq_rate * policy_severity

    result = {
        "source": "freMTPL2 French motor TPL (OpenML 41214/41215)",
        "policies": int(len(freq)),
        "claims": int(len(sev)),
        "mean_exposure": float(freq["Exposure"].mean()),
        "claim_frequency_per_policy_year": float(
            freq["ClaimNb"].sum() / freq["Exposure"].sum()),
        "mean_claim_amount": float(sev["ClaimAmount"].mean()),
        "severity_cap_995": float(cap),
        "frequency": {
            "poisson_deviance": float(mean_poisson_deviance(
                test["ClaimNb"], expected_claims)),
            "actual_to_predicted": float(
                test["ClaimNb"].sum() / expected_claims.sum()),
        },
        "severity": {
            "gamma_deviance": float(mean_gamma_deviance(
                sev_test["ClaimAmount_capped"], test_severity)),
            "actual_to_predicted": float(
                sev_test["ClaimAmount_capped"].sum() / test_severity.sum()),
        },
        "pure_premium": {
            "tweedie_deviance": float(mean_tweedie_deviance(
                actual_rate, np.clip(pure_premium_rate, 1e-6, None), power=1.5)),
            "actual_to_predicted": float(
                test["total_claim_amount"].sum()
                / (pure_premium_rate * test["Exposure"]).sum()),
            "gini": float(evaluation.ranking_gini(
                actual_rate.to_numpy(), pure_premium_rate)),
            "mean_pure_premium_per_policy_year": float(pure_premium_rate.mean()),
        },
    }
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    config.EXTERNAL_BENCHMARK_PATH.write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
