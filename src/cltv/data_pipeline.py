"""Data pipeline: download -> validate -> clean -> quality report.

This module is the *only* place that knows the raw file layout.
Everything downstream works with the cleaned, snake_case customer book
returned by :func:`load_customer_book`.

Data provenance (read before quoting numbers)
---------------------------------------------
1. Customer book -- IBM Watson Analytics "Marketing Customer Value
   Analysis" sample, 9,134 auto-insurance customers, policies effective
   Jan-Feb 2011, five US states.  IBM describes this as *simulated*
   sample data.  It is third-party public data with a realistic schema
   (premium, tenure, claims, complaints, channel, coverage, CLV label),
   but it is NOT a real insurer's book and its CLV label was generated
   by IBM, not observed from future cash flows.
2. External actuarial benchmark -- freMTPL2, French motor third-party
   liability: 678,013 real policies + 26,639 real claims (OpenML
   41214 / 41215).  Used only to validate the frequency x severity
   expected-loss-cost method on real claims data; see
   ``scripts/build_external_benchmark.py``.

Production replacement: policy administration + claims + billing + CRM
extracts joined at customer level, with an observed renewal/churn
outcome and realised margin over a defined outcome window.
"""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Raw IBM column -> cleaned name.  Renaming here keeps every downstream
# module free of spaces / capitalisation surprises.
RENAME_MAP = {
    "Customer": "customer_id",
    "State": "state",
    "Customer Lifetime Value": "clv_label",
    "Response": "response",
    "Coverage": "coverage",
    "Education": "education",
    "Effective To Date": "effective_to_date",
    "EmploymentStatus": "employment_status",
    "Gender": "gender",
    "Income": "income",
    "Location Code": "location_code",
    "Marital Status": "marital_status",
    "Monthly Premium Auto": "monthly_premium",
    "Months Since Last Claim": "months_since_last_claim",
    "Months Since Policy Inception": "tenure_months",
    "Number of Open Complaints": "open_complaints",
    "Number of Policies": "number_of_policies",
    "Policy Type": "policy_type",
    "Policy": "policy",
    "Renew Offer Type": "renew_offer_type",
    "Sales Channel": "sales_channel",
    "Total Claim Amount": "total_claim_amount",
    "Vehicle Class": "vehicle_class",
    "Vehicle Size": "vehicle_size",
}

EXPECTED_COLUMNS = set(RENAME_MAP)


def download_ibm_customer_value(destination: Path = config.IBM_RAW_PATH) -> Path:
    """Download the IBM sample CSV from its public Kaggle mirror."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(config.IBM_DOWNLOAD_URL, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        csv_names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("Downloaded archive contains no CSV file.")
        destination.write_bytes(archive.read(csv_names[0]))
    return destination


def clean_customer_book(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean the raw IBM frame into the analysis schema."""
    missing = EXPECTED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Raw data is missing expected columns: {sorted(missing)}")

    df = raw.rename(columns=RENAME_MAP).copy()

    # Types -------------------------------------------------------------
    df["effective_to_date"] = pd.to_datetime(
        df["effective_to_date"], format="%m/%d/%y", errors="coerce"
    )
    numeric = [
        "clv_label", "income", "monthly_premium", "months_since_last_claim",
        "tenure_months", "open_complaints", "number_of_policies",
        "total_claim_amount",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    text = [
        "customer_id", "state", "response", "coverage", "education",
        "employment_status", "gender", "location_code", "marital_status",
        "policy_type", "policy", "renew_offer_type", "sales_channel",
        "vehicle_class", "vehicle_size",
    ]
    for col in text:
        df[col] = df[col].astype("string").str.strip()

    # Integrity ---------------------------------------------------------
    df = df.drop_duplicates(subset="customer_id", keep="first")
    df = df[df["clv_label"].notna() & (df["clv_label"] > 0)]
    df = df[df["monthly_premium"].notna() & (df["monthly_premium"] > 0)]
    df = df.reset_index(drop=True)
    return df


def load_customer_book(path: Path = config.IBM_RAW_PATH) -> pd.DataFrame:
    """Load the cleaned customer book, downloading it first if needed."""
    if not Path(path).exists():
        download_ibm_customer_value(Path(path))
    raw = pd.read_csv(path)
    return clean_customer_book(raw)


def data_quality_report(df: pd.DataFrame) -> dict:
    """Small, honest quality report shown in the app and the README."""
    policies = df.groupby("number_of_policies")["clv_label"].mean()
    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_customers": int(df["customer_id"].duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "effective_date_min": str(df["effective_to_date"].min().date()),
        "effective_date_max": str(df["effective_to_date"].max().date()),
        "income_zero_share": float((df["income"] == 0).mean()),
        "clv_mean": float(df["clv_label"].mean()),
        "clv_median": float(df["clv_label"].median()),
        "clv_p95": float(df["clv_label"].quantile(0.95)),
        "clv_max": float(df["clv_label"].max()),
        # Known artefact: customers with exactly 2 policies carry a CLV
        # label roughly 2-4x every other policy count.  A tree model
        # will learn it; a production team must first ask whether the
        # label definition double-counts two-policy households.
        "mean_clv_by_policy_count": {
            str(int(k)): float(v) for k, v in policies.items()
        },
        "two_policy_clv_multiple_vs_one": float(policies.get(2, np.nan) / policies.get(1, np.nan)),
    }
    return report


def load_external_benchmark(path: Path = config.EXTERNAL_BENCHMARK_PATH) -> dict | None:
    """Load pre-computed freMTPL2 frequency x severity results, if built."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_serving_artifacts():
    """Load offline-trained artifacts for fast app serving.

    Training (5-fold CV over six candidates) takes minutes; serving
    should take seconds.  ``scripts/train.py`` writes the scored book,
    metrics, leaderboard, deciles, holdout and importance; the app
    reads them here and only falls back to in-app training when they
    are missing.  Returns ``None`` if artifacts are absent.
    """
    from types import SimpleNamespace

    if not (config.SCORES_PATH.exists() and config.METRICS_PATH.exists()
            and config.IMPORTANCE_PATH.exists()):
        return None
    book = pd.read_csv(config.SCORES_PATH, parse_dates=["effective_to_date"])
    payload = json.loads(config.METRICS_PATH.read_text(encoding="utf-8"))
    trained = SimpleNamespace(
        champion_name=payload["metrics"]["champion"],
        leaderboard=pd.DataFrame(payload["leaderboard"]),
        deciles=pd.DataFrame(payload["deciles"]),
        holdout=pd.DataFrame(payload["holdout"]),
        importance=pd.read_csv(config.IMPORTANCE_PATH),
        metrics=payload["metrics"],
    )
    return book, trained, payload["data_quality"]
