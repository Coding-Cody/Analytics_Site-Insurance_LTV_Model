"""Central configuration.

Edit this file first when you want to change paths, business assumptions,
or model settings.  Nothing else in the project should hard-code a path
or a business parameter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"

IBM_RAW_PATH = RAW_DIR / "ibm_customer_value.csv"
SCORES_PATH = PROCESSED_DIR / "customer_scores.csv"
METRICS_PATH = ARTIFACT_DIR / "model_metrics.json"
IMPORTANCE_PATH = ARTIFACT_DIR / "feature_importance.csv"
EXTERNAL_BENCHMARK_PATH = ARTIFACT_DIR / "external_benchmark.json"

# Public mirror of the IBM Watson Analytics sample file (Kaggle dataset
# ``pankajjsh06/ibm-watson-marketing-customer-value-data``).  The CSV is
# also committed under data/raw so the app runs offline / on Streamlit
# Community Cloud without a Kaggle token.
IBM_DOWNLOAD_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "pankajjsh06/ibm-watson-marketing-customer-value-data"
)

# freMTPL2 on OpenML: French motor third-party liability, frequency + severity.
FREMTPL2_FREQ_OPENML_ID = 41214
FREMTPL2_SEV_OPENML_ID = 41215

RANDOM_STATE = 42


@dataclass(frozen=True)
class ScenarioDefaults:
    """Default forward-CLV (DCF) assumptions.

    These are *assumptions*, not fitted parameters: the public customer
    book contains no observed churn / renewal outcome, so retention
    cannot be estimated from it directly.  In production each of these
    would be replaced by a fitted survival model and Finance-owned
    discount / expense assumptions.  See docs/PROJECT_GUIDE_ZH.md.
    """

    horizon_years: int = 10
    annual_discount_rate: float = 0.08
    annual_retention_base: float = 0.86
    expense_ratio: float = 0.28          # share of premium: ops, commission, servicing
    annual_premium_growth: float = 0.02
    annual_claim_inflation: float = 0.03
    acquisition_cost: float = 0.0        # existing book -> CAC is sunk


@dataclass(frozen=True)
class ModelConfig:
    cv_folds: int = 5
    holdout_fraction: float = 0.20
    # HistGradientBoosting challenger / champion settings.
    histgb_max_iter: int = 350
    histgb_learning_rate: float = 0.06
    histgb_max_leaf_nodes: int = 31
    histgb_min_samples_leaf: int = 20
    histgb_l2: float = 0.1


SCENARIO = ScenarioDefaults()
MODEL = ModelConfig()
