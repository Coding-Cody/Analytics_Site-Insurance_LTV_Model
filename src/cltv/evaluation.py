"""Evaluation: accuracy is necessary, calibration and lift decide use.

A CLV model is rarely used to quote an exact dollar figure for one
customer.  It is used to rank customers, size segments, and allocate
retention spend -- so alongside MAE / RMSE we report:

* decile calibration (predicted vs actual by predicted decile),
* concentration / lift (share of total CLV captured by the top x%),
* a Gini-style ranking coefficient,
* slice metrics for fairness and stability checks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 1.0, None)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rmsle": float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))),
        "mape": float(np.mean(np.abs(y_true - y_pred) / y_true)),
        "r2": float(r2_score(y_true, y_pred)),
        "bias_pct": float((y_pred.sum() / y_true.sum() - 1.0) * 100),
        "gini": float(ranking_gini(y_true, y_pred)),
        # Ordered-Lorenz Gini is bounded by the concentration of y
        # itself, not by 1.  Normalising by the oracle (perfect
        # ranking) Gini gives the interpretable 0-1 ranking score.
        "gini_oracle": float(ranking_gini(y_true, y_true)),
        "gini_normalized": float(
            ranking_gini(y_true, y_pred) / ranking_gini(y_true, y_true)),
        "top10_capture": float(top_share_capture(y_true, y_pred, 0.10)),
        "top20_capture": float(top_share_capture(y_true, y_pred, 0.20)),
    }


def ranking_gini(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Ordered-Lorenz Gini: 0 = random ranking.

    The maximum is the concentration Gini of ``y_true`` itself
    (``ranking_gini(y, y)``), which is below 1 unless one customer
    holds all the value.  See ``gini_normalized`` in
    :func:`regression_metrics`.
    """
    y_true = np.asarray(y_true, dtype=float)
    order = np.argsort(-np.asarray(y_pred, dtype=float))
    ranked = y_true[order]
    cumulative = np.cumsum(ranked) / ranked.sum()
    n = len(ranked)
    lorenz_area = cumulative.sum() / n
    return float((lorenz_area - 0.5) * 2 * (n / (n - 1)) if n > 1 else 0.0)


def top_share_capture(y_true: np.ndarray, y_pred: np.ndarray, share: float) -> float:
    """Share of actual total CLV sitting in the top ``share`` by prediction."""
    y_true = np.asarray(y_true, dtype=float)
    k = max(1, int(round(len(y_true) * share)))
    top = np.argsort(-np.asarray(y_pred, dtype=float))[:k]
    return float(y_true[top].sum() / y_true.sum())


def concentration_curve(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    order = np.argsort(-np.asarray(y_pred, dtype=float))
    ranked = np.asarray(y_true, dtype=float)[order]
    return pd.DataFrame({
        "customer_share": np.arange(1, len(ranked) + 1) / len(ranked),
        "clv_share_captured": np.cumsum(ranked) / ranked.sum(),
    })


def decile_table(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"actual": y_true, "predicted": y_pred})
    frame["decile"] = pd.qcut(
        frame["predicted"].rank(method="first"), 10, labels=list(range(1, 11))
    ).astype(int)
    table = (
        frame.groupby("decile")
        .agg(customers=("actual", "size"),
             actual_mean=("actual", "mean"),
             predicted_mean=("predicted", "mean"),
             actual_total=("actual", "sum"),
             predicted_total=("predicted", "sum"))
        .reset_index()
    )
    table["calibration_ratio"] = table["predicted_total"] / table["actual_total"]
    table["actual_share"] = table["actual_total"] / table["actual_total"].sum()
    return table


def slice_metrics(
    df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray, column: str
) -> pd.DataFrame:
    frame = df[[column]].copy()
    frame["actual"] = y_true
    frame["predicted"] = y_pred
    rows = []
    for value, group in frame.groupby(column, observed=True):
        if len(group) < 30:
            continue
        m = regression_metrics(group["actual"].to_numpy(), group["predicted"].to_numpy())
        rows.append({
            "slice": str(value), "customers": len(group),
            "actual_mean": group["actual"].mean(),
            "predicted_mean": group["predicted"].mean(),
            "mae": m["mae"], "bias_pct": m["bias_pct"],
        })
    return pd.DataFrame(rows).sort_values("customers", ascending=False)
