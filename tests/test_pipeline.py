"""Smoke + invariant tests. Run: python -m pytest tests/ -q
(or plain: python tests/test_pipeline.py)"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cltv import clv_engine, data_pipeline, features, segmentation  # noqa: E402


def _book() -> pd.DataFrame:
    return data_pipeline.load_customer_book()


def test_customer_book_loads_and_validates():
    book = _book()
    assert len(book) == 9134
    assert book["customer_id"].is_unique
    assert (book["clv_label"] > 0).all()
    assert book["effective_to_date"].notna().all()


def test_no_leakage_or_protected_features():
    X = features.build_features(_book())
    for banned in features.EXCLUDED_FROM_MODEL:
        assert banned not in X.columns, banned
    assert list(X.columns) == features.ALL_FEATURES


def test_claim_model_features_exclude_claim_derived():
    for banned in ["total_claim_amount", "loss_ratio_proxy",
                   "claim_intensity_monthly"]:
        assert banned not in features.CLAIM_MODEL_FEATURES


def test_forward_clv_monotonic_in_retention_and_discount():
    book = _book().head(500)
    claims = book["total_claim_amount"]
    base = clv_engine.forward_clv(book, claims, clv_engine.Scenario())
    better_retention = clv_engine.forward_clv(
        book, claims, clv_engine.Scenario(retention_uplift_pp=0.03))
    higher_discount = clv_engine.forward_clv(
        book, claims, clv_engine.Scenario(annual_discount_rate=0.15))
    assert better_retention["forward_clv"].sum() > base["forward_clv"].sum()
    assert higher_discount["forward_clv"].sum() < base["forward_clv"].sum()
    assert base["survival_12m"].between(0, 1).all()
    assert (base["expected_remaining_months"] > 0).all()


def test_segments_cover_every_customer():
    book = _book().copy()
    book["predicted_clv"] = book["clv_label"]
    book["expected_loss_ratio"] = (
        book["total_claim_amount"] / (book["monthly_premium"] * 12))
    book["forward_clv"] = book["clv_label"]
    segments = segmentation.assign_segments(book)
    assert segments.notna().all()
    assert set(segments.unique()) <= set(segmentation.SEGMENT_ACTIONS)
    summary = segmentation.segment_summary(
        book.assign(segment=segments))
    assert summary["customers"].sum() == len(book)
    assert np.isclose(summary["clv_share"].sum(), 1.0)


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
