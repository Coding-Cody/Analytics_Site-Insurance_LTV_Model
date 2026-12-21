"""Train offline and write artifacts (metrics, importance, scores).

Usage:  python scripts/train.py
The Streamlit app trains in-memory with caching and does not need
these artifacts; they exist for inspection, CI and reproducibility.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cltv import (  # noqa: E402
    clv_engine, config, data_pipeline, models, segmentation)


def main() -> None:
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    book_raw = data_pipeline.load_customer_book()
    quality = data_pipeline.data_quality_report(book_raw)
    trained = models.train_clv_models(book_raw)
    scores = models.predict_customers(trained, book_raw)
    forward = clv_engine.forward_clv(
        book_raw, scores["expected_annual_claim"], clv_engine.Scenario())
    book = pd.concat([book_raw, scores, forward], axis=1)
    book["segment"] = segmentation.assign_segments(book)

    book.to_csv(config.SCORES_PATH, index=False)
    trained.importance.to_csv(config.IMPORTANCE_PATH, index=False)
    payload = {
        "data_quality": quality,
        "metrics": trained.metrics,
        "leaderboard": trained.leaderboard.to_dict(orient="records"),
        "deciles": trained.deciles.to_dict(orient="records"),
        "holdout": trained.holdout.round(2).to_dict(orient="records"),
        "segment_summary": segmentation.segment_summary(book).astype(str)
        .to_dict(orient="records"),
    }
    config.METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(trained.leaderboard.round(3).to_string(index=False))
    print(f"\nChampion: {trained.champion_name}")
    print(f"Scores -> {config.SCORES_PATH}")
    print(f"Metrics -> {config.METRICS_PATH}")


if __name__ == "__main__":
    main()
