"""Insurance Customer Lifetime Value — Streamlit entry point.

Run locally:      streamlit run app.py
Deploy:           push to GitHub, then Streamlit Community Cloud
                  (main file: app.py).  The sample CSV is committed
                  under data/raw, so no secrets are needed.

This file only wires things together: load -> train (cached) -> score
-> segment -> route to a page view.  All logic lives in src/cltv/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))

from cltv import (  # noqa: E402
    clv_engine, data_pipeline, models, segmentation, theme)
from cltv.views import executive, explorer, methodology, model_lab, simulator  # noqa: E402

st.set_page_config(
    page_title="Insurance CLV Intelligence",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()


@st.cache_resource(show_spinner="Loading CLV intelligence…")
def load_and_score():
    """Serve offline-trained artifacts; train in-app only as fallback.

    Regenerate artifacts after changing data, features or models:
        python scripts/train.py
    """
    external = data_pipeline.load_external_benchmark()
    artifacts = data_pipeline.load_serving_artifacts()
    if artifacts is not None:
        book, trained, quality = artifacts
        return book, trained, quality, external
    book_raw = data_pipeline.load_customer_book()
    quality = data_pipeline.data_quality_report(book_raw)
    trained = models.train_clv_models(book_raw)
    scores = models.predict_customers(trained, book_raw)
    forward = clv_engine.forward_clv(
        book_raw, scores["expected_annual_claim"], clv_engine.Scenario())
    book = pd.concat([book_raw, scores, forward], axis=1)
    book["segment"] = segmentation.assign_segments(book)
    return book, trained, quality, external


book, trained, quality, external = load_and_score()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">CLV Intelligence</div>'
        '<div class="sidebar-eyebrow">Insurance · Customer Value</div>',
        unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Portfolio filters**")
    states = st.multiselect("State", sorted(book["state"].unique()),
                            default=sorted(book["state"].unique()))
    policy_types = st.multiselect(
        "Policy type", sorted(book["policy_type"].unique()),
        default=sorted(book["policy_type"].unique()))
    coverages = st.multiselect(
        "Coverage", ["Basic", "Extended", "Premium"],
        default=["Basic", "Extended", "Premium"])
    st.markdown("---")
    st.caption(
        "Sample book: IBM Watson Analytics simulated auto-insurance data "
        "(9,134 customers, 2011). External benchmark: freMTPL2 real "
        "French motor claims. See Methodology & Data.")

filtered = book[
    book["state"].isin(states)
    & book["policy_type"].isin(policy_types)
    & book["coverage"].isin(coverages)
].copy()

if filtered.empty:
    st.warning("No customers match the portfolio filters. Widen the selection in the sidebar.")
    st.stop()

ctx = {
    "book": book,
    "filtered_book": filtered,
    "trained": trained,
    "quality": quality,
    "external_benchmark": external,
    "segment_summary": segmentation.segment_summary(filtered),
}

# Top horizontal navigation, matching the analytics portfolio.
# Views stay plain render(ctx) functions; st.Page wraps each one.
def _page(render):
    def _run() -> None:
        render(ctx)
    return _run


navigation = st.navigation(
    [
        st.Page(_page(executive.render), title="Executive Summary", url_path="executive-summary",
                icon=":material/dashboard:", default=True),
        st.Page(_page(explorer.render), title="Customer Explorer", url_path="customer-explorer",
                icon=":material/groups:"),
        st.Page(_page(model_lab.render), title="Model Lab", url_path="model-lab",
                icon=":material/monitoring:"),
        st.Page(_page(simulator.render), title="Scenario Simulator", url_path="scenario-simulator",
                icon=":material/tune:"),
        st.Page(_page(methodology.render), title="Methodology & Data", url_path="methodology-data",
                icon=":material/menu_book:"),
    ],
    position="top",
)
navigation.run()
