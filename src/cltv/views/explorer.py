"""Customer explorer: ranked book + individual customer profile."""

from __future__ import annotations

import streamlit as st

from .. import charts, config, segmentation, theme


def render(ctx: dict) -> None:
    book = ctx["filtered_book"].copy()
    theme.page_header(
        "Customer Explorer",
        "Every customer, scored and explained",
        "Rank the book by predicted CLV, inspect the uncertainty band, "
        "and open a customer to see margin decomposition, survival, "
        "segment and the recommended next action.",
    )

    controls = st.columns([2, 1, 1])
    segment_filter = controls[0].multiselect(
        "Segment", sorted(book["segment"].astype(str).unique()),
        default=sorted(book["segment"].astype(str).unique()))
    min_percentile = controls[1].slider("Min CLV percentile", 0, 95, 0, step=5)
    sort_by = controls[2].selectbox(
        "Sort by", ["predicted_clv", "forward_clv", "monthly_margin_now",
                    "expected_loss_ratio", "clv_label"])

    view = book[
        book["segment"].astype(str).isin(segment_filter)
        & (book["clv_percentile"] >= min_percentile)
    ].sort_values(sort_by, ascending=False)

    st.caption(f"{len(view):,} customers match. Showing the top 200.")
    table = view.head(200)[[
        "customer_id", "segment", "state", "coverage", "policy_type",
        "number_of_policies", "tenure_months", "monthly_premium",
        "clv_label", "predicted_clv", "clv_p10", "clv_p90",
        "forward_clv", "expected_loss_ratio", "open_complaints",
    ]].copy()
    for col in ["clv_label", "predicted_clv", "clv_p10", "clv_p90", "forward_clv"]:
        table[col] = table[col].map(theme.money)
    table["expected_loss_ratio"] = table["expected_loss_ratio"].map(lambda v: f"{v:.0%}")
    st.dataframe(table, width="stretch", hide_index=True)

    st.download_button(
        "Download scored book (CSV)",
        data=view.to_csv(index=False).encode("utf-8"),
        file_name="customer_clv_scores.csv", mime="text/csv")

    st.markdown("## Customer profile")
    if view.empty:
        st.info("No customers match the current filters.")
        return
    customer_id = st.selectbox(
        "Customer", view["customer_id"].head(500).tolist(),
        help="Top 500 customers under the current filters and sort.")
    row = view.loc[view["customer_id"] == customer_id].iloc[0]

    st.markdown(
        f'<span class="badge gold">{row["segment"]}</span>'
        f'<span class="badge">{row["policy_type"]} · {row["coverage"]}</span>'
        f'<span class="badge soft">{row["state"]} · {row["sales_channel"]}</span>',
        unsafe_allow_html=True)
    theme.kpi_row([
        ("Predicted CLV", theme.money(row["predicted_clv"]),
         f"P10 {theme.money(row['clv_p10'])} · P90 {theme.money(row['clv_p90'])} "
         f"· percentile {row['clv_percentile']:.0f}"),
        ("CLV label (sample)", theme.money(row["clv_label"]),
         "IBM-provided label, shown for model checking only"),
        ("Forward CLV (DCF)", theme.money(row["forward_clv"]),
         f"Expected remaining tenure {row['expected_remaining_months']:.0f} months"),
        ("Monthly margin", theme.money(row["monthly_margin_now"]),
         f"Premium {theme.money(row['monthly_premium'])}/mo · expected "
         f"loss ratio {row['expected_loss_ratio']:.0%}"),
        ("Retention survival", f"{row['survival_12m']:.0%} / {row['survival_36m']:.0%}",
         "Still a customer at 12 / 36 months under default assumptions"),
    ])

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.margin_waterfall(row, config.SCENARIO.expense_ratio),
            width="stretch")
    with right:
        theme.panel("Recommended next action",
                    f"<p>{segmentation.SEGMENT_ACTIONS[str(row['segment'])]}</p>"
                    f"<p>Tenure {int(row['tenure_months'])} months · "
                    f"{int(row['number_of_policies'])} "
                    f"{'policy' if row['number_of_policies'] == 1 else 'policies'} · "
                    f"last claim {int(row['months_since_last_claim'])} months ago · "
                    f"{int(row['open_complaints'])} open complaint(s) · "
                    f"vehicle {row['vehicle_class']} ({row['vehicle_size']}).</p>"
                    "<p>Actions are service and retention prompts, not "
                    "automated pricing or coverage decisions.</p>")
