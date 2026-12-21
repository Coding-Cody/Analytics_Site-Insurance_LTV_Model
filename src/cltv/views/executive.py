"""Executive summary: portfolio value, concentration, segments."""

from __future__ import annotations

import streamlit as st

from .. import charts, theme


def render(ctx: dict) -> None:
    book = ctx["filtered_book"]
    summary = ctx["segment_summary"]
    quality = ctx["quality"]

    theme.page_header(
        "Insurance CLV · Executive Summary",
        "Where customer value sits,\nand what to do about it",
        "A customer lifetime value summary and prediction system for an "
        "auto-insurance book: supervised CLV prediction with uncertainty "
        "bands, an expected-claim-cost model, and a survival × margin "
        "discounted-cash-flow layer for forward-looking decisions.",
    )

    top20 = book.nlargest(max(1, int(len(book) * 0.2)), "predicted_clv")
    theme.kpi_row([
        ("Customers in view", f"{len(book):,}",
         f"Policies effective {quality['effective_date_min']} → "
         f"{quality['effective_date_max']} (IBM sample book)"),
        ("Mean CLV label", theme.money(book["clv_label"].mean()),
         f"Median {theme.money(book['clv_label'].median())} · "
         f"p95 {theme.money(book['clv_label'].quantile(0.95))}"),
        ("Top 20% share of CLV",
         theme.pct(top20["clv_label"].sum() / book["clv_label"].sum()),
         "Share of actual CLV held by the top quintile by predicted CLV"),
        ("Portfolio forward CLV", theme.money(book["forward_clv"].sum()),
         "10-year survival × margin DCF at default assumptions "
         "(see Scenario Simulator)"),
        ("Mean monthly premium", theme.money(book["monthly_premium"].mean()),
         f"Expected loss ratio {book['expected_loss_ratio'].mean():.0%} "
         "on modelled claim cost"),
    ])

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.clv_distribution(book), width="stretch")
    with right:
        st.plotly_chart(charts.concentration(book), width="stretch")

    st.markdown("## Segments: value × risk × service experience")
    st.plotly_chart(charts.segment_bubble(summary), width="stretch")
    display = summary.copy()
    display["customer_share"] = display["customer_share"].map(lambda v: f"{v:.1%}")
    display["clv_share"] = display["clv_share"].map(lambda v: f"{v:.1%}")
    display["predicted_clv_mean"] = display["predicted_clv_mean"].map(theme.money)
    display["forward_clv_mean"] = display["forward_clv_mean"].map(theme.money)
    display["expected_loss_ratio_mean"] = display["expected_loss_ratio_mean"].map(
        lambda v: f"{v:.0%}")
    st.dataframe(
        display[["segment", "customers", "customer_share", "clv_share",
                 "predicted_clv_mean", "forward_clv_mean",
                 "expected_loss_ratio_mean", "recommended_action"]],
        width="stretch", hide_index=True)

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.group_mean_clv(book, "coverage", "Mean CLV by coverage tier"),
            width="stretch")
    with right:
        st.plotly_chart(
            charts.group_mean_clv(book, "sales_channel", "Mean CLV by sales channel"),
            width="stretch")

    crown = summary.loc[summary["segment"] == "Crown Jewels"]
    recover = summary.loc[summary["segment"] == "Protect & Recover"]
    expand = summary.loc[summary["segment"] == "Expand"]
    insights = []
    if len(crown):
        r = crown.iloc[0]
        insights.append(
            f"<li><b>Crown Jewels</b> are {r['customer_share']} of customers "
            f"but {r['clv_share']} of predicted CLV. Retention spend earns "
            "its highest return here.</li>")
    if len(recover):
        r = recover.iloc[0]
        insights.append(
            f"<li><b>Protect &amp; Recover</b> ({int(r['customers']):,} customers) "
            "combines high value with complaints, a recent claim, or high "
            "expected loss ratio. Fix the experience before selling anything.</li>")
    if len(expand):
        r = expand.iloc[0]
        insights.append(
            f"<li><b>Expand</b> ({int(r['customers']):,} single-policy, "
            "mid-value customers) is the cross-sell pool. Note the label "
            "artefact below before forecasting bundle uplift from this data.</li>")
    insights.append(
        "<li><b>Forward CLV vs CLV label gap:</b> the DCF layer values "
        "the average customer far below the IBM label. At roughly "
        "$31/month of modelled margin, the label implies over 20 years "
        "of discounted margin — not credible for auto-insurance "
        "retention. The label is a simulated construct that does not "
        "reconcile to premium-minus-claims cash flows; the DCF is the "
        "economically grounded number for budgeting, and reconciling "
        "the two definitions is step one with a real book.</li>")
    insights.append(
        "<li><b>Label artefact to investigate:</b> customers with exactly "
        f"2 policies carry a mean CLV label {quality['two_policy_clv_multiple_vs_one']:.1f}× "
        "the 1-policy mean, while 3+ policies fall back to roughly the "
        "1-policy level. That non-monotonic pattern looks like a label "
        "definition effect in the simulated sample, not economics. The "
        "model is allowed to learn it; a production team must not price "
        "or forecast from it until the definition is confirmed.</li>")
    theme.panel("What this means", "<ul>" + "".join(insights) + "</ul>")
    st.markdown(
        '<p class="footnote">Data: IBM Watson Analytics simulated '
        'auto-insurance sample (9,134 customers). Forward CLV uses '
        'transparent retention / expense / discount assumptions, not '
        'fitted churn, because the sample contains no lapse outcome. '
        'See Methodology &amp; Data for provenance and limits.</p>',
        unsafe_allow_html=True)
