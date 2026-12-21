"""Scenario simulator: the survival x margin DCF, with levers."""

from __future__ import annotations

import streamlit as st

from .. import charts, clv_engine, config, theme


def render(ctx: dict) -> None:
    book = ctx["filtered_book"]
    theme.page_header(
        "Scenario Simulator",
        "What is a point of retention worth?",
        "Forward CLV = Σ survival(t) × margin(t) discounted. Move the "
        "levers to price retention programmes, premium changes and claim "
        "inflation before spending money on them. Retention here is a "
        "transparent assumption, not a fitted churn model — the public "
        "sample has no lapse outcome to fit.",
    )

    controls = st.columns(3)
    retention = controls[0].slider(
        "Base annual retention", 0.70, 0.97,
        config.SCENARIO.annual_retention_base, step=0.01, format="%.2f")
    uplift_pp = controls[0].slider(
        "Retention uplift (pp)", -0.05, 0.08, 0.0, step=0.005, format="%.3f")
    premium_change = controls[1].slider(
        "Premium change", -0.10, 0.15, 0.0, step=0.01, format="%.2f")
    claim_extra = controls[1].slider(
        "Extra claim inflation (pp / yr)", -0.02, 0.08, 0.0,
        step=0.005, format="%.3f")
    discount = controls[2].slider(
        "Discount rate", 0.00, 0.20, config.SCENARIO.annual_discount_rate,
        step=0.01, format="%.2f")
    horizon = controls[2].slider("Horizon (years)", 3, 15,
                                 config.SCENARIO.horizon_years, step=1)
    expense = st.slider(
        "Expense ratio (share of premium)", 0.10, 0.50,
        config.SCENARIO.expense_ratio, step=0.01, format="%.2f")

    base = clv_engine.Scenario()
    scenario = clv_engine.Scenario(
        horizon_years=horizon, annual_discount_rate=discount,
        annual_retention_base=retention, retention_uplift_pp=uplift_pp,
        premium_change_pct=premium_change,
        claim_inflation_extra_pct=claim_extra, expense_ratio=expense)

    base_forward = clv_engine.forward_clv(
        book, book["expected_annual_claim"], base)
    scenario_forward = clv_engine.forward_clv(
        book, book["expected_annual_claim"], scenario)
    base_total = base_forward["forward_clv"].sum()
    scenario_total = scenario_forward["forward_clv"].sum()
    delta = scenario_total - base_total

    theme.kpi_row([
        ("Portfolio forward CLV", theme.money(scenario_total),
         f"Base case {theme.money(base_total)} over {horizon} years"),
        ("Scenario impact", f"{theme.money(delta)} ({delta / base_total:+.1%})",
         "Versus default assumptions, same customers in view"),
        ("Mean forward CLV", theme.money(scenario_forward["forward_clv"].mean()),
         f"Median {theme.money(scenario_forward['forward_clv'].median())}"),
        ("Expected remaining tenure",
         f"{scenario_forward['expected_remaining_months'].mean():.0f} months",
         "Survival-weighted, before discounting"),
        ("Negative-margin share",
         f"{(scenario_forward['monthly_margin_now'] < 0).mean():.1%}",
         "Customers whose expected claims + expenses exceed premium today"),
    ])

    if uplift_pp > 0:
        # Break-even framing: how much can we spend per customer to buy
        # this retention uplift and still break even?
        per_customer = delta / max(len(book), 1)
        theme.panel(
            "Retention break-even",
            f"<p>A <b>{uplift_pp:.1%}</b> retention uplift is worth "
            f"<b>{theme.money(delta)}</b> in portfolio CLV, or "
            f"<b>{theme.money(per_customer)} per customer</b> in view. "
            "That is the maximum average spend on the retention "
            "programme (offers, service, discounts) before it destroys "
            "value — before counting any cross-sell benefit. Target the "
            "spend at Protect &amp; Recover and Crown Jewels first, and "
            "validate the uplift with a randomised holdout, because "
            "assumed uplift is not measured uplift.</p>")

    left, right = st.columns(2)
    with left:
        sensitivity = clv_engine.sensitivity(
            book, book["expected_annual_claim"], scenario)
        st.plotly_chart(charts.sensitivity_tornado(sensitivity),
                        width="stretch")
    with right:
        merged = book.copy()
        merged["scenario_forward_clv"] = scenario_forward["forward_clv"].to_numpy()
        by_segment = (
            merged.groupby("segment", observed=True)
            .agg(customers=("customer_id", "size"),
                 base_forward_clv=("forward_clv", "sum"),
                 scenario_forward_clv=("scenario_forward_clv", "sum"))
            .reset_index())
        by_segment["delta"] = (by_segment["scenario_forward_clv"]
                               - by_segment["base_forward_clv"])
        for col in ["base_forward_clv", "scenario_forward_clv", "delta"]:
            by_segment[col] = by_segment[col].map(theme.money)
        st.markdown("### Impact by segment")
        st.dataframe(by_segment, width="stretch", hide_index=True)
        st.plotly_chart(charts.survival_curves(book), width="stretch")

    st.markdown(
        '<p class="footnote">Formula: CLV = Σ<sub>t</sub> S(t) · m(t) / '
        '(1+d)<sup>t/12</sup>, monthly steps. Margin = premium × '
        '(1 − expense ratio) − expected claim cost. Survival uses a '
        'proportional-hazards multiplier (complaints, premium burden, '
        'recent claim raise hazard; tenure and cross-sell lower it) with '
        'coefficients documented in <code>src/cltv/clv_engine.py</code>. '
        'Replace with a fitted survival model once renewal outcomes exist.</p>',
        unsafe_allow_html=True)
