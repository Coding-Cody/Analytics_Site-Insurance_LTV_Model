"""Model lab: leaderboard, calibration, importance, fairness, benchmark."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import charts, evaluation, theme


def render(ctx: dict) -> None:
    trained = ctx["trained"]
    book = ctx["book"]
    metrics = trained.metrics
    cv = metrics["cv"]
    temporal = metrics["temporal_holdout_jan_to_feb"]

    theme.page_header(
        "Model Lab",
        "Actuarial GLMs vs gradient boosting,\njudged out of fold",
        "Candidates span ElasticNet, Gamma and Tweedie GLMs, ExtraTrees "
        "and HistGradientBoosting. Selection is by 5-fold cross-validated "
        "MAE; calibration, ranking lift and a January→February temporal "
        "holdout decide whether the winner is usable.",
    )
    theme.kpi_row([
        ("Champion model", trained.champion_name,
         "Selected by cross-validated MAE, refit on the full book"),
        ("CV MAE", theme.money(cv["mae"]),
         f"RMSLE {cv['rmsle']:.3f} · R² {cv['r2']:.3f} · "
         f"portfolio bias {cv['bias_pct']:+.1f}%"),
        ("Ranking Gini (normalised)", f"{cv.get('gini_normalized', float('nan')):.3f}",
         f"Raw Gini {cv['gini']:.3f} vs oracle {cv.get('gini_oracle', float('nan')):.3f}. "
         f"Top 10% captures {cv['top10_capture']:.0%} of actual CLV; "
         f"top 20% captures {cv['top20_capture']:.0%}"),
        ("Temporal holdout MAE", theme.money(temporal["mae"]),
         f"Train Jan ({metrics['temporal_train_customers']:,}) → "
         f"test Feb ({metrics['temporal_test_customers']:,})"),
    ])

    st.markdown("## Leaderboard (5-fold cross-validation)")
    leaderboard = trained.leaderboard.copy()
    for col in ["mae", "rmse"]:
        leaderboard[col] = leaderboard[col].map(theme.money)
    for col in ["rmsle", "mape", "r2", "gini", "gini_oracle",
                "gini_normalized", "top10_capture", "top20_capture"]:
        if col in leaderboard:
            leaderboard[col] = leaderboard[col].map(lambda v: f"{v:.3f}")
    leaderboard["bias_pct"] = leaderboard["bias_pct"].map(lambda v: f"{v:+.1f}%")
    st.dataframe(leaderboard, width="stretch", hide_index=True)
    st.caption(
        "Reading guide: MAE is the typical dollar error; RMSLE penalises "
        "relative error on a skewed target; Gini / top-x capture measure "
        "ranking quality, which is what retention targeting actually uses; "
        "bias shows whether the portfolio total is over- or under-stated.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.decile_calibration(trained.deciles),
                        width="stretch")
    with right:
        st.plotly_chart(charts.actual_vs_predicted(trained.holdout),
                        width="stretch")

    st.plotly_chart(charts.importance_chart(trained.importance),
                    width="stretch")
    st.caption(
        "Permutation importance on a held-out split, grouped by raw "
        "feature before one-hot encoding. Correlated features share "
        "credit, so treat this as a ranking of signal groups, not a "
        "causal effect. Note the top signals are policy-count "
        "indicators — that is the two-policy label artefact showing up "
        "in the model, and exactly why importance must be read with "
        "the data-quality report, not alone. For customer-level "
        "explanations in production, add SHAP values on the champion.")

    st.markdown("## Fairness & stability slices")
    st.write(
        "Gender is excluded from model features and used here only as an "
        "audit slice. The same table should be produced for every "
        "protected or sensitive attribute relevant in the operating "
        "jurisdiction before any customer-facing use.")
    for column in ["gender", "state", "coverage", "sales_channel"]:
        slices = evaluation.slice_metrics(
            book, book["clv_label"].to_numpy(),
            book["predicted_clv"].to_numpy(), column)
        slices["actual_mean"] = slices["actual_mean"].map(theme.money)
        slices["predicted_mean"] = slices["predicted_mean"].map(theme.money)
        slices["mae"] = slices["mae"].map(theme.money)
        slices["bias_pct"] = slices["bias_pct"].map(lambda v: f"{v:+.1f}%")
        st.markdown(f"**By {column.replace('_', ' ')}**")
        st.dataframe(slices, width="stretch", hide_index=True)
    st.caption(
        "Slice metrics use in-sample champion predictions for coverage "
        "of small groups; use out-of-fold predictions for formal audits.")

    st.markdown("## External benchmark: real claims, frequency × severity")
    external = ctx.get("external_benchmark")
    if not external:
        st.info(
            "Run `python scripts/build_external_benchmark.py` to build the "
            "freMTPL2 benchmark (678,013 real French motor policies).")
        return
    freq = external["frequency"]
    sev = external["severity"]
    pure = external["pure_premium"]
    theme.kpi_row([
        ("Real policies", f"{external['policies']:,}",
         f"{external['claims']:,} claims · mean exposure "
         f"{external['mean_exposure']:.2f} policy-years"),
        ("Claim frequency", f"{external['claim_frequency_per_policy_year']:.3f}",
         "Claims per policy-year in freMTPL2"),
        ("Mean claim severity", f"€{external['mean_claim_amount']:,.0f}",
         "Per claim, freMTPL2 severity table"),
        ("Pure premium Gini", f"{pure['gini']:.3f}",
         "Frequency × severity ranking on held-out policies"),
    ])
    benchmark = pd.DataFrame([
        {"component": "Frequency (Poisson GLM, exposure-weighted)",
         "metric": "Poisson deviance (test)", "value": f"{freq['poisson_deviance']:.4f}"},
        {"component": "Frequency (Poisson GLM)",
         "metric": "Actual / predicted claims", "value": f"{freq['actual_to_predicted']:.3f}"},
        {"component": "Severity (Gamma GLM, claims only)",
         "metric": "Gamma deviance (test)", "value": f"{sev['gamma_deviance']:.4f}"},
        {"component": "Severity (Gamma GLM)",
         "metric": "Actual / predicted severity", "value": f"{sev['actual_to_predicted']:.3f}"},
        {"component": "Pure premium = frequency × severity",
         "metric": "Tweedie deviance p=1.5 (test)", "value": f"{pure['tweedie_deviance']:.1f}"},
        {"component": "Pure premium = frequency × severity",
         "metric": "Actual / predicted loss cost", "value": f"{pure['actual_to_predicted']:.3f}"},
    ])
    st.dataframe(benchmark, width="stretch", hide_index=True)
    st.caption(
        "Purpose: the IBM sample cannot validate expected claim cost "
        "against real claims. freMTPL2 can. The same frequency × severity "
        "structure is what a production margin model should use, with "
        "exposure offsets, large-loss capping and development factors "
        "added for a real book.")
