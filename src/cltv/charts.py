"""Plotly chart builders.  Views pass data in; styling stays in theme.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import evaluation, theme


def clv_distribution(book: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_histogram(
        x=book["clv_label"].clip(upper=book["clv_label"].quantile(0.99)),
        nbinsx=48, marker_color=theme.PASTELS[0], opacity=0.95, name="CLV label")
    fig.add_vline(x=book["clv_label"].median(), line_color=theme.GOLD,
                  line_width=2.5,
                  annotation_text=f"Median {theme.money(book['clv_label'].median())}",
                  annotation_font_color=theme.INK)
    fig.add_vline(x=book["clv_label"].mean(), line_color=theme.TEAL_DARK,
                  line_dash="dash",
                  annotation_text=f"Mean {theme.money(book['clv_label'].mean())}",
                  annotation_position="top left")
    fig.update_layout(title="Customer lifetime value is right-skewed",
                      xaxis_title="CLV label (USD, capped at p99)",
                      yaxis_title="Customers")
    return theme.style_fig(fig)


def concentration(book: pd.DataFrame) -> go.Figure:
    curve = evaluation.concentration_curve(
        book["clv_label"].to_numpy(), book["predicted_clv"].to_numpy())
    fig = go.Figure()
    fig.add_scatter(x=curve["customer_share"] * 100,
                    y=curve["clv_share_captured"] * 100,
                    mode="lines", line=dict(color=theme.INK, width=3),
                    name="Model ranking")
    fig.add_scatter(x=[0, 100], y=[0, 100], mode="lines",
                    line=dict(color=theme.GREY, dash="dash", width=1.5),
                    name="Random ranking")
    for share in (0.10, 0.20):
        captured = evaluation.top_share_capture(
            book["clv_label"].to_numpy(), book["predicted_clv"].to_numpy(), share)
        fig.add_scatter(x=[share * 100], y=[captured * 100], mode="markers+text",
                        marker=dict(color=theme.GOLD, size=11,
                                    line=dict(color=theme.INK, width=1.2)),
                        text=[f"Top {int(share*100)}% → {captured:.0%} of CLV"],
                        textposition="bottom right", showlegend=False)
    fig.update_layout(title="Value concentration: where the money sits",
                      xaxis_title="Customers ranked by predicted CLV (%)",
                      yaxis_title="Share of total CLV captured (%)")
    return theme.style_fig(fig)


def segment_bubble(summary: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        summary, x="expected_loss_ratio_mean", y="predicted_clv_mean",
        size="customers", color="segment", text="segment",
        size_max=64, color_discrete_map=theme.SEGMENT_COLORS)
    fig.update_traces(textposition="top center",
                      marker=dict(line=dict(color="white", width=1.2), opacity=0.92))
    fig.update_layout(
        title="Segments: value vs expected loss ratio (bubble = customers)",
        xaxis_title="Expected loss ratio (claims / premium)",
        yaxis_title="Mean predicted CLV (USD)")
    fig.update_xaxes(tickformat=".0%")
    return theme.style_fig(fig, legend=False)


def group_mean_clv(book: pd.DataFrame, column: str, title: str) -> go.Figure:
    grouped = (book.groupby(column, observed=True)
               .agg(mean_clv=("clv_label", "mean"), customers=("customer_id", "size"))
               .reset_index().sort_values("mean_clv"))
    fig = go.Figure(go.Bar(
        x=grouped["mean_clv"], y=grouped[column].astype(str), orientation="h",
        marker_color=[theme.PASTELS[2] if i == len(grouped) - 1
                      else theme.PASTELS[i % len(theme.PASTELS)]
                      for i in range(len(grouped))],
        text=[f"{theme.money(v)} · n={n:,}" for v, n in
              zip(grouped["mean_clv"], grouped["customers"])],
        textposition="outside"))
    fig.update_layout(title=title, xaxis_title="Mean CLV label (USD)",
                      yaxis_title="")
    return theme.style_fig(fig, height=max(300, 52 * len(grouped)), legend=False)


def decile_calibration(deciles: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_bar(x=deciles["decile"], y=deciles["actual_mean"],
                name="Actual mean CLV", marker_color=theme.INK)
    fig.add_bar(x=deciles["decile"], y=deciles["predicted_mean"],
                name="Predicted mean CLV", marker_color=theme.ACCENT)
    fig.update_layout(title="Decile calibration (out-of-fold predictions)",
                      xaxis_title="Predicted CLV decile (1 = lowest)",
                      yaxis_title="Mean CLV (USD)", barmode="group")
    return theme.style_fig(fig)


def actual_vs_predicted(holdout: pd.DataFrame) -> go.Figure:
    sample = holdout.sample(min(1500, len(holdout)), random_state=42)
    cap = holdout["actual"].quantile(0.99)
    fig = go.Figure()
    fig.add_scatter(x=sample["actual"].clip(upper=cap),
                    y=sample["predicted"].clip(upper=cap), mode="markers",
                    marker=dict(color=theme.BLUE, size=5, opacity=0.45),
                    name="February holdout customers")
    fig.add_scatter(x=[0, cap], y=[0, cap], mode="lines",
                    line=dict(color=theme.ROSE, width=2.5, dash="dash"),
                    name="Perfect prediction")
    fig.update_layout(title="Temporal holdout: train January → test February",
                      xaxis_title="Actual CLV (USD)", yaxis_title="Predicted CLV (USD)")
    return theme.style_fig(fig)


def importance_chart(importance: pd.DataFrame, top_n: int = 14) -> go.Figure:
    top = importance.head(top_n).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=top["mae_increase"], y=top["feature"], orientation="h",
        marker_color=theme.PASTELS[4],
        error_x=dict(type="data", array=top["std"], color=theme.GOLD)))
    fig.update_layout(
        title="Permutation importance (MAE increase when shuffled)",
        xaxis_title="Increase in MAE (USD)", yaxis_title="")
    return theme.style_fig(fig, height=460, legend=False)


def margin_waterfall(row: pd.Series, expense_ratio: float) -> go.Figure:
    premium = float(row["monthly_premium"])
    expenses = premium * expense_ratio
    claim = float(row["expected_annual_claim"]) / 12
    margin = premium - expenses - claim
    fig = go.Figure(go.Waterfall(
        x=["Monthly premium", "Expenses", "Expected claims", "Monthly margin"],
        y=[premium, -expenses, -claim, margin],
        measure=["absolute", "relative", "relative", "total"],
        connector=dict(line=dict(color=theme.MUTED)),
        increasing=dict(marker=dict(color=theme.TEAL_DARK)),
        decreasing=dict(marker=dict(color=theme.ROSE)),
        totals=dict(marker=dict(color=theme.INK)),
        text=[theme.money(v) for v in [premium, -expenses, -claim, margin]],
        textposition="outside"))
    fig.update_layout(title="Monthly margin decomposition",
                      yaxis_title="USD / month")
    return theme.style_fig(fig, height=340, legend=False)


def survival_curves(book: pd.DataFrame) -> go.Figure:
    """Illustrative survival by segment from hazard multipliers."""
    from . import clv_engine, config
    months = np.arange(0, 121)
    base_hazard = -np.log(config.SCENARIO.annual_retention_base) / 12
    fig = go.Figure()
    for segment, group in book.groupby("segment", observed=True):
        hazard = base_hazard * group["hazard_multiplier"].median()
        fig.add_scatter(x=months / 12, y=np.exp(-hazard * months) * 100,
                        mode="lines", name=str(segment),
                        line=dict(width=2.6, color=theme.SEGMENT_LINE_COLORS.get(
                            str(segment), theme.ACCENT)))
    fig.update_layout(title="Illustrative retention survival by segment",
                      xaxis_title="Years from today",
                      yaxis_title="Still a customer (%)")
    return theme.style_fig(fig)


def sensitivity_tornado(table: pd.DataFrame) -> go.Figure:
    ordered = table.reindex(table["delta"].abs().sort_values().index)
    fig = go.Figure(go.Bar(
        x=ordered["delta_pct"] * 100, y=ordered["shock"], orientation="h",
        marker_color=[theme.TEAL_DARK if v >= 0 else theme.ROSE
                      for v in ordered["delta_pct"]],
        text=[f"{v:+.1%}" for v in ordered["delta_pct"]],
        textposition="outside"))
    fig.update_layout(title="Portfolio CLV sensitivity (one shock at a time)",
                      xaxis_title="Change in portfolio forward CLV (%)",
                      yaxis_title="")
    return theme.style_fig(fig, height=380, legend=False)
