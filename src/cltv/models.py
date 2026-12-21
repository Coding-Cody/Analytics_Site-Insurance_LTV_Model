"""CLV prediction models.

Why this shape, for insurance specifically
-----------------------------------------
Insurance is a *contractual* setting: the customer pays a recurring
premium and either renews or lapses.  The textbook retail model
(BG/NBD + Gamma-Gamma) assumes non-contractual repeat purchases with an
unobserved "alive" state, which is the wrong data-generating process
here.  The industry-standard decomposition is instead

    CLV = sum_t  S(t) * E[margin_t | alive] / (1 + d)^t

with a retention / survival model S(t) and a conditional margin model
(premium - expected claim cost - expenses).  ``clv_engine.py``
implements that DCF layer explicitly.

This module fits the supervised half that the public data can support:
predicting the provided CLV label, plus an expected-claim-cost model.
Candidates span the actuarial-to-ML spectrum so the trade-off is
visible rather than asserted:

* ElasticNet on log-CLV        -- interpretable linear baseline
* Gamma / Tweedie GLM          -- actuarial workhorses for skewed,
                                  strictly positive, heteroskedastic targets
* ExtraTrees                   -- strong tabular baseline
* HistGradientBoosting (log)   -- modern GBM, usually the champion
* HistGradientBoosting (Gamma) -- GBM with an insurance-appropriate loss

Selection is by cross-validated MAE, with RMSLE / Gini / decile
calibration reported alongside.  A pseudo-temporal holdout (train on
January-effective policies, test on February) checks stability across
time, which random CV alone cannot.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, GammaRegressor, TweedieRegressor
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config, evaluation, features


def _histgb(loss: str = "squared_error", quantile: float | None = None,
            **overrides) -> HistGradientBoostingRegressor:
    params = dict(
        learning_rate=config.MODEL.histgb_learning_rate,
        max_iter=config.MODEL.histgb_max_iter,
        max_leaf_nodes=config.MODEL.histgb_max_leaf_nodes,
        min_samples_leaf=config.MODEL.histgb_min_samples_leaf,
        l2_regularization=config.MODEL.histgb_l2,
        random_state=config.RANDOM_STATE,
    )
    params.update(overrides)
    if quantile is not None:
        try:  # scikit-learn >= 1.4 style
            return HistGradientBoostingRegressor(
                loss="quantile", quantile=quantile, **params)
        except TypeError:  # older style
            return HistGradientBoostingRegressor(
                loss="quantile", alpha=quantile, **params)  # type: ignore[arg-type]
    return HistGradientBoostingRegressor(loss=loss, **params)


def make_preprocessor(numeric: list[str], categorical: list[str],
                      scale_numeric: bool = False) -> ColumnTransformer:
    numeric_steps: list = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical),
    ])


def _log_target(estimator) -> TransformedTargetRegressor:
    """Fit on log1p(CL V); predict back on the dollar scale.

    Note: exponentiating a log-scale mean underestimates the dollar
    mean (Jensen).  We report portfolio bias explicitly and the DCF
    layer, not this label model, is what sizes money decisions.
    """
    return TransformedTargetRegressor(
        regressor=estimator, func=np.log1p, inverse_func=np.expm1)


def candidate_models() -> dict[str, Pipeline]:
    num, cat = features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES
    plain = lambda est: Pipeline([("prep", make_preprocessor(num, cat)), ("model", est)])
    scaled = lambda est: Pipeline([
        ("prep", make_preprocessor(num, cat, scale_numeric=True)), ("model", est)])
    return {
        "ElasticNet (log)": scaled(_log_target(ElasticNet(alpha=0.01, l1_ratio=0.2, max_iter=5000))),
        "Gamma GLM": scaled(GammaRegressor(alpha=0.5, max_iter=500)),
        "Tweedie GLM (p=1.5)": scaled(TweedieRegressor(power=1.5, alpha=1.0, max_iter=300)),
        "ExtraTrees (log)": plain(_log_target(ExtraTreesRegressor(
            n_estimators=250, min_samples_leaf=3, n_jobs=-1,
            random_state=config.RANDOM_STATE))),
        "HistGB (Gamma loss)": plain(_histgb(loss="gamma")),
        "HistGB (log)": plain(_log_target(_histgb())),
    }


@dataclass
class TrainedCLV:
    champion_name: str
    champion: Pipeline
    quantile_low: Pipeline
    quantile_high: Pipeline
    claim_model: Pipeline
    leaderboard: pd.DataFrame
    holdout: pd.DataFrame            # actual / predicted on temporal holdout
    deciles: pd.DataFrame
    importance: pd.DataFrame
    metrics: dict = field(default_factory=dict)


def train_clv_models(df: pd.DataFrame) -> TrainedCLV:
    """Cross-validate candidates, then refit the champion on all data."""
    X = features.build_features(df)
    y = df["clv_label"].to_numpy(dtype=float)
    cv = KFold(n_splits=config.MODEL.cv_folds, shuffle=True,
               random_state=config.RANDOM_STATE)

    rows, oof_predictions = [], {}
    for name, model in candidate_models().items():
        oof = cross_val_predict(model, X, y, cv=cv, n_jobs=None)
        oof = np.clip(oof, 1.0, None)
        oof_predictions[name] = oof
        rows.append({"model": name, **evaluation.regression_metrics(y, oof)})
    leaderboard = (
        pd.DataFrame(rows).sort_values("mae").reset_index(drop=True))
    champion_name = str(leaderboard.loc[0, "model"])

    # Pseudo-temporal holdout: January-effective -> February-effective.
    january = df["effective_to_date"] < "2011-02-01"
    temporal_model = candidate_models()[champion_name]
    temporal_model.fit(X[january], y[january.to_numpy()])
    holdout_pred = np.clip(temporal_model.predict(X[~january]), 1.0, None)
    holdout = pd.DataFrame({
        "actual": y[~january.to_numpy()], "predicted": holdout_pred})
    temporal_metrics = evaluation.regression_metrics(
        holdout["actual"].to_numpy(), holdout_pred)

    # Random holdout for permutation importance (grouped by raw feature,
    # before one-hot expansion, so the ranking is readable).
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=config.MODEL.holdout_fraction,
        random_state=config.RANDOM_STATE)
    probe = candidate_models()[champion_name].fit(X_tr, y_tr)
    # Subsample for importance: ranking is stable long before using
    # every holdout row, and this keeps offline training time sane.
    rng = np.random.default_rng(config.RANDOM_STATE)
    idx = rng.choice(len(X_te), size=min(2000, len(X_te)), replace=False)
    perm = permutation_importance(
        probe, X_te.iloc[idx], y_te[idx], n_repeats=3,
        random_state=config.RANDOM_STATE,
        scoring="neg_mean_absolute_error")
    importance = (
        pd.DataFrame({"feature": X.columns,
                      "mae_increase": perm.importances_mean,
                      "std": perm.importances_std})
        .sort_values("mae_increase", ascending=False)
        .reset_index(drop=True))

    # Final champion + quantile band, refit on the full book.
    champion = candidate_models()[champion_name].fit(X, y)
    num, cat = features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES
    quantile_low = Pipeline([
        ("prep", make_preprocessor(num, cat)),
        ("model", _log_target(_histgb(quantile=0.10, max_iter=280)))])
    quantile_high = Pipeline([
        ("prep", make_preprocessor(num, cat)),
        ("model", _log_target(_histgb(quantile=0.90, max_iter=280)))])
    quantile_low.fit(X, y)
    quantile_high.fit(X, y)

    # Expected annual claim cost (frequency x severity collapsed into a
    # Tweedie-style Gamma GBM; the external freMTPL2 benchmark validates
    # the explicit two-part version on real claims).
    claim_model = Pipeline([
        ("prep", make_preprocessor(features.CLAIM_MODEL_NUMERIC,
                                   features.CATEGORICAL_FEATURES)),
        ("model", _histgb(loss="gamma", max_iter=280))])
    claim_model.fit(X[features.CLAIM_MODEL_FEATURES],
                    df["total_claim_amount"].to_numpy(dtype=float))

    champion_oof = oof_predictions[champion_name]
    metrics = {
        "champion": champion_name,
        "cv": evaluation.regression_metrics(y, champion_oof),
        "temporal_holdout_jan_to_feb": temporal_metrics,
        "temporal_train_customers": int(january.sum()),
        "temporal_test_customers": int((~january).sum()),
    }
    return TrainedCLV(
        champion_name=champion_name,
        champion=champion,
        quantile_low=quantile_low,
        quantile_high=quantile_high,
        claim_model=claim_model,
        leaderboard=leaderboard,
        holdout=holdout,
        deciles=evaluation.decile_table(y, champion_oof),
        importance=importance,
        metrics=metrics,
    )


def predict_customers(trained: TrainedCLV, df: pd.DataFrame) -> pd.DataFrame:
    """Score every customer: CLV point + band + expected claim cost."""
    X = features.build_features(df)
    scores = pd.DataFrame(index=df.index)
    scores["predicted_clv"] = np.clip(trained.champion.predict(X), 1.0, None)
    low = np.clip(trained.quantile_low.predict(X), 1.0, None)
    high = np.clip(trained.quantile_high.predict(X), 1.0, None)
    # Quantile crossing can occur in sparse regions; enforce ordering.
    scores["clv_p10"] = np.minimum(low, scores["predicted_clv"])
    scores["clv_p90"] = np.maximum(high, scores["predicted_clv"])
    scores["expected_annual_claim"] = np.clip(
        trained.claim_model.predict(X[features.CLAIM_MODEL_FEATURES]), 0.0, None)
    scores["expected_loss_ratio"] = (
        scores["expected_annual_claim"] / (df["monthly_premium"] * 12))
    scores["clv_percentile"] = scores["predicted_clv"].rank(pct=True) * 100
    return scores
