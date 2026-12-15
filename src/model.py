"""Out-of-sample validation of the n+1 price prediction.

The split is chronological: everything before the cut-off trains, everything
after it is the held-out test set. No shuffling, no leakage from future bars.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from .features import PRICE_FEATURES, SENTIMENT_FEATURES


def chronological_split(panel: pd.DataFrame, train_frac: float = 0.7):
    data = panel.dropna(subset=["target_ret", "next_close"]).copy()
    stamps = np.sort(data["ts"].unique())
    if len(stamps) < 6:
        raise ValueError(f"not enough bars to split: {len(stamps)} timestamps")
    cut = stamps[max(1, int(len(stamps) * train_frac) - 1)]
    train = data[data["ts"] <= cut]
    test = data[data["ts"] > cut]
    return train, test, pd.Timestamp(cut)


def _fit(train: pd.DataFrame, features: list[str]):
    model = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("ridge", Ridge(alpha=1.0)),
    ])
    model.fit(train[features].astype(float), train["target_ret"].astype(float))
    return model


def _score(test: pd.DataFrame, pred_ret: np.ndarray) -> dict:
    actual_ret = test["target_ret"].to_numpy()
    last_close = test["close"].to_numpy()
    pred_price = last_close * (1 + pred_ret)
    naive_price = last_close
    actual_price = test["next_close"].to_numpy()
    mae = float(np.mean(np.abs(pred_price - actual_price)))
    rmse = float(np.sqrt(np.mean((pred_price - actual_price) ** 2)))
    naive_mae = float(np.mean(np.abs(naive_price - actual_price)))
    naive_rmse = float(np.sqrt(np.mean((naive_price - actual_price) ** 2)))
    direction = float(np.mean(np.sign(pred_ret) == np.sign(actual_ret)))
    if len(test) > 2 and np.std(pred_ret) > 0 and np.std(actual_ret) > 0:
        ic = float(stats.spearmanr(pred_ret, actual_ret).statistic)
    else:
        ic = float("nan")
    mae_pct = float(np.mean(np.abs(pred_ret - actual_ret)) * 100)
    naive_pct = float(np.mean(np.abs(actual_ret)) * 100)
    return {
        "n": int(len(test)),
        "mae_return_pct": mae_pct,
        "naive_return_pct": naive_pct,
        "mae": mae, "rmse": rmse,
        "naive_mae": naive_mae, "naive_rmse": naive_rmse,
        "directional_accuracy": direction,
        "spearman_ic": ic,
    }


def evaluate(panel: pd.DataFrame, train_frac: float = 0.7) -> dict:
    train, test, cut = chronological_split(panel, train_frac)
    all_features = SENTIMENT_FEATURES + PRICE_FEATURES
    results: dict = {
        "split": {"cutoff": str(cut), "train_rows": int(len(train)),
                  "test_rows": int(len(test)),
                  "train_tickers": sorted(train["ticker"].unique().tolist()),
                  "test_tickers": sorted(test["ticker"].unique().tolist())},
        "models": {},
    }
    for name, features in [
        ("sentiment_only", SENTIMENT_FEATURES),
        ("price_only", PRICE_FEATURES),
        ("combined", all_features),
    ]:
        model = _fit(train, features)
        pred = model.predict(test[features].astype(float))
        results["models"][name] = _score(test, pred)
        if name == "combined":
            results["coefficients"] = dict(zip(
                features, [float(c) for c in model.named_steps["ridge"].coef_]))

    rf = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=7)),
    ])
    rf.fit(train[all_features].astype(float), train["target_ret"].astype(float))
    results["models"]["random_forest"] = _score(test, rf.predict(test[all_features].astype(float)))

    # per-ticker breakdown for the combined ridge model
    model = _fit(train, all_features)
    test = test.copy()
    test["pred_ret"] = model.predict(test[all_features].astype(float))
    per_ticker = {}
    for ticker, group in test.groupby("ticker"):
        if len(group) >= 3:
            per_ticker[ticker] = _score(group.reset_index(drop=True), group["pred_ret"].to_numpy())
    results["per_ticker"] = per_ticker
    results["test_predictions"] = test[["ticker", "ts", "close", "next_close", "pred_ret",
                                        "target_ret", "sent_mean", "mentions"]].assign(
        ts=test["ts"].astype(str)).to_dict(orient="records")
    return results
