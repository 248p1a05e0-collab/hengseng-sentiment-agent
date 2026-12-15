"""Turn price bars, social posts and news into one aligned feature panel."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .sentiment import score_text

SENTIMENT_FEATURES = ["sent_mean", "sent_ewm", "sent_pos_share", "sent_neg_share",
                      "log_mentions", "news_sent_mean", "log_news"]
PRICE_FEATURES = ["ret_1", "ret_3", "vol_6", "range_pos", "vol_z"]


def score_texts(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df.assign(sentiment=[])
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    df["sentiment"] = df["text"].map(score_text)
    def col(name):
        return df[name] if name in df.columns else pd.Series(0, index=df.index, dtype=float)
    engagement = (col("likes") + col("dislikes") + col("shares") + col("views") / 100.0)
    df["engagement"] = engagement
    df["weight"] = np.log1p(engagement.clip(lower=0))
    return df


def build_panel(bars: pd.DataFrame, posts: pd.DataFrame, news: pd.DataFrame,
                window: str = "24h") -> pd.DataFrame:
    """One row per (ticker, bar): sentiment features at bar close t, target at t+1."""
    bars = bars.copy()
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    delta = pd.Timedelta(window)
    rows = []
    for ticker, group in bars.groupby("ticker", sort=True):
        g = group.sort_values("ts").reset_index(drop=True)
        g["ret_1"] = g["close"].pct_change()
        g["ret_3"] = g["close"].pct_change(3)
        g["vol_6"] = g["ret_1"].rolling(6).std()
        g["vol_z"] = (g["volume"] - g["volume"].rolling(24).mean()) / g["volume"].rolling(24).std()
        g["range_pos"] = (g["close"] - g["low"].rolling(24).min()) / (
            g["high"].rolling(24).max() - g["low"].rolling(24).min())
        g["target_ret"] = g["close"].shift(-1) / g["close"] - 1.0
        g["next_close"] = g["close"].shift(-1)
        g["target_up"] = (g["target_ret"] > 0).astype(float)

        tp = posts[posts["ticker"] == ticker] if not posts.empty else posts
        tn = news[news["ticker"] == ticker] if not news.empty else news
        for _, bar in g.iterrows():
            t = bar["ts"]
            recent = tp[(tp["ts"] <= t) & (tp["ts"] > t - delta)] if not tp.empty else tp
            recent_news = tn[(tn["ts"] <= t) & (tn["ts"] > t - delta)] if not tn.empty else tn
            sent = recent["sentiment"] if len(recent) else pd.Series(dtype=float)
            weights = recent["weight"] if len(recent) else pd.Series(dtype=float)
            ew = float((sent * (weights + 1e-9)).sum() / (weights + 1e-9).sum()) if len(recent) else 0.0
            rows.append({
                "ticker": ticker,
                "ts": t,
                "close": bar["close"],
                "mentions": int(len(recent)),
                "log_mentions": float(np.log1p(len(recent))),
                "sent_mean": float(sent.mean()) if len(recent) else 0.0,
                "sent_ewm": ew,
                "sent_pos_share": float((sent > 0.05).mean()) if len(recent) else 0.0,
                "sent_neg_share": float((sent < -0.05).mean()) if len(recent) else 0.0,
                "engagement": float(recent["engagement"].sum()) if len(recent) else 0.0,
                "news_count": int(len(recent_news)),
                "log_news": float(np.log1p(len(recent_news))),
                "news_sent_mean": float(recent_news["sentiment"].mean()) if len(recent_news) else 0.0,
                "ret_1": bar["ret_1"], "ret_3": bar["ret_3"], "vol_6": bar["vol_6"],
                "range_pos": bar["range_pos"], "vol_z": bar["vol_z"],
                "target_ret": bar["target_ret"], "next_close": bar["next_close"],
                "target_up": bar["target_up"],
            })
    panel = pd.DataFrame(rows)
    return panel.sort_values(["ts", "ticker"]).reset_index(drop=True)
