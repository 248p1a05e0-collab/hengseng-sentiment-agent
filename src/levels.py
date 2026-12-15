"""Support/resistance, direction and position from price bars plus sentiment."""
from __future__ import annotations

import pandas as pd


def pivot_levels(bars: pd.DataFrame) -> dict:
    """Classic floor-trader pivots from the most recent completed session."""
    bars = bars.copy()
    bars["ts"] = pd.to_datetime(bars["ts"], utc=True)
    bars["session"] = bars["ts"].dt.date
    sessions = sorted(bars["session"].unique())
    if not sessions:
        return {}
    last = bars[bars["session"] == sessions[-1]]
    high, low, close = float(last["high"].max()), float(last["low"].min()), float(last["close"].iloc[-1])
    p = (high + low + close) / 3
    return {
        "pivot": p,
        "support_1": 2 * p - high,
        "support_2": p - (high - low),
        "resistance_1": 2 * p - low,
        "resistance_2": p + (high - low),
        "recent_low": float(bars["low"].tail(24).min()),
        "recent_high": float(bars["high"].tail(24).max()),
    }


def direction(sentiment: float, ret_1: float) -> str:
    score = 0.7 * sentiment + 0.3 * (1.0 if ret_1 > 0 else -1.0 if ret_1 < 0 else 0.0)
    if score > 0.15:
        return "up"
    if score < -0.15:
        return "down"
    return "flat"


def position(direction_label: str, sentiment: float) -> str:
    if direction_label == "up" and sentiment > 0.15:
        return "long"
    if direction_label == "down" and sentiment < -0.15:
        return "short"
    return "no position"
