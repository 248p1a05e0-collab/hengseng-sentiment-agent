"""Price bars from Yahoo Finance's public chart endpoint (no API key needed)."""
from __future__ import annotations

import time

import pandas as pd
import requests

YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
HEADERS = {"User-Agent": "Mozilla/5.0 (sentiment-price-agent)"}


def fetch_bars(ticker: str, interval: str = "60m", rng: str = "1mo") -> pd.DataFrame:
    params = {"range": rng, "interval": interval, "includePrePost": "false"}
    last_error = None
    for attempt in range(3):
        try:
            resp = requests.get(YAHOO.format(ticker=ticker), params=params,
                                headers=HEADERS, timeout=30)
            resp.raise_for_status()
            payload = resp.json()["chart"]["result"][0]
            ts = payload["timestamp"]
            quote = payload["indicators"]["quote"][0]
            df = pd.DataFrame({
                "ts": pd.to_datetime(ts, unit="s", utc=True),
                "open": quote["open"],
                "high": quote["high"],
                "low": quote["low"],
                "close": quote["close"],
                "volume": quote["volume"],
            })
            df["ticker"] = ticker
            df = df.dropna(subset=["close"]).reset_index(drop=True)
            if df.empty:
                raise ValueError(f"no bars returned for {ticker}")
            return df
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"price download failed for {ticker}: {last_error}")


def fetch_universe(tickers: list[str], interval: str = "60m", rng: str = "1mo") -> pd.DataFrame:
    frames = []
    for ticker in tickers:
        frames.append(fetch_bars(ticker, interval=interval, rng=rng))
    bars = pd.concat(frames, ignore_index=True)
    return bars.sort_values(["ticker", "ts"]).reset_index(drop=True)
