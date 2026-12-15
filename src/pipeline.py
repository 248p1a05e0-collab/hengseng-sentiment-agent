"""End-to-end run: prices -> social posts (Apify) -> news (Exa) -> sentiment ->
features -> out-of-sample model -> per-ticker levels -> visual report.

    python -m src.pipeline --days 10
    python -m src.pipeline --days 10 --reuse   # reuse data/raw/*.json, no scraping
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
from datetime import datetime, timezone

import pandas as pd
import yaml

from . import apify_source, exa_source, features, levels, model, prices, report

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"


def load_env() -> dict:
    env_path = ROOT / ".env"
    env = {}
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, value = line.split("=", 1)
                env[key.strip()] = value.strip()
    env.setdefault("APIFY_TOKEN", os.environ.get("APIFY_TOKEN", ""))
    env.setdefault("EXA_API_KEY", os.environ.get("EXA_API_KEY", ""))
    return env


def load_config() -> dict:
    return yaml.safe_load((ROOT / "config" / "universe.yaml").read_text())


def all_assets(cfg: dict) -> list[dict]:
    out = []
    for code, meta in cfg["exchanges"].items():
        for asset in meta["assets"]:
            out.append({**asset, "exchange": code})
    return out


def collect_posts(cfg: dict, days: int, token: str, reuse: bool) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / "posts.json"
    if reuse and cache.exists():
        return pd.DataFrame(json.loads(cache.read_text()))
    records: list[dict] = []
    actors = cfg["apify_actors"]
    for code, meta in cfg["exchanges"].items():
        assets = [{**a, "exchange": code} for a in meta["assets"]]
        for source in meta["social_sources"]:
            print(f"[apify] {source} for {code}: {len(assets)} assets", flush=True)
            if source == "lihkg":
                got = apify_source.collect_lihkg(assets, token, actors["lihkg"]["actor_id"],
                                                 days=days, per_keyword=20, max_replies=8)
            elif source == "telegram":
                got = apify_source.collect_telegram(assets, token, actors["telegram"]["actor_id"],
                                                    days=days, per_keyword=40)
            elif source == "blind":
                got = apify_source.collect_blind(assets, token, actors["blind"]["actor_id"],
                                                 per_ticker=20)
            else:
                got = []
            print(f"  -> {len(got)} posts", flush=True)
            records.extend(got)
    cache.write_text(json.dumps(records, ensure_ascii=False, indent=1))
    return pd.DataFrame(records)


def collect_news(cfg: dict, days: int, api_key: str, reuse: bool) -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / "news.json"
    if reuse and cache.exists():
        return pd.DataFrame(json.loads(cache.read_text()))
    items = exa_source.fetch_news(all_assets(cfg), api_key, days=days)
    cache.write_text(json.dumps(items, ensure_ascii=False, indent=1))
    return pd.DataFrame(items)


def summarise(cfg: dict, bars: pd.DataFrame, panel: pd.DataFrame, posts: pd.DataFrame,
              results: dict) -> pd.DataFrame:
    preds = pd.DataFrame(results["test_predictions"])
    last_pred = {}
    if not preds.empty:
        for ticker, group in preds.groupby("ticker"):
            last_pred[ticker] = float(group.sort_values("ts")["pred_ret"].iloc[-1])
    rows = []
    for code, meta in cfg["exchanges"].items():
        for asset in meta["assets"]:
            ticker = asset["ticker"]
            tb = bars[bars["ticker"] == ticker]
            if tb.empty:
                continue
            latest = tb.sort_values("ts").iloc[-1]
            lv = levels.pivot_levels(tb)
            tp = posts[posts["ticker"] == ticker] if not posts.empty else posts
            sent = 0.0
            window_mentions = 0
            if not tp.empty:
                end = tp["ts"].max()
                recent_posts = tp[tp["ts"] > end - pd.Timedelta("24h")]
                if len(recent_posts):
                    weights = recent_posts["weight"] + 1e-9
                    sent = float((recent_posts["sentiment"] * weights).sum() / weights.sum())
                    window_mentions = int(len(recent_posts))
            recent = panel[(panel["ticker"] == ticker)].sort_values("ts").tail(1)
            ret_1 = 0.0
            if len(recent) and not pd.isna(recent["ret_1"].iloc[0]):
                ret_1 = float(recent["ret_1"].iloc[0])
            direction = levels.direction(sent, ret_1)
            pred_ret = last_pred.get(ticker, 0.0)
            rows.append({
                "exchange": code, "ticker": ticker, "label": asset["name"],
                "price": float(latest["close"]),
                "ts": str(latest["ts"]),
                "sent_mean": sent,
                "mentions": int(tp.shape[0]) if not posts.empty else 0,
                "mentions_24h": window_mentions,
                "direction": direction,
                "position": levels.position(direction, sent),
                "support_1": lv.get("support_1"),
                "support_2": lv.get("support_2"),
                "resistance_1": lv.get("resistance_1"),
                "resistance_2": lv.get("resistance_2"),
                "pivot": lv.get("pivot"),
                "pred_next_close": float(latest["close"]) * (1 + pred_ret),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=10)
    parser.add_argument("--reuse", action="store_true", help="reuse cached raw scrape")
    parser.add_argument("--interval", default=None)
    args = parser.parse_args()

    cfg = load_config()
    env = load_env()
    interval = args.interval or cfg.get("bar_interval", "60m")
    days = args.days or cfg["lookback_days"]

    print("[prices] downloading bars", flush=True)
    bars = prices.fetch_universe([a["ticker"] for a in all_assets(cfg)],
                                 interval=interval, rng=cfg.get("bar_range", "1mo"))
    print(f"  -> {len(bars)} bars across {bars['ticker'].nunique()} tickers", flush=True)

    posts = collect_posts(cfg, days, env.get("APIFY_TOKEN", ""), args.reuse)
    posts = features.score_texts(posts)
    news = collect_news(cfg, days, env.get("EXA_API_KEY", ""), args.reuse)
    news = features.score_texts(news)

    print("[features] building panel", flush=True)
    panel = features.build_panel(bars, posts, news)
    PROC.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROC / "panel.csv", index=False)
    if not posts.empty:
        posts.to_csv(PROC / "posts_scored.csv", index=False)
    if not news.empty:
        news.to_csv(PROC / "news_scored.csv", index=False)

    print("[model] out-of-sample evaluation", flush=True)
    results = model.evaluate(panel)

    summary = summarise(cfg, bars, panel, posts, results)
    summary.to_csv(PROC / "ticker_summary.csv", index=False)

    meta = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "days": days, "interval": interval, "bars": len(bars),
        "posts": len(posts), "news": len(news),
        "sources": ", ".join(sorted(posts["source"].unique())) if not posts.empty else "none",
    }
    path = report.build(summary, panel, results, cfg["exchanges"], meta)
    print(f"[report] {path}", flush=True)
    print(json.dumps(results["models"], indent=2), flush=True)


if __name__ == "__main__":
    main()
