"""Visual report: tables plus charts, written to reports/."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

OUT = pathlib.Path("reports")


def _fmt(value, digits=2):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return str(value)


def chart_sentiment(summary: pd.DataFrame, exchanges: dict) -> str:
    fig, axes = plt.subplots(1, len(exchanges), figsize=(12, 4.2))
    if len(exchanges) == 1:
        axes = [axes]
    for ax, (code, meta) in zip(axes, exchanges.items()):
        sub = summary[summary["exchange"] == code].sort_values("sent_mean")
        colors = ["#1a7f37" if v > 0 else "#c0392b" if v < 0 else "#888" for v in sub["sent_mean"]]
        ax.barh(sub["label"], sub["sent_mean"], color=colors)
        ax.set_title(f"{meta['label']}: sentiment (24h, engagement weighted)")
        ax.axvline(0, color="#333", linewidth=0.8)
        ax.set_xlabel("sentiment score (-1 to 1)")
    fig.tight_layout()
    path = OUT / "sentiment_by_exchange.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def chart_mentions(summary: pd.DataFrame, exchanges: dict) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [f"{r.label} ({r.exchange})" for r in summary.itertuples()]
    ax.bar(labels, summary["mentions"], color="#2b6cb0")
    ax.set_ylabel("posts in last 10 days")
    ax.set_title("Social mentions per ticker")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    path = OUT / "mentions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def chart_scatter(panel: pd.DataFrame) -> str:
    data = panel.dropna(subset=["target_ret"])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(data["sent_ewm"], data["target_ret"] * 100, s=12, alpha=0.6, color="#2f855a")
    ax.axhline(0, color="#333", linewidth=0.8)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_xlabel("engagement-weighted sentiment at bar close")
    ax.set_ylabel("next bar return (%)")
    ax.set_title("Sentiment vs next-bar return (all tickers)")
    fig.tight_layout()
    path = OUT / "sentiment_vs_return.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def chart_predictions(preds: pd.DataFrame, tickers: list[str]) -> str:
    fig, axes = plt.subplots(1, min(2, len(tickers)), figsize=(11, 3.8))
    if len(tickers) == 1:
        axes = [axes]
    for ax, ticker in zip(axes, tickers[:2]):
        sub = preds[preds["ticker"] == ticker].sort_values("ts")
        if sub.empty:
            continue
        ax.plot(range(len(sub)), sub["next_close"], marker="o", label="actual n+1 close", color="#2b6cb0")
        ax.plot(range(len(sub)), sub["close"] * (1 + sub["pred_ret"]), marker="x",
                label="predicted n+1 close", color="#c0392b")
        ax.set_title(f"{ticker} held-out bars")
        ax.set_xlabel("test bar")
        ax.set_ylabel("price")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path = OUT / "prediction_vs_actual.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def build(summary: pd.DataFrame, panel: pd.DataFrame, results: dict, exchanges: dict,
          meta: dict) -> str:
    OUT.mkdir(exist_ok=True)
    charts = {
        "sentiment": chart_sentiment(summary, exchanges),
        "mentions": chart_mentions(summary, exchanges),
        "scatter": chart_scatter(panel),
        "preds": chart_predictions(pd.DataFrame(results["test_predictions"]),
                                   sorted(summary["ticker"].tolist())),
    }
    models = results["models"]
    comb = models["combined"]
    table_rows = []
    for row in summary.itertuples():
        table_rows.append(
            "<tr>"
            f"<td>{row.exchange}</td><td>{row.ticker}</td><td>{row.label}</td>"
            f"<td>{_fmt(row.price)}</td><td>{_fmt(row.sent_mean, 3)}</td>"
            f"<td>{row.direction}</td><td>{row.position}</td>"
            f"<td>{_fmt(row.support_1)}</td><td>{_fmt(row.resistance_1)}</td>"
            f"<td>{row.mentions}</td><td>{_fmt(row.pred_next_close)}</td>"
            "</tr>")
    model_rows = "".join(
        f"<tr><td>{name}</td><td>{_fmt(m.get('mae_return_pct'), 3)} pp</td>"
        f"<td>{_fmt(m.get('naive_return_pct'), 3)} pp</td>"
        f"<td>{_fmt(m['directional_accuracy'] * 100, 1)}%</td>"
        f"<td>{_fmt(m['spearman_ic'], 3)}</td><td>{m['n']}</td></tr>"
        for name, m in models.items())
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>HengSeng sentiment agent report</title>
<style>
body {{ font-family: -apple-system, Segoe UI, Roboto, sans-serif; margin: 32px; color: #1a202c; }}
h1 {{ font-size: 24px; }} h2 {{ font-size: 18px; margin-top: 32px; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
th {{ background: #f7fafc; }}
img {{ max-width: 100%; margin: 12px 0; border: 1px solid #e2e8f0; }}
.small {{ color: #4a5568; font-size: 13px; }}
</style></head><body>
<h1>HengSeng sentiment price-prediction agent</h1>
<p class="small">Generated {meta['generated_at']}. Data window: last {meta['days']} days.
Social sources: {meta['sources']}. News: Exa. Prices: Yahoo Finance {meta['interval']} bars.
Bars used: {meta['bars']}. Posts collected: {meta['posts']}. News items: {meta['news']}.</p>

<h2>Tickers by exchange</h2>
<table><tr><th>Exchange</th><th>Ticker</th><th>Asset</th><th>Price</th><th>Sentiment</th>
<th>Direction</th><th>Position</th><th>Support</th><th>Resistance</th><th>Mentions</th>
<th>Predicted n+1</th></tr>{''.join(table_rows)}</table>

<h2>Out-of-sample validation (chronological {int(results['split']['train_rows'])} train /
{int(results['split']['test_rows'])} test bars, cut-off {results['split']['cutoff']})</h2>
<table><tr><th>Model</th><th>MAE of next-bar return</th><th>Naive (predict 0 return)</th>
<th>Directional accuracy</th><th>Spearman IC</th><th>n</th></tr>{model_rows}</table>
<p class="small">The naive baseline is "next close equals this close", i.e. a predicted return of zero.
A model whose return MAE is not below that column has no measurable edge on this data.
Directional accuracy of 50% is a coin flip.</p>

<h2>Charts</h2>
<img src="{pathlib.Path(charts['sentiment']).name}" alt="sentiment by exchange">
<img src="{pathlib.Path(charts['mentions']).name}" alt="mentions">
<img src="{pathlib.Path(charts['scatter']).name}" alt="sentiment vs next return">
<img src="{pathlib.Path(charts['preds']).name}" alt="prediction vs actual">
</body></html>"""
    path = OUT / "report.html"
    path.write_text(html)
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, default=str))
    return str(path)
