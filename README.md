# HengSeng sentiment price-prediction agent

Python pipeline that predicts an asset's next-bar price from social-media sentiment plus
recent news, for five HK-listed and five Korean-listed tickers. Built for the Tzuroni /
CrowdWisdomTrading "trading sentiment agent" assessment.

The pipeline is honest about what it found: on the ten days of data it could collect, the
sentiment model does **not** beat a naive "price stays the same" baseline out of sample.
The numbers are in [What the validation shows](#what-the-validation-shows).

## What it does

1. **Prices** - hourly bars for ten tickers from Yahoo Finance's public chart endpoint
   (no key, no scraping).
2. **Social posts** - two sources per exchange, through Apify actors:
   * Hong Kong: **LIHKG** (`claude_code_reviewer~lihkg-scraper-en`, keyword search) and
     **Telegram** public channels (`lofomachines~telegram-keyword-search-scraper`).
   * Korea: **Telegram** (same actor) and **Blind / TeamBlind**
     (`hypebridge~blind-post-scraper`).
3. **News** - per-ticker recent news from **Exa** (`https://api.exa.ai/search`), limited to
   the same ten-day window.
4. **Sentiment** - a multilingual finance lexicon scorer (Cantonese/Traditional Chinese,
   Korean, English) with negation handling, emoji weights and a VADER blend for English.
   Engagement-weighted so a post with more likes/views counts more.
5. **Features and model** - sentiment, mention volume, engagement, news sentiment and price
   features are aligned to each price bar; a Ridge regression (plus a Random Forest
   comparison) predicts the next bar's return. The split is chronological: everything before
   the cut-off trains, everything after it is held out.
6. **Per-ticker output** - current price, sentiment, direction, position, pivot
   support/resistance levels and the predicted next-bar close.
7. **Visual report** - `reports/report.html` with tables and four charts (sentiment by
   exchange, mentions, sentiment vs next return, prediction vs actual).

## Repo layout

```
config/universe.yaml     tickers, keywords, Apify actor IDs
src/prices.py            Yahoo Finance bars
src/apify_source.py      Apify actor runs + normalisation to one post schema
src/exa_source.py        Exa news search
src/sentiment.py         multilingual lexicon sentiment
src/features.py          bar/post/news alignment, feature panel
src/model.py             chronological split, Ridge / Random Forest, metrics
src/levels.py            pivots, support/resistance, direction, position
src/report.py            charts + HTML report
src/pipeline.py          end-to-end run
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in the two keys
python -m src.pipeline --days 10          # full run: scrape + model + report
python -m src.pipeline --days 10 --reuse  # reuse data/raw/*.json, no scraping
```

`.env`:

```
APIFY_TOKEN=...
EXA_API_KEY=...
```

Outputs: `data/processed/panel.csv`, `data/processed/posts_scored.csv`,
`data/processed/ticker_summary.csv`, `reports/report.html`, `reports/metrics.json`.

## Data collected in this run (15 Dec 2026)

| item | value |
| --- | --- |
| price bars | 1,425 hourly bars, 10 tickers, 16 Nov - 15 Dec 2026 |
| social posts | 230 (Telegram 216, LIHKG 14) inside the 10-day window |
| news items | 80 (Exa, 8 per ticker) |
| tickers with at least one post | 7 of 10 |
| bars whose trailing 24h window has a post | 18.9% |

## What the validation shows

Held-out bars: 425 (train 990, cut-off 2026-12-07 02:00 UTC). Errors are the mean absolute
error of the predicted next-bar return, in percentage points, against the naive baseline
that predicts zero return.

| model | MAE (pp) | naive (pp) | directional accuracy | Spearman IC | n |
| --- | --- | --- | --- | --- | --- |
| sentiment only | 0.625 | 0.610 | 46.1% | -0.008 | 425 |
| price only | 0.613 | 0.610 | 45.2% | 0.057 | 425 |
| combined | 0.622 | 0.610 | 46.8% | 0.018 | 425 |
| random forest | 0.676 | 0.610 | 44.5% | 0.024 | 425 |

**Reading it straight:** no model beats the naive baseline on return error, directional
accuracy sits below a coin flip, and the rank correlation between predicted and realised
returns is indistinguishable from zero. The fitted sentiment coefficients are also close to
zero (`sent_mean` -0.0016, `sent_ewm` -0.0015).

The reason is the data, not just the model. Ten days of posts is roughly seven trading days
per ticker, most hourly bars have no post in their window, and the posts that do arrive are
noisy (a Tencent Cloud promotion counts as a Tencent post). A predictive edge, if one exists,
needs weeks of history per ticker, a relevance filter on every post, and ticker-level models
rather than one pooled model. Those are the next steps listed below.

## Known gaps

* **Blind returned no posts.** The actor works on feed URLs but its keyword-search URLs
  (`teamblind.com/search?q=`, `/kr/search?keyword=`) returned zero items, so the Korean side
  effectively runs on Telegram alone. Fix: a Naver Finance 종목토론실 actor, or Blind's
  search endpoint once the actor supports it.
* **LIHKG is thin for these five tickers** (14 posts in ten days) and its keyword search
  matches unrelated threads (e.g. 美團 in a story about a family reunion).
* **No follower counts.** None of the three sources exposes author follower counts in their
  actor output; engagement (likes, dislikes, replies, views) is captured instead.
* **Lexicon sentiment is crude** for Cantonese slang and Korean board abbreviations. It is
  transparent and free, but a Korean/Chinese finance-tuned transformer would score better.
* **Free-tier budget.** Apify free plan gives $5 of monthly usage; the run above stayed
  inside it (see `reports/metrics.json` for run sizes). Exa free plan gives $10 of credits.

## Next steps

1. Add a relevance classifier (keyword + finance-term filter) so promotional posts drop out.
2. Backfill 30-60 days of posts per ticker to get enough bars per ticker.
3. Per-ticker models with a walk-forward split, not one pooled model.
4. Add a Naver 종목토론실 scraper so Korea has two working social sources.
5. Score sentiment with a finance-tuned multilingual model and compare against the lexicon.
