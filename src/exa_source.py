"""Recent news per asset through the Exa search API (exa.com)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import requests

EXA_SEARCH = "https://api.exa.ai/search"


def fetch_news(assets: list[dict], api_key: str, days: int = 10,
               per_asset: int = 8) -> list[dict]:
    since = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    out: list[dict] = []
    for asset in assets:
        query = f"{asset['name']} {asset['ticker']} stock news"
        body = {
            "query": query,
            "numResults": per_asset,
            "type": "auto",
            "startPublishedDate": since,
            "contents": {"text": {"maxCharacters": 1200}},
        }
        try:
            resp = requests.post(EXA_SEARCH, headers={"x-api-key": api_key,
                                                      "Content-Type": "application/json"},
                                 json=body, timeout=90)
            resp.raise_for_status()
            results = resp.json().get("results", [])
        except Exception as exc:  # noqa: BLE001
            print(f"  exa news failed for {asset['ticker']}: {exc}")
            continue
        for item in results:
            text = " ".join(str(x) for x in [item.get("title") or "", item.get("text") or ""])
            out.append({
                "ticker": asset["ticker"],
                "ts": item.get("publishedDate") or "",
                "title": item.get("title") or "",
                "text": text[:3000],
                "url": item.get("url") or "",
                "source": "exa",
            })
    return out
