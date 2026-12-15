"""Collect social posts through Apify actors and normalise them to one schema.

Each record: source, ticker, ts (UTC), text, likes, dislikes, shares, views,
followers, author, url.
"""
from __future__ import annotations

import time
from datetime import datetime, timezone

import requests

APIFY_BASE = "https://api.apify.com/v2"


def run_actor(actor_id: str, run_input: dict, token: str, timeout: int = 900,
              retries: int = 2) -> list[dict]:
    """Run an actor synchronously and return its dataset items."""
    url = f"{APIFY_BASE}/acts/{actor_id}/run-sync-get-dataset-items"
    last_error = None
    for attempt in range(retries + 1):
        try:
            resp = requests.post(url, params={"token": token}, json=run_input, timeout=timeout)
            if resp.status_code in (200, 201):
                data = resp.json()
                if isinstance(data, list):
                    return data
                raise RuntimeError(f"unexpected actor payload: {str(data)[:200]}")
            last_error = f"{resp.status_code} {resp.text[:300]}"
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Apify actor {actor_id} failed: {last_error}")


def _g(row: dict, *keys, default=None):
    for key in keys:
        if isinstance(row, dict) and row.get(key) not in (None, "", []):
            return row[key]
    return default


def _iso(value) -> str | None:
    if not value:
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()
    text = str(value).replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat()
    except ValueError:
        return None


def _num(value) -> int:
    if isinstance(value, dict):
        return sum(_num(v) for v in value.values())
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str):
        digits = "".join(ch for ch in value if ch.isdigit())
        return int(digits) if digits else 0
    return 0


def _record(source, ticker, text, ts, likes=0, dislikes=0, shares=0, views=0,
            followers=0, author="", url="") -> dict | None:
    if not text or not str(text).strip():
        return None
    ts_iso = _iso(ts)
    if not ts_iso:
        return None
    return {
        "source": source, "ticker": ticker, "ts": ts_iso,
        "text": str(text)[:4000],
        "likes": _num(likes), "dislikes": _num(dislikes),
        "shares": _num(shares), "views": _num(views),
        "followers": _num(followers), "author": str(author or "")[:200],
        "url": str(url or ""),
    }


def _expand_replies(item: dict) -> list[dict]:
    replies = _g(item, "replies", "reply_items", default=[]) or []
    return [r for r in replies if isinstance(r, dict)]


def collect_lihkg(assets: list[dict], token: str, actor_id: str, days: int = 10,
                  per_keyword: int = 40, max_replies: int = 15) -> list[dict]:
    out: list[dict] = []
    for asset in assets:
        keywords = asset["keywords"][:2]
        payload = {
            "mode": "search", "keywords": keywords, "maxItems": per_keyword,
            "maxReplies": max_replies, "dateFrom": f"{days}d",
            "order": "desc_reply_time",
        }
        items = run_actor(actor_id, payload, token)
        for item in items:
            base_text = " ".join(str(x) for x in [
                _g(item, "title", default=""),
                _g(item, "own_text", "content", default=""),
            ] if x)
            rec = _record(
                "lihkg", asset["ticker"], base_text,
                _g(item, "created_at", "create_time", "last_reply_at"),
                likes=_g(item, "like_count", "likes", default=0),
                dislikes=_g(item, "dislike_count", default=0),
                shares=_g(item, "reply_count", default=0),
                views=_g(item, "view_count", default=0),
                author=_g(item, "author", default=""),
                url=_g(item, "thread_url", "url", default=""),
            )
            if rec:
                out.append(rec)
            for reply in _expand_replies(item):
                rrec = _record(
                    "lihkg", asset["ticker"],
                    _g(reply, "content", "text", default=""),
                    _g(reply, "created_at", "time", default=""),
                    likes=_g(reply, "like_count", "likes", default=0),
                    author=_g(reply, "author", default=""),
                    url=_g(item, "thread_url", default=""),
                )
                if rrec:
                    out.append(rrec)
    return out


def collect_telegram(assets: list[dict], token: str, actor_id: str, days: int = 10,
                     per_keyword: int = 50) -> list[dict]:
    out: list[dict] = []
    for asset in assets:
        payload = {
            "mode": "keyword", "keywords": asset["keywords"][:2],
            "maxResultsPerKeyword": per_keyword, "afterDate": f"{days} days",
            "languageCode": "", "countryCode": "",
        }
        try:
            items = run_actor(actor_id, payload, token)
        except RuntimeError as exc:
            print(f"  telegram keyword run failed for {asset['ticker']}: {exc}")
            continue
        for item in items:
            text = " ".join(str(x) for x in [
                _g(item, "text", "message", "message_text", "caption", default=""),
            ] if x)
            rec = _record(
                "telegram", asset["ticker"], text,
                _g(item, "date", "publishedAt", "posted_at", "timestamp"),
                likes=_g(item, "reactions", "reaction_count", "likes", default=0),
                shares=_g(item, "forwards", "shares", default=0),
                views=_g(item, "views", "view_count", default=0),
                followers=_g(item, "subscribers", "channel_subscribers",
                             "members_count", default=0),
                author=_g(item, "channel", "channel_name", "channel_username",
                          "sender", default=""),
                url=_g(item, "url", "link", "message_url", default=""),
            )
            if rec:
                out.append(rec)
    return out


def collect_blind(assets: list[dict], token: str, actor_id: str,
                  per_ticker: int = 30) -> list[dict]:
    out: list[dict] = []
    for asset in assets:
        query = asset["keywords"][0]
        payload = {
            "startUrls": [{"url": f"https://www.teamblind.com/kr/search?q={query}"},
                          {"url": f"https://www.teamblind.com/search?q={query}"}],
            "maxItems": per_ticker, "scrapePostsFromLists": True,
            "scrapeComments": False, "maxPages": 3, "maxConcurrency": 2,
        }
        try:
            items = run_actor(actor_id, payload, token)
        except RuntimeError as exc:
            print(f"  blind run failed for {asset['ticker']}: {exc}")
            continue
        for item in items:
            text = " ".join(str(x) for x in [
                _g(item, "title", default=""),
                _g(item, "body", "content", "text", "preview", default=""),
            ] if x)
            rec = _record(
                "blind", asset["ticker"], text,
                _g(item, "createdAt", "created_at", "date", "posted_at"),
                likes=_g(item, "likeCount", "likes", "upvotes", default=0),
                shares=_g(item, "commentCount", "comments", default=0),
                views=_g(item, "viewCount", "views", default=0),
                author=_g(item, "company", "author", "companyName", default=""),
                url=_g(item, "url", "postUrl", default=""),
            )
            if rec:
                out.append(rec)
    return out
