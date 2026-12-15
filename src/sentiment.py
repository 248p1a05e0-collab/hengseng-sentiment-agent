"""Multilingual, lexicon-based sentiment scoring for social posts and news.

Why a lexicon and not a transformer: the pipeline has to run on a free tier with
no model downloads, and the posts are mixed Cantonese (LIHKG), Korean (Blind /
Naver) and English. A small hand-built finance lexicon per language is crude but
transparent, deterministic and free. ``score_text`` returns a value in [-1, 1].

The scorer is deliberately simple:
  * find positive and negative finance terms (per language),
  * flip the polarity of a term preceded by a negation marker,
  * add a small weight for bullish/bearish emoji,
  * normalise with (pos - neg) / (pos + neg + 1) so short posts are not
    automatically extreme.
"""
from __future__ import annotations

import re

try:  # English fallback is optional so the pipeline runs without the package
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    _VADER = SentimentIntensityAnalyzer()
except Exception:  # pragma: no cover
    _VADER = None

ZH_POS = ["升", "上升", "上升", "大漲", "漲", "漲價", "反彈", "看好", "買入", "增持", "牛",
          "突破", "新高", "利好", "強勢", "賺", "賺錢", "好", "支持", "上望", "炒上"]
ZH_NEG = ["跌", "下跌", "跌穿", "暴跌", "大跌", "看淡", "賣出", "減持", "熊", "新低",
          "利淡", "弱勢", "蝕", "虧", "壞", "崩", "爆煲", "插水", "恐慌", "止蝕"]
ZH_NEGATORS = ["不", "沒", "無", "未"]

KO_POS = ["상승", "급등", "오른", "매수", "강세", "호재", "신고가", "상한가", "좋", "희망",
          "반등", "이익", "수혜", "목표가 상향", "매집"]
KO_NEG = ["하락", "급락", "떨어", "매도", "약세", "악재", "신저가", "하한가", "나쁘",
          "손실", "우려", "폭락", "공매도", "목표가 하향", "물렸"]
KO_NEGATORS = ["안 ", "못 ", "불", "비"]

EN_POS = ["bullish", "bull", "buy", "long", "rally", "beat", "upgrade", "surge", "moon",
          "breakout", "strong", "profit", "undervalued", "outperform", "gain"]
EN_NEG = ["bearish", "bear", "sell", "short", "crash", "miss", "downgrade", "dump", "weak",
          "loss", "overvalued", "underperform", "drop", "fall", "panic"]
EN_NEGATORS = ["not ", "no ", "never ", "isn't ", "don't "]

UP_EMOJI = ["🚀", "📈", "🆙", "💹", "🔥", "🤑"]
DOWN_EMOJI = ["📉", "💩", "🔻", "🩸", "😱", "👎"]


def _script(text: str) -> str:
    han = len(re.findall(r"[\u4e00-\u9fff]", text))
    hangul = len(re.findall(r"[\uac00-\ud7a3]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if hangul >= han and hangul >= latin and hangul > 0:
        return "ko"
    if han >= latin and han > 0:
        return "zh"
    return "en"


def _count_terms(text: str, terms: list[str], negators: list[str]) -> tuple[int, int]:
    pos = neg = 0
    for term in terms:
        start = 0
        while True:
            idx = text.find(term, start)
            if idx == -1:
                break
            window = text[max(0, idx - 4):idx]
            negated = any(n in window for n in negators)
            start = idx + len(term)
            if negated:
                neg += 1
            else:
                pos += 1
    return pos, neg


def score_text(text: str) -> float:
    """Return sentiment in [-1, 1] for one post or headline."""
    if not text or not text.strip():
        return 0.0
    text = text.strip()
    lang = _script(text)
    lower = text.lower()

    if lang == "zh":
        pos, neg = _count_terms(text, ZH_POS, ZH_NEGATORS)
        npos, nneg = _count_terms(text, ZH_NEG, ZH_NEGATORS)
        neg += npos
        pos += nneg
        score = (pos - neg) / (pos + neg + 1.0)
    elif lang == "ko":
        pos, neg = _count_terms(text, KO_POS, KO_NEGATORS)
        npos, nneg = _count_terms(text, KO_NEG, KO_NEGATORS)
        neg += npos
        pos += nneg
        score = (pos - neg) / (pos + neg + 1.0)
    else:
        pos, neg = _count_terms(lower, EN_POS, EN_NEGATORS)
        npos, nneg = _count_terms(lower, EN_NEG, EN_NEGATORS)
        neg += npos
        pos += nneg
        lexicon = (pos - neg) / (pos + neg + 1.0)
        vader = _VADER.polarity_scores(text)["compound"] if _VADER else 0.0
        # Weight the finance lexicon higher than general-purpose VADER.
        score = 0.65 * lexicon + 0.35 * vader

    emoji = sum(text.count(e) for e in UP_EMOJI) - sum(text.count(e) for e in DOWN_EMOJI)
    score += 0.15 * max(-1.0, min(1.0, emoji))
    return float(max(-1.0, min(1.0, score)))


def label(score: float, neutral_band: float = 0.05) -> str:
    if score > neutral_band:
        return "positive"
    if score < -neutral_band:
        return "negative"
    return "neutral"
