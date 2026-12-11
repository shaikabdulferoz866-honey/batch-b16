from __future__ import annotations

import re
from functools import lru_cache

from app.config import Settings, get_settings

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall((text or "").lower())


def _count_keyword(lowered: str, keyword: str) -> int:
    kw = keyword.lower()
    if " " in kw:
        return lowered.count(kw)
    # Match the keyword plus common plural endings without matching unrelated prefixes.
    pattern = rf"\b{re.escape(kw)}(?:s|es|ies)?\b"
    return len(re.findall(pattern, lowered))


def _score_text(lowered: str, keywords: list[str]) -> float:
    score = 0.0
    for keyword in keywords:
        count = _count_keyword(lowered, keyword)
        if not count:
            continue
        weight = 2.0 if " " in keyword.lower() else 1.0
        score += count * weight
    return score


def classify_sector(text: str, settings: Settings | None = None) -> tuple[str, dict[str, float]]:
    settings = settings or get_settings()
    lowered = (text or "").lower()
    scores: dict[str, float] = {}
    for sector, keywords in settings.sector_keywords.items():
        score = _score_text(lowered, keywords)
        if score:
            scores[sector] = score
    if not scores:
        return "general", {}
    best = max(scores.items(), key=lambda item: item[1])
    return best[0], scores


def classify_article(title: str, summary: str, body: str, settings: Settings | None = None) -> tuple[str, dict[str, float]]:
    """Classify an article with stronger weight on title and summary than body text."""
    settings = settings or get_settings()
    title_l = (title or "").lower()
    summary_l = (summary or "").lower()
    body_l = (body or "")[:1800].lower()
    scores: dict[str, float] = {}
    for sector, keywords in settings.sector_keywords.items():
        score = 3.0 * _score_text(title_l, keywords) + 2.0 * _score_text(summary_l, keywords) + _score_text(body_l, keywords)
        if score:
            scores[sector] = score
    if not scores:
        return "general", {}
    best = max(scores.items(), key=lambda item: item[1])
    return best[0], scores


def sector_description(sector: str, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    keywords = settings.sector_keywords.get(sector, [])
    if keywords:
        joined = ", ".join(keywords[:8])
        return f"Professional news and updates about {sector}: {joined}."
    return f"Professional news and updates about {sector}."


@lru_cache
def get_sector_keywords() -> dict[str, list[str]]:
    return dict(get_settings().sector_keywords)
