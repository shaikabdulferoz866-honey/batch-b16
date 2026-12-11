from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.text import extract_keywords
from app.db.database import Article
from app.db.repository import recent_articles


def _keyword_set(text: str, limit: int = 20) -> set[str]:
    return set(extract_keywords(text, limit=limit))


def _title_similarity(a: str, b: str) -> float:
    a_words = _keyword_set(a, limit=30)
    b_words = _keyword_set(b, limit=30)
    if not a_words or not b_words:
        return 0.0
    intersection = len(a_words & b_words)
    union = len(a_words | b_words)
    jaccard = intersection / union if union else 0.0
    containment = intersection / min(len(a_words), len(b_words))
    return max(jaccard, containment * 0.8)


class CredibilityAgent:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def corroboration_count(self, session: Session, article: Article, days: int = 3) -> tuple[int, list[dict[str, Any]]]:
        others = recent_articles(session, article.sector, days=days, limit=300)
        matches = []
        seen_sources = set()
        for other in others:
            if other.id == article.id or not other.url:
                continue
            similarity = _title_similarity(article.title, other.title)
            if similarity >= 0.18:
                source_key = (other.source or "").lower()
                if source_key and source_key not in seen_sources:
                    seen_sources.add(source_key)
                matches.append(
                    {
                        "article_id": other.id,
                        "title": other.title,
                        "url": other.url,
                        "source": other.source,
                        "similarity": round(similarity, 3),
                    }
                )
        return len(seen_sources), matches[:10]

    def score(self, session: Session, article: Article) -> dict[str, Any]:
        source_score = self.settings.source_score(article.source)
        corroboration_count, matches = self.corroboration_count(session, article)
        corroboration_score = min(100.0, corroboration_count * 30.0)
        score = round(0.65 * source_score + 0.35 * corroboration_score, 1)
        reasons = []
        if source_score >= 80:
            reasons.append("Publisher has a high reputation score.")
        elif source_score >= 60:
            reasons.append("Publisher has a moderate reputation score.")
        else:
            reasons.append("Publisher has a low or unknown reputation score.")
        if corroboration_count >= 2:
            reasons.append(f"Claim/topic is corroborated by {corroboration_count} independent sources.")
        elif corroboration_count == 1:
            reasons.append("Limited corroboration from one additional source.")
        else:
            reasons.append("No strong cross-source corroboration was found in the recent window.")
        return {
            "score": score,
            "source_reputation": source_score,
            "corroboration_count": corroboration_count,
            "corroboration_matches": matches,
            "reasons": reasons,
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
