from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.db.database import Article
from app.rag.generator import AnswerGenerator


class BriefingAgent:
    def __init__(self):
        self.generator = AnswerGenerator()

    def summarize(self, article: Article) -> str:
        return self.generator.summarize_article(article)

    def format_article(self, article: Article) -> dict[str, Any]:
        return {
            "id": article.id,
            "title": article.title,
            "url": article.url,
            "source": article.source,
            "published_at": article.published_at.isoformat() if article.published_at else None,
            "sector": article.sector,
            "summary": article.summary,
            "credibility_score": article.credibility_score,
            "credibility": article.credibility_json,
            "verification_status": article.verification_status,
            "verification": article.verification_json,
        }
