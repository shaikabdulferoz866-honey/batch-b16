from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable

from app.agents.briefing_agent import BriefingAgent
from app.agents.credibility_agent import CredibilityAgent
from app.agents.verification_agent import VerificationAgent
from app.config import Settings, get_settings
from app.core.embeddings import EmbeddingService, get_embedding_service
from app.core.sectors import classify_article
from app.core.text import chunk_text, clean_html, token_count
from app.db.database import SessionLocal
from app.db.repository import add_chunks, article_exists, create_article
from app.ingestion.sources import fetch_all_sources

logger = logging.getLogger(__name__)


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embeddings = get_embedding_service()
        self.credibility = CredibilityAgent(self.settings)
        self.verification = VerificationAgent(self.settings, self.embeddings)
        self.briefing = BriefingAgent()

    def _prepare_article(self, raw: dict[str, Any]) -> dict[str, Any] | None:
        title = clean_html(raw.get("title"))
        url = (raw.get("url") or "").strip()
        if not title or not url:
            return None
        text = clean_html(raw.get("raw_text") or raw.get("summary") or title)
        published_at = raw.get("published_at")
        if isinstance(published_at, str):
            try:
                published_at = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            except ValueError:
                published_at = None
        sector, _ = classify_article(title, clean_html(raw.get("summary")), text, self.settings)
        return {
            "title": title,
            "url": url,
            "source": raw.get("source"),
            "published_at": published_at,
            "sector": sector,
            "raw_text": text or title,
            "summary": clean_html(raw.get("summary")) or title,
        }

    def ingest_once(
        self,
        fetcher: Callable[[], list[dict[str, Any]]] | None = None,
        verify_limit: int = 50,
        summarize: bool = True,
    ) -> dict[str, int]:
        raw_articles = fetcher() if fetcher else fetch_all_sources(self.settings)
        stats = {"fetched": len(raw_articles), "inserted": 0, "skipped": 0, "verified": 0, "failed": 0}
        new_article_ids: list[int] = []

        with SessionLocal() as session:
            for raw in raw_articles:
                try:
                    data = self._prepare_article(raw)
                    if data is None or article_exists(session, data["url"]):
                        stats["skipped"] += 1
                        continue

                    article = create_article(session, data)
                    chunks = chunk_text(article.raw_text or "", self.settings.chunk_size, self.settings.chunk_overlap)
                    if not chunks:
                        chunks = [article.title]
                    embeddings = self.embeddings.embed_texts(chunks)
                    add_chunks(session, article.id, chunks, embeddings, article.sector)

                    if summarize:
                        try:
                            article.summary = self.briefing.summarize(article)
                        except Exception as exc:  # pragma: no cover
                            logger.warning("Summarization failed for %s: %s", article.url, exc)

                    credibility = self.credibility.score(session, article)
                    article.credibility_score = credibility["score"]
                    article.credibility_json = credibility
                    session.commit()
                    new_article_ids.append(article.id)
                    stats["inserted"] += 1
                except Exception as exc:  # pragma: no cover - keep ingestion resilient
                    session.rollback()
                    stats["failed"] += 1
                    logger.warning("Failed to ingest article %s: %s", raw.get("url"), exc)

        # Verification runs in a second pass so cross-article evidence is available.
        with SessionLocal() as session:
            from app.db.database import Article

            for article_id in new_article_ids[:verify_limit]:
                article = session.get(Article, article_id)
                if article is None:
                    continue
                try:
                    result = self.verification.verify(session, article)
                    article.verification_status = result["status"]
                    article.verification_json = result
                    stats["verified"] += 1
                except Exception as exc:  # pragma: no cover
                    logger.warning("Verification failed for article %s: %s", article_id, exc)
                    article.verification_status = "insufficient_evidence"
                    article.verification_json = {"status": "insufficient_evidence", "reasons": [str(exc)]}
            session.commit()

        return stats
