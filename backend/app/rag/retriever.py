from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.core.embeddings import EmbeddingService, get_embedding_service
from app.db.repository import similarity_search


class Retriever:
    def __init__(self, embeddings: EmbeddingService | None = None):
        self.embeddings = embeddings or get_embedding_service()

    def retrieve(
        self,
        session: Session,
        query: str,
        top_k: int = 5,
        sector: str | None = None,
        exclude_article_id: int | None = None,
    ) -> list[dict[str, Any]]:
        query_embedding = self.embeddings.embed_text(query)
        matches = similarity_search(session, query_embedding, top_k=top_k, sector=sector, exclude_article_id=exclude_article_id)
        contexts = []
        for idx, (chunk, score) in enumerate(matches, start=1):
            article = chunk.article
            contexts.append(
                {
                    "citation": f"[{idx}]",
                    "chunk_id": chunk.id,
                    "article_id": article.id,
                    "title": article.title,
                    "url": article.url,
                    "source": article.source,
                    "published_at": article.published_at.isoformat() if article.published_at else None,
                    "sector": article.sector,
                    "score": round(score, 4),
                    "text": chunk.text,
                }
            )
        return contexts
