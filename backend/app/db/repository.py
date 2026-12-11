from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.embeddings import EmbeddingService
from app.db.database import Article, Chunk, Interaction, Profile, is_postgres


def article_exists(session: Session, url: str) -> bool:
    return session.scalar(select(func.count(Article.id)).where(Article.url == url)) > 0


def create_article(session: Session, data: dict[str, Any]) -> Article:
    article = Article(**data)
    session.add(article)
    session.flush()
    return article


def add_chunks(session: Session, article_id: int, texts: list[str], embeddings: list[list[float]], sector: str) -> list[Chunk]:
    chunks = []
    for idx, (text, embedding) in enumerate(zip(texts, embeddings)):
        chunk = Chunk(
            article_id=article_id,
            chunk_index=idx,
            text=text,
            embedding=embedding,
            sector=sector,
            token_count=len(text.split()),
        )
        session.add(chunk)
        chunks.append(chunk)
    session.flush()
    return chunks


def get_article(session: Session, article_id: int) -> Article | None:
    return session.get(Article, article_id)


def get_article_by_url(session: Session, url: str) -> Article | None:
    return session.scalar(select(Article).where(Article.url == url))


def list_articles(session: Session, sector: str | None = None, limit: int = 50, offset: int = 0) -> list[Article]:
    stmt = select(Article).order_by(Article.published_at.desc().nullslast(), Article.created_at.desc())
    if sector:
        stmt = stmt.where(Article.sector == sector)
    stmt = stmt.limit(limit).offset(offset)
    return list(session.scalars(stmt))


def recent_articles(session: Session, sector: str, days: int = 3, limit: int = 200) -> list[Article]:
    now = datetime.now(timezone.utc)
    if not is_postgres():
        now = now.replace(tzinfo=None)
    since = now - timedelta(days=days)
    stmt = (
        select(Article)
        .where(Article.sector == sector)
        .where((Article.published_at.is_(None)) | (Article.published_at >= since))
        .order_by(Article.published_at.desc().nullslast())
        .limit(limit)
    )
    return list(session.scalars(stmt))


def create_profile(session: Session, name: str, sector: str, embedding: list[float] | None = None) -> Profile:
    profile = Profile(name=name, sector=sector, embedding=embedding)
    session.add(profile)
    session.flush()
    return profile


def get_profile(session: Session, profile_id: int) -> Profile | None:
    return session.get(Profile, profile_id)


def get_profile_by_name(session: Session, name: str) -> Profile | None:
    return session.scalar(select(Profile).where(Profile.name == name))


def list_profiles(session: Session) -> list[Profile]:
    return list(session.scalars(select(Profile).order_by(Profile.created_at.desc())))


def record_interaction(session: Session, profile_id: int, article_id: int, action: str) -> Interaction:
    interaction = Interaction(profile_id=profile_id, article_id=article_id, action=action)
    session.add(interaction)
    session.flush()
    return interaction


def _chunk_filters(sector: str | None = None, exclude_article_id: int | None = None):
    stmt = select(Chunk).join(Article, Chunk.article_id == Article.id)
    if sector:
        stmt = stmt.where(Chunk.sector == sector)
    if exclude_article_id is not None:
        stmt = stmt.where(Chunk.article_id != exclude_article_id)
    return stmt


def similarity_search(
    session: Session,
    query_embedding: list[float],
    top_k: int = 5,
    sector: str | None = None,
    exclude_article_id: int | None = None,
) -> list[tuple[Chunk, float]]:
    if is_postgres():
        try:
            distance = Chunk.embedding.cosine_distance(query_embedding)  # type: ignore[attr-defined]
            stmt = (
                _chunk_filters(sector, exclude_article_id)
                .add_columns(distance.label("distance"))
                .order_by(distance)
                .limit(top_k)
            )
            rows = session.execute(stmt).all()
            return [(row[0], max(0.0, 1.0 - float(row[1]))) for row in rows]
        except Exception:
            # Fall back to Python-side scoring if pgvector operators are unavailable.
            pass

    stmt = _chunk_filters(sector, exclude_article_id)
    chunks = list(session.scalars(stmt))
    scored = [(chunk, EmbeddingService.cosine(query_embedding, chunk.embedding)) for chunk in chunks]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_k]


def chunks_for_article(session: Session, article_id: int) -> list[Chunk]:
    return list(session.scalars(select(Chunk).where(Chunk.article_id == article_id).order_by(Chunk.chunk_index)))


def average_embedding(vectors: Iterable[list[float] | None]) -> list[float] | None:
    arrs = [np.asarray(v, dtype=np.float32) for v in vectors if v is not None]
    if not arrs:
        return None
    avg = np.mean(arrs, axis=0)
    norm = np.linalg.norm(avg)
    if norm == 0:
        return None
    return (avg / norm).tolist()
