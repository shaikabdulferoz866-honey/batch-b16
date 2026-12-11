from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.answer_agent import AnswerAgent
from app.agents.briefing_agent import BriefingAgent
from app.agents.verification_agent import VerificationAgent
from app.config import Settings, get_settings
from app.core.embeddings import EmbeddingService, get_embedding_service
from app.core.sectors import sector_description
from app.rag.generator import groundedness_score
from app.db.database import Article, Profile
from app.db.repository import (
    average_embedding,
    chunks_for_article,
    create_profile,
    get_article,
    get_profile,
    get_profile_by_name,
    list_profiles,
    record_interaction,
)

BASE_DIR = Path(__file__).resolve().parents[2]
EVAL_PATH = BASE_DIR / "data" / "eval_queries.json"


class NewsPulseService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.embeddings = get_embedding_service()
        self.answer_agent = AnswerAgent(self.settings)
        self.verification_agent = VerificationAgent(self.settings, self.embeddings)
        self.briefing_agent = BriefingAgent()

    # Profiles -------------------------------------------------------------
    def create_or_get_profile(self, session: Session, name: str, sector: str) -> Profile:
        existing = get_profile_by_name(session, name)
        if existing:
            return existing
        embedding = self.embeddings.embed_text(sector_description(sector, self.settings))
        return create_profile(session, name=name, sector=sector, embedding=embedding)

    def list_profiles(self, session: Session) -> list[Profile]:
        return list_profiles(session)

    # Feed ------------------------------------------------------------------
    def _article_relevance(self, profile: Profile, article: Article, session: Session) -> float:
        if profile.embedding is None:
            return 0.0
        chunk_embeddings = [chunk.embedding for chunk in chunks_for_article(session, article.id)]
        article_embedding = average_embedding(chunk_embeddings)
        if article_embedding is None:
            return 0.0
        return EmbeddingService.cosine(profile.embedding, article_embedding)

    def get_feed(self, session: Session, profile_id: int, limit: int = 10) -> dict[str, Any]:
        profile = get_profile(session, profile_id)
        if profile is None:
            raise ValueError("Profile not found")
        stmt = (
            select(Article)
            .where(Article.sector == profile.sector)
            .order_by(Article.published_at.desc().nullslast(), Article.created_at.desc())
            .limit(max(limit * 4, 40))
        )
        candidates = list(session.scalars(stmt))
        scored = []
        for article in candidates:
            relevance = self._article_relevance(profile, article, session)
            credibility = float(article.credibility_score or 0.0) / 100.0
            recency = 0.0
            if article.published_at:
                published = article.published_at
                if published.tzinfo is None:
                    published = published.replace(tzinfo=timezone.utc)
                age_days = max(0.0, (datetime.now(timezone.utc) - published).days)
                recency = 1.0 / (1.0 + age_days / 7.0)
            score = 0.55 * relevance + 0.30 * credibility + 0.15 * recency
            scored.append((score, article))
        scored.sort(key=lambda item: item[0], reverse=True)
        articles = [self.briefing_agent.format_article(article) for _, article in scored[:limit]]
        return {"profile": {"id": profile.id, "name": profile.name, "sector": profile.sector}, "articles": articles}

    # RAG -------------------------------------------------------------------
    def ask(
        self,
        session: Session,
        question: str,
        profile_id: int | None = None,
        sector: str | None = None,
        top_k: int | None = None,
    ) -> dict[str, Any]:
        if profile_id:
            profile = get_profile(session, profile_id)
            if profile is None:
                raise ValueError("Profile not found")
            sector = profile.sector
        result = self.answer_agent.answer(session, question, top_k=top_k, sector=sector)
        result["profile_id"] = profile_id
        return result

    # Articles --------------------------------------------------------------
    def article_detail(self, session: Session, article_id: int) -> dict[str, Any] | None:
        article = get_article(session, article_id)
        if article is None:
            return None
        detail = self.briefing_agent.format_article(article)
        detail["raw_text"] = article.raw_text
        detail["chunk_count"] = len(chunks_for_article(session, article.id))
        return detail

    def verify_article(self, session: Session, article_id: int) -> dict[str, Any] | None:
        article = get_article(session, article_id)
        if article is None:
            return None
        result = self.verification_agent.verify(session, article)
        article.verification_status = result["status"]
        article.verification_json = result
        session.commit()
        return result

    # Feedback --------------------------------------------------------------
    def feedback(self, session: Session, profile_id: int, article_id: int, action: str) -> dict[str, Any]:
        profile = get_profile(session, profile_id)
        article = get_article(session, article_id)
        if profile is None or article is None:
            raise ValueError("Profile or article not found")
        record_interaction(session, profile_id, article_id, action)
        self._refine_profile(session, profile, article, action)
        session.commit()
        return {"profile_id": profile.id, "article_id": article.id, "action": action}

    def _refine_profile(self, session: Session, profile: Profile, article: Article, action: str) -> None:
        chunk_embeddings = [chunk.embedding for chunk in chunks_for_article(session, article.id)]
        target = average_embedding(chunk_embeddings)
        if target is None or profile.embedding is None:
            return
        alpha = 0.12
        current = np.asarray(profile.embedding, dtype=np.float32)
        target_arr = np.asarray(target, dtype=np.float32)
        if action in {"save", "click", "helpful"}:
            updated = (1 - alpha) * current + alpha * target_arr
        elif action in {"dismiss", "not_helpful"}:
            updated = current - (alpha * 0.5) * target_arr
        else:
            return
        norm = np.linalg.norm(updated)
        if norm > 0:
            profile.embedding = (updated / norm).tolist()
            profile.updated_at = datetime.now(timezone.utc)

    # Evaluation ------------------------------------------------------------
    def run_evaluation(self, session: Session) -> dict[str, Any]:
        if not EVAL_PATH.exists():
            return {"status": "missing_eval_file", "path": str(EVAL_PATH)}
        eval_data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
        queries = eval_data.get("queries", [])
        precisions = []
        groundedness = []
        latencies = []
        verification_matches = []
        verification_total = 0

        answer_agent = AnswerAgent(self.settings)
        retriever = answer_agent.retriever
        for item in queries:
            question = item["query"]
            sector = item.get("sector")
            expected_ids = set(item.get("relevant_article_ids", []))
            start = datetime.now(timezone.utc)
            contexts = retriever.retrieve(session, question, top_k=self.settings.top_k, sector=sector)
            latency_ms = (datetime.now(timezone.utc) - start).total_seconds() * 1000
            latencies.append(latency_ms)
            retrieved_ids = {ctx["article_id"] for ctx in contexts}
            expected_keywords = [kw.lower() for kw in item.get("relevant_keywords", [])]
            relevant_count = 0
            if expected_ids:
                relevant_count = len(expected_ids & retrieved_ids)
            elif expected_keywords:
                relevant_count = sum(
                    1
                    for ctx in contexts
                    if any(kw in f"{ctx['title']} {ctx['text']}".lower() for kw in expected_keywords)
                )
            if expected_ids or expected_keywords:
                precisions.append(relevant_count / max(1, len(contexts)))
            answer = answer_agent.generator.answer(question, contexts)
            groundedness.append(groundedness_score(answer, contexts))

            expected_status = item.get("expected_verification_status")
            article_id = item.get("verification_article_id")
            verification_title = item.get("verification_title")
            article = None
            if article_id:
                article = get_article(session, int(article_id))
            elif verification_title:
                stmt = select(Article).where(Article.title.ilike(f"%{verification_title}%")).limit(1)
                article = session.scalar(stmt)
            if expected_status and article is not None:
                verification_total += 1
                verification_matches.append(1 if article.verification_status == expected_status else 0)

        return {
            "queries": len(queries),
            "retrieval_precision": round(float(np.mean(precisions)), 3) if precisions else None,
            "groundedness_rate": round(float(np.mean(groundedness)), 3) if groundedness else None,
            "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else None,
            "verification_consistency": round(float(np.mean(verification_matches)), 3) if verification_matches else None,
            "verification_cases": verification_total,
        }
