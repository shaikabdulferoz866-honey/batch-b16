from __future__ import annotations

import time
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.rag.generator import AnswerGenerator, groundedness_score
from app.rag.retriever import Retriever


class AnswerAgent:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.retriever = Retriever()
        self.generator = AnswerGenerator()

    def answer(
        self,
        session: Session,
        question: str,
        top_k: int | None = None,
        sector: str | None = None,
        exclude_article_id: int | None = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()
        contexts = self.retriever.retrieve(
            session,
            question,
            top_k=top_k or self.settings.top_k,
            sector=sector,
            exclude_article_id=exclude_article_id,
        )
        answer = self.generator.answer(question, contexts)
        plain = self.generator.plain_answer(question)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "question": question,
            "answer": answer,
            "plain_answer": plain,
            "citations": [
                {
                    "citation": item["citation"],
                    "article_id": item["article_id"],
                    "title": item["title"],
                    "url": item["url"],
                    "source": item["source"],
                    "published_at": item["published_at"],
                    "score": item["score"],
                }
                for item in contexts
            ],
            "groundedness": groundedness_score(answer, contexts),
            "retrieved_count": len(contexts),
            "latency_ms": latency_ms,
            "sector": sector,
        }
