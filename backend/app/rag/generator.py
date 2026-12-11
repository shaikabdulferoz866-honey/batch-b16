from __future__ import annotations

import re
from typing import Any

from app.core.llm import LLMClient, get_llm_client
from app.core.text import extract_keywords, split_sentences
from app.db.database import Article


class AnswerGenerator:
    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or get_llm_client()

    def _context_block(self, contexts: list[dict[str, Any]]) -> str:
        blocks = []
        for item in contexts:
            blocks.append(f"{item['citation']} {item['title']} ({item['source']})\n{item['text']}")
        return "\n\n".join(blocks)

    def answer(self, question: str, contexts: list[dict[str, Any]]) -> str:
        if not contexts:
            return "I could not find relevant stored articles to answer that question."
        if self.llm.enabled:
            prompt = (
                "Answer the user's question using only the provided sources. "
                "Cite every factual claim with the source marker like [1]. "
                "If the sources do not contain enough evidence, say so clearly.\n\n"
                f"Question: {question}\n\nSources:\n{self._context_block(contexts)}"
            )
            response = self.llm.chat(
                [
                    {"role": "system", "content": "You are NewsPulse, a precise news intelligence assistant. Be concise and evidence-grounded."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=700,
            )
            if response:
                return response
        return self._extractive_answer(question, contexts)

    def plain_answer(self, question: str) -> str | None:
        if not self.llm.enabled:
            return None
        return self.llm.chat(
            [
                {"role": "system", "content": "Answer concisely without external sources."},
                {"role": "user", "content": question},
            ],
            temperature=0.3,
            max_tokens=400,
        )

    def summarize_article(self, article: Article) -> str:
        text = article.raw_text or article.summary or article.title
        if self.llm.enabled:
            response = self.llm.chat(
                [
                    {"role": "system", "content": "Summarize news articles in 2-3 concise sentences for a busy professional."},
                    {"role": "user", "content": f"Title: {article.title}\n\nArticle:\n{text[:6000]}"},
                ],
                temperature=0.2,
                max_tokens=180,
            )
            if response:
                return response
        sentences = split_sentences(text)
        summary = " ".join(sentences[:2]).strip()
        return summary or article.title

    def _extractive_answer(self, question: str, contexts: list[dict[str, Any]]) -> str:
        keywords = set(extract_keywords(question, limit=10))
        best_sentences: list[tuple[float, str, str]] = []
        for item in contexts[:5]:
            for sentence in split_sentences(item["text"])[:8]:
                sent_keywords = set(extract_keywords(sentence, limit=12))
                overlap = len(keywords & sent_keywords)
                score = overlap + item["score"] * 2
                if score > 0:
                    best_sentences.append((score, sentence.strip(), item["citation"]))
        best_sentences.sort(key=lambda x: x[0], reverse=True)
        if not best_sentences:
            snippets = [f"{item['citation']} {item['title']}: {item['text'][:220]}" for item in contexts[:3]]
            return "Based on the retrieved sources:\n" + "\n".join(snippets)
        picked = []
        used_citations = set()
        for _, sentence, citation in best_sentences[:4]:
            picked.append(f"{sentence} {citation}")
            used_citations.add(citation)
        return "Based on the retrieved sources: " + " ".join(picked)


def groundedness_score(answer: str, contexts: list[dict[str, Any]]) -> float:
    if not answer:
        return 0.0
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()]
    if not sentences:
        return 0.0
    citation_markers = {item["citation"] for item in contexts}
    grounded = 0
    context_keywords = set()
    for item in contexts:
        context_keywords.update(extract_keywords(item["text"], limit=30))
    for sentence in sentences:
        if any(marker in sentence for marker in citation_markers):
            grounded += 1
            continue
        sent_keywords = set(extract_keywords(sentence, limit=12))
        if context_keywords and len(sent_keywords & context_keywords) / max(1, len(sent_keywords)) > 0.25:
            grounded += 1
    return round(grounded / len(sentences), 3)
