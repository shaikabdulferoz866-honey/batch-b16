from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.embeddings import EmbeddingService, get_embedding_service
from app.core.text import extract_keywords, split_sentences
from app.db.database import Article, Chunk
from app.db.repository import similarity_search

_CLAIM_HINTS = re.compile(
    r"\b(will|would|could|expect(?:s|ed|ation)?|predict(?:s|ed)?|announc(?:es?|ed)|launch(?:es?|ed)|unveil(?:s|ed)?|report(?:s|ed)?|say(?:s|ing)?|said|claim(?:s|ed|ing)?|held|keep(?:s|ing)?|unchanged|steady|pass(?:es|ed)?|becom(?:es?|ing)|became|laws?|rais(?:es?|ed)|fall(?:s|ing)?|fell|cut(?:s|ting)?|%|percent|billion|million|trillion|by 20\d\d)\b",
    re.I,
)
_NEGATION_RE = re.compile(r"\b(false|fake|misleading|debunked|denies|denied|contradicts?|not true|no evidence|incorrect|hoax)\b", re.I)
_NUMBER_RE = re.compile(r"(\d+%|\d+ percent|\$\d|\b\d+(?:\.\d+)?\s*(?:billion|million|trillion)\b|\b20\d\d\b|by 20\d\d)", re.I)


def _sentence_score(sentence: str) -> float:
    score = 0.0
    if _NUMBER_RE.search(sentence):
        score += 2.0
    if _CLAIM_HINTS.search(sentence):
        score += 1.5
    caps = re.findall(r"\b[A-Z][a-zA-Z]+\b", sentence)
    score += min(1.5, len(caps) * 0.25)
    if 80 <= len(sentence) <= 320:
        score += 0.5
    return score


def extract_claims(text: str, max_claims: int = 3) -> list[str]:
    sentences = split_sentences(text)
    scored = [(s, _sentence_score(s)) for s in sentences]
    scored = [item for item in scored if item[1] > 0]
    scored.sort(key=lambda item: item[1], reverse=True)
    claims = []
    seen = set()
    for sentence, score in scored:
        # Keep sentences that look like checkable claims; drop incidental context.
        if not (_NUMBER_RE.search(sentence) or _CLAIM_HINTS.search(sentence) or score >= 2.0):
            continue
        normalized = re.sub(r"\s+", " ", sentence).strip()
        if normalized and normalized.lower() not in seen:
            claims.append(normalized)
            seen.add(normalized.lower())
        if len(claims) >= max_claims:
            break
    return claims


def _chunk_evidence(chunk: Chunk, article: Article, score: float) -> dict[str, Any]:
    return {
        "article_id": article.id,
        "title": article.title,
        "url": article.url,
        "source": article.source,
        "sector": article.sector,
        "published_at": article.published_at.isoformat() if article.published_at else None,
        "score": round(score, 4),
        "snippet": chunk.text[:400],
    }


class VerificationAgent:
    def __init__(self, settings: Settings | None = None, embeddings: EmbeddingService | None = None):
        self.settings = settings or get_settings()
        self.embeddings = embeddings or get_embedding_service()

    def _claim_status(self, claim: str, evidence: list[dict[str, Any]], source_score: int) -> tuple[str, list[str], dict[str, list[dict[str, Any]]]]:
        claim_keywords = set(extract_keywords(claim, limit=15))

        def relevant(item: dict[str, Any]) -> bool:
            snippet_keywords = set(extract_keywords(item.get("snippet", ""), limit=20))
            overlap = len(claim_keywords & snippet_keywords)
            return overlap >= 2 or item["score"] >= 0.5

        supporting = [
            item
            for item in evidence
            if relevant(item) and not _NEGATION_RE.search(item["snippet"]) and item["score"] >= 0.05
        ]
        contradicting = [
            item
            for item in evidence
            if relevant(item) and _NEGATION_RE.search(item["snippet"]) and item["score"] >= 0.05
        ]
        has_number = bool(_NUMBER_RE.search(claim))
        reasons: list[str] = []

        if contradicting:
            reasons.append("Contradicting or debunking language was found in retrieved sources.")
            return "contradicted", reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}

        if len(supporting) >= 2:
            reasons.append("Multiple retrieved sources contain semantically similar supporting information.")
            return "verified", reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}

        if has_number and len(supporting) < 2:
            if len(supporting) == 1 and source_score >= 80:
                reasons.append("The numeric claim is corroborated by an independent source and the publisher has high reputation.")
                return "verified", reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}
            reasons.append("The claim contains a specific number or prediction that is not sufficiently corroborated.")
            return "needs_verification", reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}

        if len(supporting) == 1:
            reasons.append("Only one relevant supporting source was retrieved; confidence is limited.")
            status = "verified" if source_score >= 80 else "needs_verification"
            return status, reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}

        reasons.append("No sufficiently relevant supporting evidence was retrieved.")
        return "insufficient_evidence", reasons, {"supporting": supporting[:5], "contradicting": contradicting[:5]}

    def verify(self, session: Session, article: Article, max_claims: int = 3) -> dict[str, Any]:
        text = article.raw_text or article.summary or article.title
        claims = extract_claims(text, max_claims=max_claims)
        source_score = self.settings.source_score(article.source)
        claim_results = []

        if not claims:
            return {
                "status": "insufficient_evidence",
                "claims": [],
                "reasons": ["No specific factual claim could be extracted for verification."],
                "evidence_coverage": 0.0,
                "checked_at": datetime.now(timezone.utc).isoformat(),
            }

        for claim in claims:
            query_embedding = self.embeddings.embed_text(claim)
            matches = similarity_search(
                session,
                query_embedding,
                top_k=8,
                sector=article.sector,
                exclude_article_id=article.id,
            )
            evidence = []
            for chunk, score in matches:
                evidence.append(_chunk_evidence(chunk, chunk.article, score))
            status, reasons, grouped = self._claim_status(claim, evidence, source_score)
            claim_results.append(
                {
                    "claim": claim,
                    "status": status,
                    "reasons": reasons,
                    "evidence": grouped["supporting"] + grouped["contradicting"],
                    "supporting_count": len(grouped["supporting"]),
                    "contradicting_count": len(grouped["contradicting"]),
                    "important": bool(_NUMBER_RE.search(claim) or _CLAIM_HINTS.search(claim)),
                }
            )

        important_claims = [claim for claim in claim_results if claim.get("important")]
        statuses = [claim["status"] for claim in (important_claims or claim_results)]
        if "contradicted" in statuses:
            overall = "contradicted"
        elif "needs_verification" in statuses:
            overall = "needs_verification"
        elif all(status == "verified" for status in statuses):
            overall = "verified"
        elif "insufficient_evidence" in statuses:
            overall = "insufficient_evidence"
        else:
            overall = "needs_verification"

        covered = sum(1 for claim in claim_results if claim["supporting_count"] or claim["contradicting_count"])
        coverage = covered / len(claim_results) if claim_results else 0.0
        overall_reasons = []
        if overall == "verified":
            overall_reasons.append("Key claims are supported by multiple retrieved sources.")
        elif overall == "contradicted":
            overall_reasons.append("At least one key claim conflicts with retrieved evidence.")
        elif overall == "needs_verification":
            overall_reasons.append("Important claims lack sufficient independent corroboration.")
        else:
            overall_reasons.append("There is not enough retrieved evidence to verify the article confidently.")

        return {
            "status": overall,
            "claims": claim_results,
            "reasons": overall_reasons,
            "source_reputation": source_score,
            "evidence_coverage": round(coverage, 3),
            "checked_at": datetime.now(timezone.utc).isoformat(),
        }
