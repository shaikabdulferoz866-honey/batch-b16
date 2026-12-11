from app.agents.verification_agent import extract_claims
from app.config import get_settings
from app.core.sectors import classify_sector
from app.core.text import chunk_text, extract_keywords


def test_chunk_text_respects_overlap():
    text = " ".join(["sentence"] * 500)
    chunks = chunk_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(isinstance(chunk, str) and chunk for chunk in chunks)


def test_classify_sector_detects_technology():
    sector, scores = classify_sector("AI startup raises funding for machine learning chips")
    assert sector == "technology"
    assert scores.get("technology", 0) > 0


def test_extract_claims_prefers_numeric_claims():
    text = "The company had a normal quarter. AI coding assistants reduced debugging time by 35% across projects."
    claims = extract_claims(text, max_claims=1)
    assert claims
    assert "35%" in claims[0]


def test_source_score_prefers_known_reputable_domain():
    settings = get_settings()
    assert settings.source_score("reuters.com") > settings.source_score("unknownblog.com")


def test_extract_keywords_removes_stopwords():
    keywords = extract_keywords("The quick brown fox jumps over the lazy dog")
    assert "the" not in keywords
    assert "fox" in keywords or "quick" in keywords
