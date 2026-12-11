import re
from html import unescape

from bs4 import BeautifulSoup

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def clean_html(value: str | None) -> str:
    if not value:
        return ""
    text = unescape(value)
    if "<" in text and ">" in text:
        soup = BeautifulSoup(text, "lxml")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(" ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    text = clean_html(text)
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(text) if p.strip()]
    return parts or [text]


def extract_keywords(text: str, limit: int = 12) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text or "")]
    stopwords = {
        "the", "and", "for", "with", "that", "this", "from", "have", "has", "are", "was", "were", "will", "would", "could", "should", "about", "into", "over", "after", "before", "their", "they", "them", "its", "his", "her", "said", "says", "new", "news",
    }
    counts: dict[str, int] = {}
    for word in words:
        if len(word) < 3 or word in stopwords:
            continue
        counts[word] = counts.get(word, 0) + 1
    return [word for word, _ in sorted(counts.items(), key=lambda item: item[1], reverse=True)[:limit]]


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    text = clean_html(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + int(chunk_size * 0.7), end)
            if boundary != -1:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def token_count(text: str) -> int:
    return len(_WORD_RE.findall(text or ""))
