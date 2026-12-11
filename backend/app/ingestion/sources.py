from __future__ import annotations

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlparse

import feedparser
import requests

from app.config import Settings, get_settings
from app.core.text import clean_html

logger = logging.getLogger(__name__)


def _source_from_url(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return "unknown"


def _parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except Exception:
            return None
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            try:
                return parsedate_to_datetime(value)
            except Exception:
                return None
    if hasattr(value, "tm_year"):
        try:
            return datetime(*value[:6], tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def _entry_text(entry: Any) -> str:
    parts = []
    summary = getattr(entry, "summary", "") or ""
    if summary:
        parts.append(clean_html(summary))
    content = getattr(entry, "content", None)
    if content:
        for item in content:
            parts.append(clean_html(item.get("value", "")))
    return "\n".join(p for p in parts if p).strip()


def normalize_article(
    *,
    title: str,
    url: str,
    source: str | None = None,
    published_at: datetime | None = None,
    raw_text: str = "",
    summary: str = "",
) -> dict[str, Any] | None:
    title = clean_html(title)
    url = (url or "").strip()
    if not title or not url:
        return None
    text = clean_html(raw_text or summary)
    return {
        "title": title,
        "url": url,
        "source": source or _source_from_url(url),
        "published_at": published_at,
        "raw_text": text or title,
        "summary": clean_html(summary) or title,
    }


def fetch_rss(settings: Settings) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    for feed_url in settings.rss_feeds:
        try:
            parsed = feedparser.parse(feed_url)
            feed_title = getattr(parsed.feed, "title", None) or _source_from_url(feed_url)
            for entry in parsed.entries[:10]:
                link = getattr(entry, "link", "") or ""
                title = getattr(entry, "title", "") or ""
                published = _parse_dt(getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None))
                raw_text = _entry_text(entry)
                article = normalize_article(
                    title=title,
                    url=link,
                    source=feed_title,
                    published_at=published,
                    raw_text=raw_text,
                    summary=getattr(entry, "summary", "") or "",
                )
                if article:
                    articles.append(article)
        except Exception as exc:  # pragma: no cover - network dependent
            logger.warning("RSS fetch failed for %s: %s", feed_url, exc)
    return articles


def fetch_newsapi(settings: Settings) -> list[dict[str, Any]]:
    if not settings.newsapi_key:
        return []
    articles: list[dict[str, Any]] = []
    params = {
        "q": "technology OR artificial intelligence OR business OR economy OR science OR health",
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": settings.newsapi_page_size,
        "apiKey": settings.newsapi_key,
    }
    try:
        response = requests.get(settings.newsapi_endpoint, params=params, timeout=20)
        response.raise_for_status()
        payload = response.json()
        for item in payload.get("articles", []):
            article = normalize_article(
                title=item.get("title", ""),
                url=item.get("url", ""),
                source=(item.get("source") or {}).get("name"),
                published_at=_parse_dt(item.get("publishedAt")),
                raw_text=item.get("description", "") or item.get("content", "") or "",
                summary=item.get("description", "") or "",
            )
            if article:
                articles.append(article)
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("NewsAPI fetch failed: %s", exc)
    return articles


def fetch_arxiv(settings: Settings) -> list[dict[str, Any]]:
    query = "cat:cs.AI+OR+cat:cs.LG+OR+cat:cs.CL+OR+cat:cs.DB+OR+cat:econ.GN+OR+cat:q-bio.BM+OR+cat:physics.soc-ph"
    url = (
        "https://export.arxiv.org/api/query"
        f"?search_query={query}&start=0&max_results={settings.arxiv_max_results}"
        "&sortBy=submittedDate&sortOrder=descending"
    )
    articles: list[dict[str, Any]] = []
    try:
        response = requests.get(url, timeout=30, headers={"User-Agent": "NewsPulse/1.0"})
        response.raise_for_status()
        parsed = feedparser.parse(response.text)
        for entry in parsed.entries:
            link = ""
            for link_item in getattr(entry, "links", []):
                if link_item.get("rel") == "alternate":
                    link = link_item.get("href", "")
                    break
            if not link:
                link = getattr(entry, "id", "")
            authors = getattr(entry, "authors", [])
            author_names = ", ".join(getattr(a, "name", "") for a in authors[:3])
            title = getattr(entry, "title", "") or ""
            summary = getattr(entry, "summary", "") or ""
            published = _parse_dt(getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None))
            article = normalize_article(
                title=title,
                url=link,
                source="arXiv",
                published_at=published,
                raw_text=f"Authors: {author_names}\n{summary}",
                summary=summary,
            )
            if article:
                articles.append(article)
    except Exception as exc:  # pragma: no cover - network dependent
        logger.warning("arXiv fetch failed: %s", exc)
    return articles


def fetch_all_sources(settings: Settings | None = None) -> list[dict[str, Any]]:
    settings = settings or get_settings()
    articles = fetch_rss(settings) + fetch_newsapi(settings) + fetch_arxiv(settings)
    # De-duplicate by URL while preserving order.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for article in articles:
        url = article["url"]
        if url in seen:
            continue
        seen.add(url)
        unique.append(article)
    return unique
