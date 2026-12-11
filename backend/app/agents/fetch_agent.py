from __future__ import annotations

from typing import Any, Callable

from app.config import Settings, get_settings
from app.ingestion.sources import fetch_all_sources, fetch_arxiv, fetch_newsapi, fetch_rss


class FetchAgent:
    """Coordinates scheduled pulls from RSS, NewsAPI, and arXiv sources."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    def fetch_all(self) -> list[dict[str, Any]]:
        return fetch_all_sources(self.settings)

    def fetch_rss(self) -> list[dict[str, Any]]:
        return fetch_rss(self.settings)

    def fetch_newsapi(self) -> list[dict[str, Any]]:
        return fetch_newsapi(self.settings)

    def fetch_arxiv(self) -> list[dict[str, Any]]:
        return fetch_arxiv(self.settings)

    def fetcher(self) -> Callable[[], list[dict[str, Any]]]:
        return self.fetch_all
