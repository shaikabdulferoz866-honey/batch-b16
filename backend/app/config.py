from functools import lru_cache
import re
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SECTORS = [
    "technology",
    "business",
    "science",
    "health",
    "politics",
    "sports",
    "entertainment",
    "environment",
    "education",
    "general",
]

DEFAULT_SECTOR_KEYWORDS: dict[str, list[str]] = {
    "technology": ["ai", "artificial intelligence", "software", "coding", "debugging", "assistant", "chip", "semiconductor", "cybersecurity", "startup", "cloud", "robot", "machine learning", "app", "digital", "tech", "benchmark", "algorithm", "dataset"],
    "business": ["market", "markets", "stocks", "economy", "inflation", "earnings", "revenue", "merger", "acquisition", "bank", "banks", "trade", "gdp", "investment", "company", "quarter", "funding"],
    "science": ["research", "study", "studies", "scientists", "experiment", "physics", "chemistry", "biology", "space", "nasa", "journal", "peer-reviewed", "protein", "folding", "neural", "benchmark", "model", "algorithm", "dataset", "casp"],
    "health": ["health", "medical", "doctor", "doctors", "disease", "vaccine", "patient", "patients", "hospital", "clinical", "mental health", "nutrition", "public health", "trial", "trials", "drug", "drugs", "migraine", "headache", "symptom", "treatment", "therapy"],
    "politics": ["government", "president", "election", "policy", "policies", "parliament", "parliamentary", "minister", "law", "laws", "court", "congress", "senate", "vote", "bill", "legislation", "climate bill"],
    "sports": ["match", "matches", "team", "teams", "player", "players", "league", "championship", "goal", "goals", "score", "olympic", "football", "cricket", "basketball", "tennis", "final", "tournament", "win", "won"],
    "entertainment": ["movie", "movies", "film", "films", "music", "celebrity", "celebrities", "actor", "actress", "box office", "album", "series", "season", "streaming", "award", "awards", "netflix", "showrunner", "renewed", "renewal", "sitcom", "drama"],
    "environment": ["climate", "carbon", "emissions", "renewable", "solar", "wind", "pollution", "biodiversity", "weather", "flood", "wildfire", "capacity", "installation", "clean energy"],
    "education": ["school", "schools", "university", "universities", "student", "students", "teacher", "teachers", "exam", "curriculum", "college", "education", "enrollment", "course", "courses", "campus", "scholarship", "degree"],
}

DEFAULT_RSS_FEEDS = [
    "https://feeds.bbci.co.uk/news/rss.xml",
    "https://feeds.arstechnica.com/arstechnica/index",
    "https://www.sciencedaily.com/rss/all.xml",
    "https://phys.org/rss-feed/",
    "https://rss.nytimes.com/services/xml/rss/nyt/HomePage.xml",
]

DEFAULT_SOURCE_REPUTATION: dict[str, int] = {
    "reuters.com": 92,
    "apnews.com": 90,
    "bbc.co.uk": 88,
    "bbc.com": 88,
    "nytimes.com": 86,
    "theguardian.com": 84,
    "arxiv.org": 82,
    "nature.com": 88,
    "sciencedaily.com": 76,
    "phys.org": 74,
    "techcrunch.com": 72,
    "arstechnica.com": 74,
    "theverge.com": 70,
    "wired.com": 72,
    "default": 55,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite:///./data/newspulse.db"

    embedding_provider: str = "auto"  # auto | sentence | fastembed | hash
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-V2"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    top_k: int = 5
    chunk_size: int = 1200
    chunk_overlap: int = 200

    llm_provider: str = "auto"  # auto | openai | gemini | mock
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 60

    gemini_api_key: str | None = None
    gemini_api_keys: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta"

    newsapi_key: str | None = None
    newsapi_endpoint: str = "https://newsapi.org/v2/everything"
    newsapi_page_size: int = 20
    arxiv_max_results: int = 10
    rss_feeds: list[str] = Field(default_factory=lambda: DEFAULT_RSS_FEEDS)

    ingest_interval_minutes: int = 60
    ingest_on_startup: bool = False
    enable_scheduler: bool = True
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"

    sectors: list[str] = Field(default_factory=lambda: DEFAULT_SECTORS)
    sector_keywords: dict[str, list[str]] = Field(default_factory=lambda: DEFAULT_SECTOR_KEYWORDS)
    source_reputation: dict[str, int] = Field(default_factory=lambda: DEFAULT_SOURCE_REPUTATION)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def gemini_key_list(self) -> list[str]:
        keys: list[str] = []
        if self.gemini_api_key:
            keys.append(self.gemini_api_key.strip())
        for key in (self.gemini_api_keys or "").split(","):
            key = key.strip()
            if key and key not in keys:
                keys.append(key)
        return keys

    @property
    def resolved_llm_provider(self) -> str:
        provider = (self.llm_provider or "auto").lower()
        if provider in {"openai", "gemini", "mock"}:
            return provider
        if self.gemini_key_list:
            return "gemini"
        if self.llm_api_key or self.llm_base_url:
            return "openai"
        return "mock"

    @property
    def llm_enabled(self) -> bool:
        return self.resolved_llm_provider in {"openai", "gemini"}

    def source_score(self, source: str | None) -> int:
        if not source:
            return int(self.source_reputation.get("default", 55))
        source_l = source.lower()
        for key, score in self.source_reputation.items():
            if key == "default":
                continue
            stem = key.split(".")[0]
            if key in source_l or re.search(rf"\b{re.escape(stem)}\b", source_l):
                return int(score)
        return int(self.source_reputation.get("default", 55))


@lru_cache
def get_settings() -> Settings:
    return Settings()
