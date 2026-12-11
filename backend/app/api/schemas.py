from typing import Literal

from pydantic import BaseModel, Field


class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    sector: str = Field(min_length=1, max_length=64)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    profile_id: int | None = None
    sector: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


class FeedbackRequest(BaseModel):
    profile_id: int
    article_id: int
    action: Literal["save", "dismiss", "click", "helpful", "not_helpful"]


class IngestRequest(BaseModel):
    verify_limit: int = Field(default=50, ge=0, le=500)
    summarize: bool = True
