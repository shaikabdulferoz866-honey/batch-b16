from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.api.schemas import AskRequest, FeedbackRequest, IngestRequest, ProfileCreate
from app.config import get_settings
from app.db.database import get_db
from app.ingestion.pipeline import IngestionPipeline
from app.services import NewsPulseService

router = APIRouter()
service = NewsPulseService()
pipeline = IngestionPipeline()
settings = get_settings()


@router.get("/health")
def health():
    return {"status": "ok", "service": "NewsPulse"}


@router.get("/sectors")
def sectors():
    return {"sectors": settings.sectors}


@router.post("/profiles")
def create_profile(payload: ProfileCreate, session: Session = Depends(get_db)):
    profile = service.create_or_get_profile(session, payload.name, payload.sector)
    session.commit()
    return {"id": profile.id, "name": profile.name, "sector": profile.sector}


@router.get("/profiles")
def profiles(session: Session = Depends(get_db)):
    return {
        "profiles": [
            {"id": p.id, "name": p.name, "sector": p.sector, "updated_at": p.updated_at.isoformat() if p.updated_at else None}
            for p in service.list_profiles(session)
        ]
    }


@router.get("/feed")
def feed(profile_id: int = Query(...), limit: int = Query(default=10, ge=1, le=50), session: Session = Depends(get_db)):
    try:
        return service.get_feed(session, profile_id, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/ask")
def ask(payload: AskRequest, session: Session = Depends(get_db)):
    try:
        return service.ask(session, payload.question, profile_id=payload.profile_id, sector=payload.sector, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/articles")
def articles(sector: str | None = None, limit: int = Query(default=50, ge=1, le=200), session: Session = Depends(get_db)):
    from app.db.repository import list_articles

    return {"articles": [service.briefing_agent.format_article(a) for a in list_articles(session, sector=sector, limit=limit)]}


@router.get("/articles/{article_id}")
def article(article_id: int, session: Session = Depends(get_db)):
    detail = service.article_detail(session, article_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return detail


@router.post("/articles/{article_id}/verify")
def verify_article(article_id: int, session: Session = Depends(get_db)):
    result = service.verify_article(session, article_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Article not found")
    return result


@router.post("/feedback")
def feedback(payload: FeedbackRequest, session: Session = Depends(get_db)):
    try:
        return service.feedback(session, payload.profile_id, payload.article_id, payload.action)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/ingest")
def ingest(payload: IngestRequest | None = None):
    payload = payload or IngestRequest()
    return pipeline.ingest_once(verify_limit=payload.verify_limit, summarize=payload.summarize)


@router.post("/evaluation/run")
def evaluation(session: Session = Depends(get_db)):
    return service.run_evaluation(session)
