from __future__ import annotations

import logging

from apscheduler.schedulers.background import BackgroundScheduler

from app.config import Settings, get_settings
from app.ingestion.pipeline import IngestionPipeline

logger = logging.getLogger(__name__)


def run_ingestion_job() -> None:
    pipeline = IngestionPipeline()
    try:
        stats = pipeline.ingest_once()
        logger.info("Scheduled ingestion completed: %s", stats)
    except Exception:
        logger.exception("Scheduled ingestion failed")


class IngestionScheduler:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.scheduler = BackgroundScheduler(timezone="UTC")

    def start(self) -> None:
        if not self.settings.enable_scheduler:
            logger.info("Scheduler disabled")
            return
        self.scheduler.add_job(
            run_ingestion_job,
            "interval",
            minutes=max(1, self.settings.ingest_interval_minutes),
            id="newspulse-ingest",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        if self.settings.ingest_on_startup:
            self.scheduler.add_job(run_ingestion_job, "date", id="newspulse-ingest-startup", replace_existing=True)
        self.scheduler.start()
        logger.info("Scheduler started with interval %s minutes", self.settings.ingest_interval_minutes)

    def shutdown(self) -> None:
        if self.scheduler.running:
            self.scheduler.shutdown(wait=False)
