import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.database import SessionLocal, init_db  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402


def main() -> None:
    init_db()
    pipeline = IngestionPipeline()
    stats = pipeline.ingest_once()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
