import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.database import init_db  # noqa: E402
from app.ingestion.pipeline import IngestionPipeline  # noqa: E402


def main() -> None:
    init_db()
    articles_path = ROOT / "data" / "seed_articles.json"
    articles = json.loads(articles_path.read_text(encoding="utf-8"))
    pipeline = IngestionPipeline()
    stats = pipeline.ingest_once(fetcher=lambda: articles, verify_limit=len(articles), summarize=True)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
