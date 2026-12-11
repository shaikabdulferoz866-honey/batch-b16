import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.db.database import SessionLocal, init_db  # noqa: E402
from app.services import NewsPulseService  # noqa: E402


def main() -> None:
    init_db()
    service = NewsPulseService()
    with SessionLocal() as session:
        metrics = service.run_evaluation(session)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
