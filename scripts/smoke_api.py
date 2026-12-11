import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.db.database import init_db  # noqa: E402
from app.main import app  # noqa: E402


def main() -> None:
    init_db()
    client = TestClient(app)
    profile = client.post("/api/profiles", json={"name": "Demo", "sector": "technology"}).json()
    feed = client.get("/api/feed", params={"profile_id": profile["id"], "limit": 5}).json()
    assert feed["articles"], "feed is empty"
    ask = client.post(
        "/api/ask",
        json={"question": "How much did AI coding assistants reduce debugging time?", "profile_id": profile["id"], "top_k": 5},
    ).json()
    assert ask["answer"], "answer is empty"
    article_id = feed["articles"][0]["id"]
    verify = client.post(f"/api/articles/{article_id}/verify").json()
    eval_result = client.post("/api/evaluation/run").json()
    print(json.dumps({"profile": profile, "feed_count": len(feed["articles"]), "ask": ask, "verify_status": verify.get("status"), "evaluation": eval_result}, indent=2))


if __name__ == "__main__":
    main()
