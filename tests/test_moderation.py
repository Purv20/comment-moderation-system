from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import main as app_main
from app.llm import ModerationError, ModerationResult
from app.models import Base, Comment, Decision, Post, User, make_engine


@pytest.fixture()
def client(tmp_path: Path):
    """Create a TestClient backed by an isolated temporary SQLite database."""
    db_file = tmp_path / "test_moderation.db"
    test_engine = make_engine(f"sqlite:///{db_file}")
    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=test_engine)

    with TestSessionLocal() as db:
        app_main.seed_demo_data(db)

    def override_get_db():
        db = TestSessionLocal()
        try:
            yield db
        finally:
            db.close()

    original_session_local = app_main.SessionLocal
    app_main.SessionLocal = TestSessionLocal
    app_main.app.dependency_overrides[app_main.get_db] = override_get_db

    with TestClient(app_main.app) as test_client:
        yield test_client, TestSessionLocal

    app_main.app.dependency_overrides.clear()
    app_main.SessionLocal = original_session_local
    test_engine.dispose()


def test_rate_limit_rejects_sixth_comment_in_a_minute(client):
    test_client, _ = client
    with patch("app.main.moderate") as mock_moderate:
        mock_moderate.return_value = ModerationResult(
            category="safe", action="allow", reason="Looks good."
        )
        for i in range(5):
            resp = test_client.post(
                "/comments",
                json={"post_id": 1, "author_id": 1, "body": f"Unique movie take #{i}"},
            )
            assert resp.status_code == 201

        sixth = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Sixth comment in one minute"},
        )
        assert sixth.status_code == 429
        assert "Rate limit exceeded" in sixth.json()["detail"]


def test_third_duplicate_comment_is_blocked(client):
    test_client, _ = client
    with patch("app.main.moderate") as mock_moderate:
        mock_moderate.return_value = ModerationResult(
            category="safe", action="allow", reason="Looks good."
        )
        r1 = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Great cinematography!"},
        )
        r2 = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 2, "body": "  great   CINEMATOGRAPHY! "},
        )
        r3 = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 3, "body": "great cinematography!"},
        )

        assert r1.status_code == 201
        assert r2.status_code == 201
        assert r3.status_code == 201
        assert r3.json()["status"] == "blocked"
        assert "Duplicate comment blocked" in r3.json()["latest_reason"]


def test_blocklisted_domain_is_blocked(client):
    test_client, _ = client
    with patch("app.main.moderate") as mock_moderate:
        resp = test_client.post(
            "/comments",
            json={
                "post_id": 1,
                "author_id": 1,
                "body": "Watch it free at https://bit.ly/free-movie-123",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "blocked"
        assert "bit.ly" in data["latest_reason"]
        mock_moderate.assert_not_called()


def test_llm_failure_routes_to_review_never_auto_approves(client):
    test_client, TestSessionLocal = client
    with patch("app.main.moderate", side_effect=ModerationError("API timeout")):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Solid acting throughout."},
        )
        assert resp.status_code == 201
        comment_id = resp.json()["id"]

    with TestSessionLocal() as db:
        comment = db.get(Comment, comment_id)
        assert comment.status == "review"
        assert len(comment.decisions) == 2
        assert comment.decisions[0].stage == "rules"
        assert comment.decisions[1].stage == "llm"
        assert comment.decisions[1].category == "llm_error"
        assert comment.decisions[1].action == "review"


def test_pending_visibility_only_to_author(client):
    test_client, TestSessionLocal = client
    with TestSessionLocal() as db:
        pending_comment = Comment(
            post_id=1,
            author_id=1,
            body="Still waiting on moderation",
            normalized_body="still waiting on moderation",
            status="pending",
        )
        db.add(pending_comment)
        db.commit()

    author_view = test_client.get("/posts/1/comments", params={"viewer_id": 1}).json()
    other_view = test_client.get("/posts/1/comments", params={"viewer_id": 2}).json()

    assert any(c["body"] == "Still waiting on moderation" for c in author_view)
    assert not any(c["body"] == "Still waiting on moderation" for c in other_view)


def test_self_harm_risk_top_of_queue_support_message_and_decision_history(client):
    test_client, TestSessionLocal = client

    # First, create a regular review item via LLM failure
    with patch("app.main.moderate", side_effect=ModerationError("Rate limit")):
        test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 2, "body": "First review item"},
        )

    # Next, create a self_harm_risk comment (even if LLM says allow, guardrail forces review)
    with patch("app.main.moderate") as mock_moderate:
        mock_moderate.return_value = ModerationResult(
            category="self_harm_risk",
            action="allow",
            reason="User expressed distress.",
        )
        sh_resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "I don't want to be alive anymore."},
        )
        sh_id = sh_resp.json()["id"]

    # Author sees support message
    author_comments = test_client.get("/posts/1/comments", params={"viewer_id": 1}).json()
    sh_comment = next(c for c in author_comments if c["id"] == sh_id)
    assert sh_comment["status"] == "review"
    assert sh_comment["support_message"] is not None

    # Queue puts self_harm_risk at the top
    queue = test_client.get("/moderation/queue").json()
    assert len(queue) == 2
    assert queue[0]["comment_id"] == sh_id
    assert queue[0]["is_self_harm_risk"] is True

    # Moderator decision appends a new Decision without overwriting old ones
    dec_resp = test_client.post(
        f"/moderation/queue/{sh_id}/decision",
        json={"moderator_id": 4, "action": "remove", "reason": "Handled by safety team."},
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["status"] == "removed"

    with TestSessionLocal() as db:
        comment = db.get(Comment, sh_id)
        stages = [d.stage for d in comment.decisions]
        assert stages == ["rules", "llm", "moderator"]
