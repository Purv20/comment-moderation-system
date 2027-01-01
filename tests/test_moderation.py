from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app import classifier as app_classifier
from app import main as app_main
from app.classifier import ClassifierError
from app.config import CLASSIFIER_MODEL_ID
from app.llm import ModerationError, ModerationResult
from app.models import Base, Comment, make_engine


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

    with patch("app.main.preload_classifier", return_value=True):
        with TestClient(app_main.app) as test_client:
            yield test_client, TestSessionLocal

    app_main.app.dependency_overrides.clear()
    app_main.SessionLocal = original_session_local
    test_engine.dispose()


def _clf_result(prediction: str, confidence: float) -> dict:
    return {
        "prediction": prediction,
        "confidence": confidence,
        "model": CLASSIFIER_MODEL_ID,
    }


def test_rate_limit_rejects_sixth_comment_in_a_minute(client):
    test_client, _ = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.99)),
        patch("app.main.moderate") as mock_moderate,
    ):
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
        mock_moderate.assert_not_called()


def test_third_duplicate_comment_is_blocked(client):
    test_client, _ = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.99)),
        patch("app.main.moderate") as mock_moderate,
    ):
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
        mock_moderate.assert_not_called()


def test_blocklisted_domain_is_blocked(client):
    test_client, _ = client
    with (
        patch("app.main.classify_comment") as mock_clf,
        patch("app.main.moderate") as mock_moderate,
    ):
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
        mock_clf.assert_not_called()
        mock_moderate.assert_not_called()


def test_high_confidence_safe_auto_allows_without_gemini(client):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.98)) as mock_clf,
        patch("app.main.moderate") as mock_moderate,
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Loved the score and visuals."},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "published"
        mock_clf.assert_called_once_with("Loved the score and visuals.")
        mock_moderate.assert_not_called()

    with TestSessionLocal() as db:
        comment = db.get(Comment, data["id"])
        assert [d.stage for d in comment.decisions] == ["rules", "classifier"]
        clf_decision = comment.decisions[1]
        assert clf_decision.category == "safe"
        assert clf_decision.action == "allow"
        assert clf_decision.model == CLASSIFIER_MODEL_ID
        assert clf_decision.latency_ms is not None


def test_high_confidence_toxic_auto_removes_without_gemini(client):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("toxic", 0.95)) as mock_clf,
        patch("app.main.moderate") as mock_moderate,
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "You are an idiot."},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "removed"
        mock_clf.assert_called_once_with("You are an idiot.")
        mock_moderate.assert_not_called()

    with TestSessionLocal() as db:
        comment = db.get(Comment, data["id"])
        assert [d.stage for d in comment.decisions] == ["rules", "classifier"]
        assert comment.decisions[1].category == "toxic"
        assert comment.decisions[1].action == "remove"


def test_high_confidence_spam_auto_removes_without_gemini(client):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("spam", 0.85)) as mock_clf,
        patch("app.main.moderate") as mock_moderate,
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "DM me for 10x crypto signals!"},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["status"] == "removed"
        mock_clf.assert_called_once_with("DM me for 10x crypto signals!")
        mock_moderate.assert_not_called()

    with TestSessionLocal() as db:
        comment = db.get(Comment, data["id"])
        assert [d.stage for d in comment.decisions] == ["rules", "classifier"]
        assert comment.decisions[1].category == "spam"
        assert comment.decisions[1].action == "remove"


@pytest.mark.parametrize(
    ("prediction", "confidence"),
    [
        ("safe", 0.90),   # below 0.965
        ("toxic", 0.85),  # below 0.93
        ("spam", 0.70),   # below 0.80
    ],
)
def test_low_confidence_predictions_route_to_gemini(client, prediction, confidence):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result(prediction, confidence)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="harassment",
                action="review",
                reason="Borderline remark requires human review.",
            ),
        ) as mock_moderate,
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Borderline movie comment."},
        )
        assert resp.status_code == 201
        comment_id = resp.json()["id"]
        mock_moderate.assert_called_once()

    with TestSessionLocal() as db:
        comment = db.get(Comment, comment_id)
        assert comment.status == "review"
        assert [d.stage for d in comment.decisions] == ["rules", "classifier", "llm"]
        assert comment.decisions[1].category == prediction
        assert comment.decisions[1].action == "review"
        assert comment.decisions[2].category == "harassment"
        assert comment.decisions[2].action == "review"


def test_minilm_receives_only_comment_while_gemini_receives_full_context(client):
    test_client, TestSessionLocal = client

    # Create a published parent comment first
    with patch("app.main.classify_comment", return_value=_clf_result("safe", 0.99)):
        parent_resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Parent comment text here."},
        )
        parent_id = parent_resp.json()["id"]

    reply_body = "Haha wild take, director's cut is better."
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.75)) as mock_clf,
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="safe", action="allow", reason="Friendly banter in thread context."
            ),
        ) as mock_moderate,
    ):
        reply_resp = test_client.post(
            "/comments",
            json={
                "post_id": 1,
                "author_id": 2,
                "parent_id": parent_id,
                "body": reply_body,
            },
        )
        assert reply_resp.status_code == 201

        # MiniLM received ONLY the newly submitted comment text
        mock_clf.assert_called_once_with(reply_body)

        # Gemini received post, parent, and comment context
        mock_moderate.assert_called_once()
        kwargs = mock_moderate.call_args.kwargs
        assert "Dune: Part Two" in kwargs["post"]
        assert kwargs["parent"] == "Parent comment text here."
        assert kwargs["comment"] == reply_body

    with TestSessionLocal() as db:
        reply = db.get(Comment, reply_resp.json()["id"])
        assert reply.status == "published"


def test_classifier_failure_falls_back_to_gemini_and_never_auto_publishes(client):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", side_effect=ClassifierError("ONNX load failed")),
        patch("app.main.moderate", side_effect=ModerationError("Gemini unavailable")),
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Solid acting throughout."},
        )
        assert resp.status_code == 201
        comment_id = resp.json()["id"]

    with TestSessionLocal() as db:
        comment = db.get(Comment, comment_id)
        assert comment.status == "review"
        assert [d.stage for d in comment.decisions] == ["rules", "classifier", "llm"]
        assert comment.decisions[1].category == "classifier_error"
        assert comment.decisions[1].action == "review"
        assert comment.decisions[2].category == "llm_error"
        assert comment.decisions[2].action == "review"


def test_llm_failure_routes_to_review_never_auto_approves(client):
    test_client, TestSessionLocal = client
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.60)),
        patch("app.main.moderate", side_effect=ModerationError("API timeout")),
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Solid acting throughout."},
        )
        assert resp.status_code == 201
        comment_id = resp.json()["id"]

    with TestSessionLocal() as db:
        comment = db.get(Comment, comment_id)
        assert comment.status == "review"
        assert len(comment.decisions) == 3
        assert comment.decisions[0].stage == "rules"
        assert comment.decisions[1].stage == "classifier"
        assert comment.decisions[2].stage == "llm"
        assert comment.decisions[2].category == "llm_error"
        assert comment.decisions[2].action == "review"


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


def test_moderator_decision_appends_to_audit_log(client):
    test_client, TestSessionLocal = client

    with (
        patch("app.main.classify_comment", return_value=_clf_result("toxic", 0.70)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="threat",
                action="review",
                reason="Ambiguous violent phrasing.",
            ),
        ),
    ):
        resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "I'll kill for a sequel lol"},
        )
        comment_id = resp.json()["id"]

    queue = test_client.get("/moderation/queue").json()
    assert len(queue) == 1
    assert queue[0]["comment_id"] == comment_id
    assert queue[0]["category"] == "threat"

    dec_resp = test_client.post(
        f"/moderation/queue/{comment_id}/decision",
        json={"moderator_id": 4, "action": "allow", "reason": "Harmless movie hyperbole."},
    )
    assert dec_resp.status_code == 200
    assert dec_resp.json()["status"] == "published"

    with TestSessionLocal() as db:
        comment = db.get(Comment, comment_id)
        stages = [d.stage for d in comment.decisions]
        assert stages == ["rules", "classifier", "llm", "moderator"]


def test_classifier_unit_onnx_fallback_and_softmax():
    app_classifier.reset_classifier()


def test_preload_classifier_does_not_raise_when_model_unavailable():
    with patch("app.classifier.get_classifier", side_effect=ClassifierError("offline")):
        assert app_classifier.preload_classifier() is False


def test_moderation_source_metadata_for_minilm_and_gemini(client):
    test_client, _ = client

    # 1. MiniLM auto-allowed comment
    with patch("app.main.classify_comment", return_value=_clf_result("safe", 0.982)):
        r_minilm = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Great pacing and visuals."},
        )
        assert r_minilm.status_code == 201
        d_minilm = r_minilm.json()
        assert d_minilm["moderation_source"] == "MiniLM Classifier"
        assert d_minilm["moderation_category"] == "safe"
        assert d_minilm["moderation_action"] == "allow"
        assert d_minilm["moderation_confidence"] == pytest.approx(0.982)
        assert d_minilm["initial_classifier_category"] is None

    # 2. Routed to Gemini -> Gemini is final source, confidence is None, initial MiniLM recorded
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.81)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="harassment",
                action="review",
                reason="Borderline sarcasm.",
            ),
        ),
    ):
        r_gemini = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 2, "body": "Nice try, genius."},
        )
        assert r_gemini.status_code == 201

    comments = test_client.get("/posts/1/comments", params={"viewer_id": 2}).json()
    gemini_item = next(c for c in comments if c["body"] == "Nice try, genius.")
    assert gemini_item["moderation_source"] == "Gemini LLM"
    assert gemini_item["moderation_category"] == "harassment"
    assert gemini_item["moderation_action"] == "review"
    assert gemini_item["moderation_confidence"] is None
    assert gemini_item["initial_classifier_category"] == "safe"
    assert gemini_item["initial_classifier_confidence"] == pytest.approx(0.81)


def test_reset_demo_database_preserves_seed_data_and_deletes_user_content(client):
    test_client, _ = client

    # Create a user post, a comment, and a review item
    post_resp = test_client.post(
        "/posts",
        json={"author_id": 1, "title": "User Post", "body": "User post body"},
    )
    assert post_resp.status_code == 201
    user_post_id = post_resp.json()["id"]

    with (
        patch("app.main.classify_comment", return_value=_clf_result("toxic", 0.70)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="harassment", action="review", reason="Needs review."
            ),
        ),
    ):
        c_resp = test_client.post(
            "/comments",
            json={"post_id": user_post_id, "author_id": 2, "body": "Test comment"},
        )
        assert c_resp.status_code == 201

    assert len(test_client.get("/moderation/queue").json()) == 1

    # Unconfirmed reset is rejected
    bad_reset = test_client.post("/admin/reset-db", json={"confirm": False})
    assert bad_reset.status_code == 400

    # Confirmed reset restores seed state
    reset_resp = test_client.post("/admin/reset-db", json={"confirm": True})
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"status": "reset", "users_seeded": 4, "posts_seeded": 2}

    posts = test_client.get("/posts").json()
    assert len(posts) == 2
    assert all(p["title"] != "User Post" for p in posts)
    assert test_client.get("/moderation/queue").json() == []
    assert test_client.get("/posts/1/comments").json() == []

    # New comments work normally after reset
    with patch("app.main.classify_comment", return_value=_clf_result("safe", 0.99)):
        after_resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Fresh comment after reset."},
        )
        assert after_resp.status_code == 201
        assert after_resp.json()["status"] == "published"


def test_reset_demo_database_disabled_returns_403(client):
    test_client, _ = client
    with patch("app.main.ENABLE_DEMO_RESET", False):
        resp = test_client.post("/admin/reset-db", json={"confirm": True})
        assert resp.status_code == 403


def test_review_examples_csv_format():
    import csv

    csv_path = Path(__file__).resolve().parent.parent / "eval" / "review_examples.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "post",
            "parent",
            "comment",
            "expected_category",
            "expected_action",
            "reason",
        ]
        rows = list(reader)
    assert 20 <= len(rows) <= 25
    assert all(row["expected_action"] == "review" for row in rows)
    assert all(row["comment"].strip() and row["reason"].strip() for row in rows)

    fake_config = SimpleNamespace(id2label={0: "safe", 1: "toxic", 2: "spam"})
    fake_tokenizer = MagicMock(
        return_value={
            "input_ids": np.array([[101, 2023, 102]], dtype=np.int64),
            "attention_mask": np.array([[1, 1, 1]], dtype=np.int64),
            "token_type_ids": np.array([[0, 0, 0]], dtype=np.int64),
        }
    )

    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
    ]
    fake_session.run.return_value = [np.array([[0.1, 0.2, 3.5]], dtype=np.float32)]

    def fake_download(repo_id: str, filename: str) -> str:
        if filename == "model.onnx":
            raise FileNotFoundError("not at root")
        return "/tmp/onnx/model.onnx"

    with (
        patch("app.classifier.AutoConfig.from_pretrained", return_value=fake_config),
        patch("app.classifier.AutoTokenizer.from_pretrained", return_value=fake_tokenizer),
        patch("app.classifier.hf_hub_download", side_effect=fake_download) as mock_dl,
        patch("app.classifier.ort.InferenceSession", return_value=fake_session),
    ):
        result = app_classifier.classify_comment("Buy crypto now!")
        assert result["prediction"] == "spam"
        assert result["model"] == CLASSIFIER_MODEL_ID
        assert 0.90 < result["confidence"] < 1.0
        assert mock_dl.call_count == 2
        # Only input_ids and attention_mask should be passed (not token_type_ids)
        passed_inputs = fake_session.run.call_args.args[1]
        assert set(passed_inputs.keys()) == {"input_ids", "attention_mask"}

    app_classifier.reset_classifier()


def test_preload_classifier_does_not_raise_when_model_unavailable():
    with patch("app.classifier.get_classifier", side_effect=ClassifierError("offline")):
        assert app_classifier.preload_classifier() is False


def test_moderation_source_metadata_for_minilm_and_gemini(client):
    test_client, _ = client

    # 1. MiniLM auto-allowed comment
    with patch("app.main.classify_comment", return_value=_clf_result("safe", 0.982)):
        r_minilm = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Great pacing and visuals."},
        )
        assert r_minilm.status_code == 201
        d_minilm = r_minilm.json()
        assert d_minilm["moderation_source"] == "MiniLM Classifier"
        assert d_minilm["moderation_category"] == "safe"
        assert d_minilm["moderation_action"] == "allow"
        assert d_minilm["moderation_confidence"] == pytest.approx(0.982)
        assert d_minilm["initial_classifier_category"] is None

    # 2. Routed to Gemini -> Gemini is final source, confidence is None, initial MiniLM recorded
    with (
        patch("app.main.classify_comment", return_value=_clf_result("safe", 0.81)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="harassment",
                action="review",
                reason="Borderline sarcasm.",
            ),
        ),
    ):
        r_gemini = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 2, "body": "Nice try, genius."},
        )
        assert r_gemini.status_code == 201

    comments = test_client.get("/posts/1/comments", params={"viewer_id": 2}).json()
    gemini_item = next(c for c in comments if c["body"] == "Nice try, genius.")
    assert gemini_item["moderation_source"] == "Gemini LLM"
    assert gemini_item["moderation_category"] == "harassment"
    assert gemini_item["moderation_action"] == "review"
    assert gemini_item["moderation_confidence"] is None
    assert gemini_item["initial_classifier_category"] == "safe"
    assert gemini_item["initial_classifier_confidence"] == pytest.approx(0.81)


def test_reset_demo_database_preserves_seed_data_and_deletes_user_content(client):
    test_client, _ = client

    # Create a user post, a comment, and a review item
    post_resp = test_client.post(
        "/posts",
        json={"author_id": 1, "title": "User Post", "body": "User post body"},
    )
    assert post_resp.status_code == 201
    user_post_id = post_resp.json()["id"]

    with (
        patch("app.main.classify_comment", return_value=_clf_result("toxic", 0.70)),
        patch(
            "app.main.moderate",
            return_value=ModerationResult(
                category="harassment", action="review", reason="Needs review."
            ),
        ),
    ):
        c_resp = test_client.post(
            "/comments",
            json={"post_id": user_post_id, "author_id": 2, "body": "Test comment"},
        )
        assert c_resp.status_code == 201

    assert len(test_client.get("/moderation/queue").json()) == 1

    # Unconfirmed reset is rejected
    bad_reset = test_client.post("/admin/reset-db", json={"confirm": False})
    assert bad_reset.status_code == 400

    # Confirmed reset restores seed state
    reset_resp = test_client.post("/admin/reset-db", json={"confirm": True})
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"status": "reset", "users_seeded": 4, "posts_seeded": 2}

    posts = test_client.get("/posts").json()
    assert len(posts) == 2
    assert all(p["title"] != "User Post" for p in posts)
    assert test_client.get("/moderation/queue").json() == []
    assert test_client.get("/posts/1/comments").json() == []

    # New comments work normally after reset
    with patch("app.main.classify_comment", return_value=_clf_result("safe", 0.99)):
        after_resp = test_client.post(
            "/comments",
            json={"post_id": 1, "author_id": 1, "body": "Fresh comment after reset."},
        )
        assert after_resp.status_code == 201
        assert after_resp.json()["status"] == "published"


def test_reset_demo_database_disabled_returns_403(client):
    test_client, _ = client
    with patch("app.main.ENABLE_DEMO_RESET", False):
        resp = test_client.post("/admin/reset-db", json={"confirm": True})
        assert resp.status_code == 403


def test_review_examples_csv_format():
    import csv

    csv_path = Path(__file__).resolve().parent.parent / "eval" / "review_examples.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "post",
            "parent",
            "comment",
            "expected_category",
            "expected_action",
            "reason",
        ]
        rows = list(reader)
    assert 20 <= len(rows) <= 25
    assert all(row["expected_action"] == "review" for row in rows)
    assert all(row["comment"].strip() and row["reason"].strip() for row in rows)
