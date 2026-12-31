import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.llm import get_model_name, get_policy_version, moderate
from app.models import Comment, Decision, Post, SessionLocal, User, init_db
from app.rules import check_rules, normalize_text

SUPPORT_MESSAGE = (
    "It sounds like you may be going through a difficult time. "
    "If you need someone to talk to, free and confidential support is available: "
    "call or text 988 (US/Canada), text HOME to 741741, or visit findahelpline.com."
)


def seed_demo_data(db: Session) -> None:
    """Create demo users and sample movie review posts if the database is empty."""
    if db.scalar(select(User.id).limit(1)) is not None:
        return

    alice = User(username="alice", role="user")
    bob = User(username="bob", role="user")
    charlie = User(username="charlie", role="user")
    mod = User(username="moderator", role="moderator")
    db.add_all([alice, bob, charlie, mod])
    db.flush()

    post1 = Post(
        author_id=alice.id,
        title="Dune: Part Two - Visual spectacle with a slow middle act",
        body=(
            "Denis Villeneuve's scale and sound design are incredible in IMAX, "
            "though the middle section felt a bit stretched."
        ),
    )
    post2 = Post(
        author_id=bob.id,
        title="Everything Everywhere All at Once - Chaotic, funny, and heartfelt",
        body=(
            "I wasn't sure what to expect from the multiverse premise, "
            "but the family story really landed for me."
        ),
    )
    db.add_all([post1, post2])
    db.commit()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    with SessionLocal() as db:
        seed_demo_data(db)
    yield


app = FastAPI(title="Movie Review Moderation Demo", lifespan=lifespan)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --- Schemas ---


class UserOut(BaseModel):
    id: int
    username: str
    role: str


class PostCreate(BaseModel):
    author_id: int
    title: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1)


class PostOut(BaseModel):
    id: int
    author_id: int
    author_username: str
    title: str
    body: str


class CommentCreate(BaseModel):
    post_id: int
    author_id: int
    parent_id: Optional[int] = None
    body: str = Field(min_length=1)


class CommentOut(BaseModel):
    id: int
    post_id: int
    author_id: int
    author_username: str
    parent_id: Optional[int]
    body: str
    status: str
    support_message: Optional[str] = None
    latest_reason: Optional[str] = None


class QueueItemOut(BaseModel):
    comment_id: int
    post_id: int
    post_title: str
    post_body: str
    parent_id: Optional[int]
    parent_body: Optional[str]
    author_id: int
    author_username: str
    comment_body: str
    category: Optional[str]
    reason: str
    is_self_harm_risk: bool


class ModeratorDecisionIn(BaseModel):
    moderator_id: int
    action: Literal["allow", "remove"]
    reason: str = Field(min_length=1)


# --- Background LLM Task ---


def run_llm_moderation(comment_id: int, session_factory=None) -> None:
    """Run LLM moderation for a pending comment and append a Decision row."""
    factory = session_factory or SessionLocal
    with factory() as db:
        comment = db.get(Comment, comment_id)
        if comment is None:
            return

        post = db.get(Post, comment.post_id)
        parent = db.get(Comment, comment.parent_id) if comment.parent_id else None

        post_text = f"{post.title}\n\n{post.body}" if post else None
        parent_text = parent.body if parent else None

        model_name = get_model_name()
        policy_version = get_policy_version()
        start = time.perf_counter()

        try:
            result = moderate(post=post_text, parent=parent_text, comment=comment.body)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)

            action = result.action
            if result.category == "self_harm_risk" and action == "allow":
                action = "review"

            status_map = {
                "allow": "published",
                "remove": "removed",
                "review": "review",
            }
            comment.status = status_map[action]
            db.add(
                Decision(
                    comment_id=comment.id,
                    stage="llm",
                    category=result.category,
                    action=action,
                    reason=result.reason,
                    model=model_name,
                    policy_version=policy_version,
                    latency_ms=latency_ms,
                )
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            # Any failure goes to review, never auto-approve.
            comment.status = "review"
            db.add(
                Decision(
                    comment_id=comment.id,
                    stage="llm",
                    category="llm_error",
                    action="review",
                    reason=f"LLM moderation failed; routed to human review: {exc}",
                    model=model_name,
                    policy_version=policy_version,
                    latency_ms=latency_ms,
                )
            )

        db.commit()


# --- Endpoints ---


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/users", response_model=list[UserOut])
def list_users(db: Session = Depends(get_db)):
    users = db.scalars(select(User).order_by(User.id)).all()
    return [UserOut(id=u.id, username=u.username, role=u.role) for u in users]


@app.post("/posts", response_model=PostOut, status_code=201)
def create_post(payload: PostCreate, db: Session = Depends(get_db)):
    author = db.get(User, payload.author_id)
    if author is None:
        raise HTTPException(status_code=404, detail="Author not found.")
    post = Post(author_id=payload.author_id, title=payload.title, body=payload.body)
    db.add(post)
    db.commit()
    db.refresh(post)
    return PostOut(
        id=post.id,
        author_id=post.author_id,
        author_username=author.username,
        title=post.title,
        body=post.body,
    )


@app.get("/posts", response_model=list[PostOut])
def list_posts(db: Session = Depends(get_db)):
    posts = db.scalars(select(Post).order_by(Post.id.desc())).all()
    return [
        PostOut(
            id=p.id,
            author_id=p.author_id,
            author_username=p.author.username,
            title=p.title,
            body=p.body,
        )
        for p in posts
    ]


@app.post("/comments", response_model=CommentOut, status_code=201)
def create_comment(
    payload: CommentCreate,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    post = db.get(Post, payload.post_id)
    if post is None:
        raise HTTPException(status_code=404, detail="Post not found.")

    author = db.get(User, payload.author_id)
    if author is None:
        raise HTTPException(status_code=404, detail="Author not found.")

    if payload.parent_id is not None:
        parent = db.get(Comment, payload.parent_id)
        if parent is None or parent.post_id != payload.post_id:
            raise HTTPException(status_code=404, detail="Parent comment not found on this post.")

    outcome = check_rules(db=db, author_id=payload.author_id, body=payload.body)
    if outcome.action == "reject":
        raise HTTPException(status_code=429, detail=outcome.reason)

    normalized = normalize_text(payload.body)

    if outcome.action == "block":
        comment = Comment(
            post_id=payload.post_id,
            author_id=payload.author_id,
            parent_id=payload.parent_id,
            body=payload.body,
            normalized_body=normalized,
            status="blocked",
        )
        db.add(comment)
        db.flush()
        db.add(
            Decision(
                comment_id=comment.id,
                stage="rules",
                category=outcome.category,
                action="block",
                reason=outcome.reason,
            )
        )
        db.commit()
        db.refresh(comment)
        return CommentOut(
            id=comment.id,
            post_id=comment.post_id,
            author_id=comment.author_id,
            author_username=author.username,
            parent_id=comment.parent_id,
            body=comment.body,
            status=comment.status,
            latest_reason=outcome.reason,
        )

    comment = Comment(
        post_id=payload.post_id,
        author_id=payload.author_id,
        parent_id=payload.parent_id,
        body=payload.body,
        normalized_body=normalized,
        status="pending",
    )
    db.add(comment)
    db.flush()
    db.add(
        Decision(
            comment_id=comment.id,
            stage="rules",
            category="none",
            action="allow",
            reason=outcome.reason,
        )
    )
    db.commit()
    db.refresh(comment)

    background_tasks.add_task(run_llm_moderation, comment.id)

    return CommentOut(
        id=comment.id,
        post_id=comment.post_id,
        author_id=comment.author_id,
        author_username=author.username,
        parent_id=comment.parent_id,
        body=comment.body,
        status=comment.status,
        latest_reason=outcome.reason,
    )


@app.get("/posts/{post_id}/comments", response_model=list[CommentOut])
def list_post_comments(
    post_id: int,
    viewer_id: Optional[int] = Query(default=None),
    db: Session = Depends(get_db),
):
    post = db.get(Post, post_id)
    if post is None:
        raise HTTPException(status_code=404, detail="Post not found.")

    comments = db.scalars(
        select(Comment).where(Comment.post_id == post_id).order_by(Comment.created_at.asc())
    ).all()

    visible: list[CommentOut] = []
    for c in comments:
        is_author = viewer_id is not None and c.author_id == viewer_id
        # Pending comments are visible only to their author.
        if c.status == "pending" and not is_author:
            continue
        # Review/removed/blocked comments are hidden from other users;
        # authors can still see their own review/blocked items for status & support feedback.
        if c.status in {"removed", "blocked", "review"} and not is_author:
            continue

        latest_decision = c.decisions[-1] if c.decisions else None
        support_msg = None
        if (
            is_author
            and latest_decision is not None
            and latest_decision.category == "self_harm_risk"
        ):
            support_msg = SUPPORT_MESSAGE

        visible.append(
            CommentOut(
                id=c.id,
                post_id=c.post_id,
                author_id=c.author_id,
                author_username=c.author.username,
                parent_id=c.parent_id,
                body=c.body,
                status=c.status,
                support_message=support_msg,
                latest_reason=latest_decision.reason if latest_decision else None,
            )
        )
    return visible


@app.get("/moderation/queue", response_model=list[QueueItemOut])
def list_moderation_queue(db: Session = Depends(get_db)):
    comments = db.scalars(
        select(Comment).where(Comment.status == "review").order_by(Comment.created_at.asc())
    ).all()

    items: list[QueueItemOut] = []
    for c in comments:
        latest = c.decisions[-1] if c.decisions else None
        category = latest.category if latest else None
        reason = latest.reason if latest else "Pending review."
        items.append(
            QueueItemOut(
                comment_id=c.id,
                post_id=c.post_id,
                post_title=c.post.title,
                post_body=c.post.body,
                parent_id=c.parent_id,
                parent_body=c.parent.body if c.parent else None,
                author_id=c.author_id,
                author_username=c.author.username,
                comment_body=c.body,
                category=category,
                reason=reason,
                is_self_harm_risk=(category == "self_harm_risk"),
            )
        )

    # Put self_harm_risk at the top of the queue.
    items.sort(key=lambda item: (not item.is_self_harm_risk, item.comment_id))
    return items


@app.post("/moderation/queue/{comment_id}/decision", response_model=CommentOut)
def submit_moderator_decision(
    comment_id: int,
    payload: ModeratorDecisionIn,
    db: Session = Depends(get_db),
):
    comment = db.get(Comment, comment_id)
    if comment is None:
        raise HTTPException(status_code=404, detail="Comment not found.")

    moderator = db.get(User, payload.moderator_id)
    if moderator is None:
        raise HTTPException(status_code=404, detail="Moderator user not found.")

    latest = comment.decisions[-1] if comment.decisions else None
    comment.status = "published" if payload.action == "allow" else "removed"

    # Never overwrite old decisions; always append a new Decision record.
    db.add(
        Decision(
            comment_id=comment.id,
            stage="moderator",
            category=latest.category if latest else None,
            action=payload.action,
            reason=payload.reason,
        )
    )
    db.commit()
    db.refresh(comment)

    return CommentOut(
        id=comment.id,
        post_id=comment.post_id,
        author_id=comment.author_id,
        author_username=comment.author.username,
        parent_id=comment.parent_id,
        body=comment.body,
        status=comment.status,
        latest_reason=payload.reason,
    )
