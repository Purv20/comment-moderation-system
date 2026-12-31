import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import (
    BLOCKLISTED_DOMAINS,
    DUPLICATE_BLOCK_COUNT,
    RATE_LIMIT_MAX_COMMENTS_PER_MINUTE,
)
from app.models import Comment

DOMAIN_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?([a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+)(?:[/?#][^\s]*)?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RuleOutcome:
    allowed: bool
    action: str  # "allow", "reject", "block"
    category: str
    reason: str


def normalize_text(text: str) -> str:
    """Normalize comment text for duplicate detection."""
    return " ".join(text.strip().lower().split())


def extract_domains(text: str) -> set[str]:
    """Extract lowercase hostnames from URLs or bare domain mentions in text."""
    domains: set[str] = set()
    for match in DOMAIN_PATTERN.finditer(text):
        candidate = match.group(0)
        if not candidate.lower().startswith(("http://", "https://")):
            candidate = f"http://{candidate}"
        parsed = urlparse(candidate)
        host = (parsed.hostname or "").lower().removeprefix("www.")
        if host:
            domains.add(host)
    return domains


def _is_blocklisted(domain: str, blocklist: set[str]) -> bool:
    return any(domain == blocked or domain.endswith(f".{blocked}") for blocked in blocklist)


def check_rules(
    db: Session,
    author_id: int,
    body: str,
    now: datetime | None = None,
) -> RuleOutcome:
    """Run fast deterministic pre-LLM checks on a new comment."""
    current_time = now or datetime.now(timezone.utc)
    one_minute_ago = current_time - timedelta(minutes=1)

    recent_count = db.scalar(
        select(func.count(Comment.id)).where(
            Comment.author_id == author_id,
            Comment.created_at >= one_minute_ago,
        )
    ) or 0

    if recent_count >= RATE_LIMIT_MAX_COMMENTS_PER_MINUTE:
        return RuleOutcome(
            allowed=False,
            action="reject",
            category="rate_limit",
            reason=(
                f"Rate limit exceeded: more than {RATE_LIMIT_MAX_COMMENTS_PER_MINUTE} "
                "comments in the last minute."
            ),
        )

    for domain in extract_domains(body):
        if _is_blocklisted(domain, BLOCKLISTED_DOMAINS):
            return RuleOutcome(
                allowed=False,
                action="block",
                category="blocklisted_domain",
                reason=f"Comment contains blocklisted domain: {domain}.",
            )

    normalized = normalize_text(body)
    duplicate_count = db.scalar(
        select(func.count(Comment.id)).where(Comment.normalized_body == normalized)
    ) or 0

    if duplicate_count >= DUPLICATE_BLOCK_COUNT - 1:
        return RuleOutcome(
            allowed=False,
            action="block",
            category="duplicate",
            reason=(
                f"Duplicate comment blocked (copy #{duplicate_count + 1} of the same text)."
            ),
        )

    return RuleOutcome(
        allowed=True,
        action="allow",
        category="none",
        reason="Passed pre-LLM rules.",
    )
