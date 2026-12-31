import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./moderation.db")

# Pre-LLM rule limits
RATE_LIMIT_MAX_COMMENTS_PER_MINUTE = 5
DUPLICATE_BLOCK_COUNT = 3  # 3rd copy of the same normalized text is blocked
BLOCKLISTED_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "free-movies-now.example",
    "crypto-signals.example",
}
