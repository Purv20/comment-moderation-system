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

# First-stage MiniLM ONNX classifier settings
CLASSIFIER_MODEL_ID = os.getenv(
    "CLASSIFIER_MODEL_ID", "navodPeiris/minilm-toxic-spam-classifier"
)
CLASSIFIER_ONNX_FILENAMES = ("model.onnx", "onnx/model.onnx")
CLASSIFIER_MAX_LENGTH = 512
CLASSIFIER_THRESHOLDS: dict[str, float] = {
    "safe": 0.965,
    "toxic": 0.93,
    "spam": 0.80,
}

# Demo-only database reset toggle (set to "false" to disable in production)
ENABLE_DEMO_RESET = os.getenv("ENABLE_DEMO_RESET", "true").strip().lower() == "true"
