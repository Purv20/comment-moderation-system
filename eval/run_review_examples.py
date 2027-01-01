"""Run manually curated review_examples.csv through the MiniLM -> Gemini pipeline.

Note: These are manually curated test examples for demonstrating contextual moderation
and moderator-review routing, not verified model benchmark results.
"""

import csv
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.classifier import ClassifierError, classify_comment  # noqa: E402
from app.config import CLASSIFIER_THRESHOLDS  # noqa: E402
from app.llm import ModerationError, moderate  # noqa: E402

REVIEW_EXAMPLES_PATH = Path(__file__).resolve().parent / "review_examples.csv"


def main() -> None:
    if not REVIEW_EXAMPLES_PATH.exists():
        print(f"Dataset not found: {REVIEW_EXAMPLES_PATH}")
        sys.exit(1)

    with REVIEW_EXAMPLES_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"Running {len(rows)} curated review examples through MiniLM -> Gemini...\n")
    for idx, row in enumerate(rows, start=1):
        comment = row["comment"]
        post = row["post"] or None
        parent = row["parent"] or None

        try:
            clf = classify_comment(comment)
            pred = clf["prediction"]
            conf = clf["confidence"]
            threshold = CLASSIFIER_THRESHOLDS[pred]
            minilm_handled = conf >= threshold
            minilm_summary = f"{pred} ({conf:.3f} vs {threshold:.3f})"
        except ClassifierError as exc:
            minilm_handled = False
            minilm_summary = f"error ({exc})"

        if minilm_handled:
            final_source = "MiniLM"
            final_cat = pred
            final_action = "allow" if pred == "safe" else "remove"
        else:
            try:
                llm_res = moderate(post=post, parent=parent, comment=comment)
                final_source = "Gemini"
                final_cat = llm_res.category
                final_action = llm_res.action
            except ModerationError as exc:
                final_source = "GeminiError"
                final_cat = "llm_error"
                final_action = f"review ({exc})"

        print(
            f"[{idx:02d}] MiniLM={minilm_summary} -> {final_source}: "
            f"cat={final_cat}, action={final_action} (expected={row['expected_action']})"
        )


if __name__ == "__main__":
    main()
