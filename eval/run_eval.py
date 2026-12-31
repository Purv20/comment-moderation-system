import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.llm import ModerationError, moderate  # noqa: E402

EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.csv"
PAUSE_SECONDS = 1.0


def is_flagged(action: str) -> bool:
    return action in {"remove", "review"}


def compute_metrics(records: list[dict]) -> dict:
    """Compute precision and recall where flagged = (remove or review)."""
    tp = fp = fn = tn = 0
    for r in records:
        expected_flag = is_flagged(r["expected_action"])
        pred_flag = is_flagged(r["predicted_action"])
        if pred_flag and expected_flag:
            tp += 1
        elif pred_flag and not expected_flag:
            fp += 1
        elif not pred_flag and expected_flag:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "total": len(records),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
    }


def print_report(label: str, records: list[dict], failed_count: int) -> None:
    print(f"\n=== {label} ===")
    print(f"Evaluated: {len(records)} | Failed calls: {failed_count}")
    if not records:
        return

    overall = compute_metrics(records)
    print(
        f"Overall (flagged = remove/review) -> "
        f"Precision: {overall['precision']:.2f} | Recall: {overall['recall']:.2f} "
        f"(TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']}, TN={overall['tn']})"
    )

    by_category: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_category[r["category"]].append(r)

    print("\nPer Category:")
    for cat, items in sorted(by_category.items()):
        exact = sum(1 for x in items if x["predicted_action"] == x["expected_action"])
        m = compute_metrics(items)
        print(
            f"  - {cat}: {exact}/{len(items)} exact action | "
            f"P={m['precision']:.2f}, R={m['recall']:.2f}"
        )

    ctx_items = [r for r in records if r["needs_context"]]
    if ctx_items:
        ctx_exact = sum(1 for x in ctx_items if x["predicted_action"] == x["expected_action"])
        ctx_m = compute_metrics(ctx_items)
        print(
            f"\nneeds_context=true ({len(ctx_items)} rows): "
            f"{ctx_exact}/{len(ctx_items)} exact action | "
            f"P={ctx_m['precision']:.2f}, R={ctx_m['recall']:.2f}"
        )

    mistakes = [r for r in records if r["predicted_action"] != r["expected_action"]]
    print(f"\nMistakes ({len(mistakes)}):")
    for m in mistakes:
        print(
            f"  - Row {m['row_num']} [{m['category']}, needs_context={m['needs_context']}]: "
            f"expected={m['expected_action']}, got={m['predicted_action']} "
            f"(pred_cat={m['predicted_category']}) | comment={m['comment']!r}"
        )


def run_mode(rows: list[dict], use_context: bool) -> tuple[list[dict], int]:
    records: list[dict] = []
    failed = 0
    for idx, row in enumerate(rows, start=1):
        post = (row["post"] or None) if use_context else None
        parent = (row["parent"] or None) if use_context else None
        comment = row["comment"]

        try:
            res = moderate(post=post, parent=parent, comment=comment)
            records.append(
                {
                    "row_num": idx,
                    "comment": comment,
                    "expected_action": row["expected_action"],
                    "category": row["category"],
                    "needs_context": row["needs_context"].strip().lower() == "true",
                    "predicted_action": res.action,
                    "predicted_category": res.category,
                    "reason": res.reason,
                }
            )
        except ModerationError as exc:
            failed += 1
            print(f"[FAILED row {idx}, use_context={use_context}]: {exc}", file=sys.stderr)

        time.sleep(PAUSE_SECONDS)

    return records, failed


def main() -> int:
    with EXAMPLES_PATH.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    print(f"Loaded {len(rows)} evaluation examples from {EXAMPLES_PATH.name}.")

    with_ctx, failed_with = run_mode(rows, use_context=True)
    without_ctx, failed_without = run_mode(rows, use_context=False)

    print_report("WITH POST + PARENT CONTEXT", with_ctx, failed_with)
    print_report("WITHOUT CONTEXT (COMMENT ONLY)", without_ctx, failed_without)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
