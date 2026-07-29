"""
category_breakdown.py
Groups eval_report.json by category and reports retrieval precision,
faithfulness, correctness, and citation accuracy per category -- answers
"which category is hardest for this pipeline, and in what way."

Excludes the 8 unanswerable questions from precision/faithfulness/
correctness aggregates (same reasoning as the retrieval-precision note --
they'd distort category-level numbers the same way they distort the
overall average), but reports them separately at the end.

Run: python category_breakdown.py
"""

import json
from pathlib import Path
from collections import defaultdict

REPORT_PATH = Path("eval_report.json")

with open(REPORT_PATH, encoding="utf-8") as f:
    report = json.load(f)

answerable = [r for r in report if not r["id"].startswith("eval_unans")]
unanswerable = [r for r in report if r["id"].startswith("eval_unans")]

by_category = defaultdict(list)
for r in answerable:
    by_category[r["category"]].append(r)


def avg(rows, key):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


print("=== Category Breakdown (32 answerable questions) ===\n")
print(f"{'Category':35s} {'n':>3} {'Precision@5':>12} {'Hit@5':>7} {'Faithful':>9} {'Correct':>8} {'Citation':>9}")

category_stats = []
for cat, rows in sorted(by_category.items()):
    n = len(rows)
    precision = avg(rows, "retrieval_precision_at_k")
    hit_rate = sum(1 for r in rows if r["hit_at_k"]) / n
    faithfulness = avg(rows, "faithfulness")
    correctness = avg(rows, "correctness")
    citation = avg(rows, "citation_accuracy")

    category_stats.append({
        "category": cat, "n": n, "precision": precision, "hit_rate": hit_rate,
        "faithfulness": faithfulness, "correctness": correctness, "citation": citation,
    })

    print(f"{cat:35s} {n:>3} {precision:>12.3f} {hit_rate:>7.3f} "
          f"{faithfulness:>9.3f} {correctness:>8.3f} "
          f"{citation if citation is not None else 0:>9.3f}")

# Identify weakest category per metric
print("\n=== Weakest category per metric ===")
for metric in ["precision", "hit_rate", "faithfulness", "correctness", "citation"]:
    valid = [s for s in category_stats if s[metric] is not None]
    worst = min(valid, key=lambda s: s[metric])
    print(f"  {metric:15s}: {worst['category']} ({worst[metric]:.3f})")

print(f"\n=== Unanswerable questions (n={len(unanswerable)}, reported separately) ===")
correctly_refused = sum(1 for r in unanswerable if r.get("faithfulness", 0) and r["faithfulness"] >= 0.6)
print(f"Correctly refused: {correctly_refused}/{len(unanswerable)}")
for r in unanswerable:
    status = "OK" if (r.get("faithfulness") or 0) >= 0.6 else "HALLUCINATED"
    print(f"  {r['id']:20s} faithfulness={r['faithfulness']}  [{status}]")