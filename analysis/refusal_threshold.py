"""
refusal_threshold.py
Answers one question: if the agent refuses to answer whenever its
self-rated confidence is below some cutoff, what cutoff catches bad
answers (low faithfulness -- ungrounded/hallucinated) without wrongly
refusing good ones?

"Bad answer" = faithfulness < 0.6 (same bar as your eval threshold).
This applies to BOTH the 32 answerable and 8 unanswerable questions --
a hallucinated refusal-question answer and a hallucinated real-question
answer are the same failure mode from the agent's point of view.

Run: python refusal_threshold.py
"""

import json
from pathlib import Path

REPORT_PATH = Path("eval_report.json")
FAITHFULNESS_BAR = 0.6

with open(REPORT_PATH, encoding="utf-8") as f:
    report = json.load(f)

rows = [r for r in report if r.get("confidence") is not None and r.get("faithfulness") is not None]
print(f"Analyzing {len(rows)}/{len(report)} questions with both confidence and faithfulness scores.\n")

# First, just show every question sorted by confidence, lowest first --
# eyeball whether eval_unans_006 stands out before we even compute anything.
print("=== Sorted by confidence (lowest first) ===")
for r in sorted(rows, key=lambda r: r["confidence"]):
    bad = r["faithfulness"] < FAITHFULNESS_BAR
    flag = " <-- BAD ANSWER (low faithfulness)" if bad else ""
    print(f"  {r['id']:20s} confidence={r['confidence']:.2f}  faithfulness={r['faithfulness']:.2f}{flag}")

# Sweep candidate thresholds
print("\n=== Threshold sweep ===")
print(f"{'Threshold':>10} {'Refuse count':>13} {'Bad caught':>11} {'Good wrongly refused':>22}")

best_threshold = None
best_score = -999
results_table = []

for t in [round(x * 0.05, 2) for x in range(21)]:  # 0.0 to 1.0 in 0.05 steps
    would_refuse = [r for r in rows if r["confidence"] < t]
    bad_caught = sum(1 for r in would_refuse if r["faithfulness"] < FAITHFULNESS_BAR)
    good_wrongly_refused = sum(1 for r in would_refuse if r["faithfulness"] >= FAITHFULNESS_BAR)

    total_bad = sum(1 for r in rows if r["faithfulness"] < FAITHFULNESS_BAR)
    total_good = sum(1 for r in rows if r["faithfulness"] >= FAITHFULNESS_BAR)

    recall_bad = bad_caught / total_bad if total_bad else 0
    false_refusal_rate = good_wrongly_refused / total_good if total_good else 0
    score = recall_bad - false_refusal_rate  # Youden's J -- reward catching bad, penalize refusing good

    results_table.append((t, len(would_refuse), bad_caught, good_wrongly_refused, score))
    print(f"{t:>10.2f} {len(would_refuse):>13} {bad_caught:>11} {good_wrongly_refused:>22}")

    if score > best_score:
        best_score = score
        best_threshold = t

print(f"\nRecommended threshold: {best_threshold}")
print(f"(maximizes bad-answers-caught minus good-answers-wrongly-refused)")

total_bad = sum(1 for r in rows if r["faithfulness"] < FAITHFULNESS_BAR)
print(f"\nTotal 'bad' (faithfulness < {FAITHFULNESS_BAR}) answers in your report: {total_bad}")