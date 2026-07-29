"""
backfill_citations.py
Adds citation_accuracy, cited_sources, and hallucinated_citations fields
to every row in eval_report.json. Pure regex against text already in the
report -- no API calls, runs instantly.

Run: python backfill_citations.py
"""

import json
from pathlib import Path

from src.citation_accuracy import citation_accuracy

REPORT_PATH = Path("eval_report.json")

with open(REPORT_PATH, encoding="utf-8") as f:
    report = json.load(f)

for row in report:
    result = citation_accuracy(row["agent_answer"], row["retrieved_source_files"])
    row["citation_accuracy"] = result["accuracy"]
    row["cited_sources"] = result["cited"]
    row["hallucinated_citations"] = result["hallucinated"]

with open(REPORT_PATH, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

# Summary
scored = [r for r in report if r["citation_accuracy"] is not None]
avg_acc = sum(r["citation_accuracy"] for r in scored) / len(scored)
perfect = sum(1 for r in scored if r["citation_accuracy"] == 1.0)
zero = sum(1 for r in scored if r["citation_accuracy"] == 0.0)
partial = len(scored) - perfect - zero

print(f"Done. eval_report.json updated with citation_accuracy for {len(scored)}/{len(report)} questions.")
print(f"Average citation accuracy: {avg_acc:.3f}")
print(f"Perfect: {perfect}, Partial: {partial}, All-hallucinated: {zero}")