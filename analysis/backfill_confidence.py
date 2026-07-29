"""
backfill_confidence.py
Adds a "confidence" field to every row in eval_report.json using the
already-verified rate_confidence() function. Recomputes retrieval context
(cheap, local, free) and reuses the existing agent_answer -- no Groq calls
for the agent, no Gemini calls for the judge. Just one small confidence
call per question.

Writes after every question, same incremental-save pattern as test_eval.py,
so a crash partway through doesn't lose progress.

Run: python backfill_confidence.py
"""

import json
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

from src.agent import retrieve_chunks
from src.confidence import rate_confidence

REPORT_PATH = Path("eval_report.json")
RETRIEVAL_K = 5

with open(REPORT_PATH, encoding="utf-8") as f:
    report = json.load(f)

for i, row in enumerate(report):
    if row.get("confidence") is not None:
        print(f"[{i+1}/{len(report)}] {row['id']}: already has confidence, skipping")
        continue

    print(f"[{i+1}/{len(report)}] {row['id']}: rating confidence...")

    retrieved_chunks = retrieve_chunks(row["question"], n_results=RETRIEVAL_K)
    context_text = "\n\n".join(c["text"] for c in retrieved_chunks)

    confidence = rate_confidence(
        question=row["question"],
        context=context_text,
        answer=row["agent_answer"],
    )
    row["confidence"] = confidence

    # Write after every row, same pattern as test_eval.py's incremental save.
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    time.sleep(2)  # light throttle, Groq has room but no need to hammer it

print("\nDone. Summary:")
scored = [r for r in report if r.get("confidence") is not None]
avg_conf = sum(r["confidence"] for r in scored) / len(scored)
avg_faith = sum(r["faithfulness"] for r in scored if r["faithfulness"] is not None) / len(scored)
avg_gap = sum(abs(r["confidence"] - r["faithfulness"]) for r in scored if r["faithfulness"] is not None) / len(scored)
print(f"Avg self-rated confidence: {avg_conf:.3f}")
print(f"Avg judge faithfulness:    {avg_faith:.3f}")
print(f"Avg |confidence - faithfulness| gap: {avg_gap:.3f}")