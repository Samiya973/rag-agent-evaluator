"""
bias_check.py
Re-scores a sample of questions using Groq as the judge instead of Gemini,
to measure same-model self-preference bias -- the agent (Groq) grading its
own answers should score higher than an independent judge (Gemini) would,
if self-preference bias is real and present.

Uses the same JUDGE_PROMPT_TEMPLATE as test_eval.py for a fair comparison --
only the judge model changes, nothing else.

Run: python bias_check.py
"""

import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(override=True)

from groq import Groq

REPORT_PATH = Path("eval_report.json")
SAMPLE_SIZE = 10
GROQ_JUDGE_MODEL = "llama-3.3-70b-versatile"  # SAME model as the agent -- this is the point

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])

JUDGE_PROMPT_TEMPLATE = """You are an evaluator for a research-paper question-answering system.
Judge the AGENT_ANSWER against the RETRIEVED_CONTEXT and the REFERENCE_ANSWER.

Score two things, each from 0.0 to 1.0:

1. "faithfulness": Is every factual claim in AGENT_ANSWER actually supported
by RETRIEVED_CONTEXT? 1.0 = fully grounded, no unsupported claims.
0.0 = mostly fabricated or unsupported by the context.

2. "correctness": Does AGENT_ANSWER convey the same key facts as
REFERENCE_ANSWER? 1.0 = matches the reference answer's key facts.
0.0 = contradicts or misses the key facts entirely.

QUESTION:
{question}

RETRIEVED_CONTEXT:
{context}

REFERENCE_ANSWER:
{reference_answer}

AGENT_ANSWER:
{agent_answer}

Output ONLY valid JSON, no markdown fences, no preamble, no explanation:
{{"faithfulness": <float>, "correctness": <float>, "reasoning": "<one sentence>"}}
"""


def judge_with_groq(question, context, reference_answer, agent_answer):
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question, context=context,
        reference_answer=reference_answer, agent_answer=agent_answer,
    )
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=256,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        return json.loads(raw)
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {str(e)[:120]}")
        return {"faithfulness": None, "correctness": None}


with open(REPORT_PATH, encoding="utf-8") as f:
    report = json.load(f)

# Sample: only answerable questions (fair comparison needs real content to
# grade, not refusal-type answers), only rows with valid Gemini scores.
candidates = [r for r in report if not r["id"].startswith("eval_unans")
              and r.get("faithfulness") is not None]
sample = candidates[:SAMPLE_SIZE]

print(f"Re-judging {len(sample)} questions with Groq (same family as agent) instead of Gemini...\n")

results = []
for i, row in enumerate(sample):
    print(f"[{i+1}/{len(sample)}] {row['id']}...")

    # Need the context text again -- not stored directly in the report,
    # but retrieved_source_files + question is enough to identify it if
    # needed. For speed, we reuse the ORIGINAL judge's inputs by
    # recomputing context the same way test_eval.py does.
    from src.agent import retrieve_chunks
    retrieved_chunks = retrieve_chunks(row["question"], n_results=5)
    context_text = "\n\n".join(c["text"] for c in retrieved_chunks)

    groq_judged = judge_with_groq(
        question=row["question"],
        context=context_text,
        reference_answer=row["reference_answer"],
        agent_answer=row["agent_answer"],
    )

    results.append({
        "id": row["id"],
        "gemini_faithfulness": row["faithfulness"],
        "groq_faithfulness": groq_judged.get("faithfulness"),
        "gemini_correctness": row["correctness"],
        "groq_correctness": groq_judged.get("correctness"),
    })
    time.sleep(2)

print("\n=== Comparison ===")
print(f"{'id':20s} {'gemini_faith':>13} {'groq_faith':>11} {'gemini_corr':>13} {'groq_corr':>10}")
for r in results:
    print(f"{r['id']:20s} {r['gemini_faithfulness']:>13} {r['groq_faithfulness']:>11} "
          f"{r['gemini_correctness']:>13} {r['groq_correctness']:>10}")

valid = [r for r in results if r["groq_faithfulness"] is not None]
gemini_avg_faith = sum(r["gemini_faithfulness"] for r in valid) / len(valid)
groq_avg_faith = sum(r["groq_faithfulness"] for r in valid) / len(valid)
gemini_avg_corr = sum(r["gemini_correctness"] for r in valid) / len(valid)
groq_avg_corr = sum(r["groq_correctness"] for r in valid) / len(valid)

print(f"\nAvg faithfulness  -- Gemini (cross-model): {gemini_avg_faith:.3f}  |  Groq (same-model): {groq_avg_faith:.3f}")
print(f"Avg correctness   -- Gemini (cross-model): {gemini_avg_corr:.3f}  |  Groq (same-model): {groq_avg_corr:.3f}")
print(f"Faithfulness inflation from same-model judging: {groq_avg_faith - gemini_avg_faith:+.3f}")
print(f"Correctness inflation from same-model judging:  {groq_avg_corr - gemini_avg_corr:+.3f}")