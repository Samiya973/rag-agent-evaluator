"""
test_eval.py
The evaluation harness: runs all questions in eval_set.json through the full
agent pipeline, then measures three things per Week 3 plan:
  1. Retrieval precision@k -- did the correct source paper(s) show up in
     the top-k retrieved chunks?
  2. Faithfulness -- judged independently by Gemini (a different model
     family than the Groq-based agent, to avoid self-evaluation bias) --
     does the agent's answer stay grounded in the retrieved context?
  3. Correctness -- does the agent's answer actually match the
     hand-verified reference_answer?
  4. Latency -- how long does each full agent call take?

Results are written to eval_report.json after EVERY question, not just at
the end, so a mid-run crash (rate limits, network errors) doesn't lose
already-completed work. Re-running this file resumes from wherever it
stopped instead of re-paying for already-answered questions.

Run as pytest so results assert against minimum thresholds (regression
protection), but the full per-question report is also written to
eval_report.json for use in the README/resume writeup.
"""

import json
import os
import time
from pathlib import Path

import pytest
from dotenv import load_dotenv
from google.genai import Client as GenAIClient
from google.genai.types import GenerateContentConfig

from src.agent import ask, retrieve_chunks, _last_provider_used
from src.rate_limiter import gemini_limiter, with_retry_and_rate_limit

load_dotenv()

EVAL_SET_PATH = Path("eval_set.json")
REPORT_PATH = Path("eval_report.json")

# Available free-tier Gemini models change frequently as Google cycles
# versions -- 2.0-flash-lite and 2.5-flash-lite both stopped working for
# this project (zero free quota / deprecated for new users respectively).
# Using the "-latest" alias instead of a pinned version avoids this
# breaking again on the next model cycle.
GEMINI_MODEL = "gemini-flash-lite-latest"
RETRIEVAL_K = 5

# Rate-limit throttling: Gemini free tier is ~15 RPM for flash-lite.
# 32 questions * 6s = 192s total, well under 4 minutes -> ~10 RPM, safe.
# The with_retry_and_rate_limit decorator below adds a second layer of
# protection (enforced min-interval + exponential backoff on 429s), since
# this sleep alone doesn't help if the DAILY quota is already exhausted --
# in that case every call will keep 429ing regardless of spacing, and you
# need a fresh API key or to wait for the Pacific-time daily reset.
SLEEP_BETWEEN_QUESTIONS = 6  # seconds

gemini_client = GenAIClient(api_key=os.environ["GEMINI_API_KEY"])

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


def _clean_json_response(text: str) -> str:
    """Aggressively clean LLM output to extract valid JSON."""
    text = text.strip()

    # Remove markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    # Remove "json" prefix that sometimes appears inside fences
    text = text.removeprefix("json").strip()

    # Extract the JSON object between first { and last }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text


@with_retry_and_rate_limit(gemini_limiter, max_retries=4)
def judge_with_gemini(question: str, context: str, reference_answer: str, agent_answer: str) -> dict:
    """Independent judge call using Gemini -- a different model family than
    the Groq-based agent, specifically to avoid self-preference bias.

    Decorated with rate-limit enforcement + exponential backoff on 429s.
    Note: backoff only helps with per-minute (RPM) limits. If the DAILY
    quota is exhausted, every retry will also 429 -- check the Gemini
    console if this function starts failing on the very first call."""
    prompt = JUDGE_PROMPT_TEMPLATE.format(
        question=question,
        context=context,
        reference_answer=reference_answer,
        agent_answer=agent_answer,
    )
    try:
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=256,
            ),
        )
        raw = response.text.strip()

        # DEBUG: show first 100 chars of every judge response
        print(f"  [Judge] raw: {raw[:100]}...")

        cleaned = _clean_json_response(raw)
        result = json.loads(cleaned)

        # Validate and coerce types
        if "faithfulness" not in result or "correctness" not in result:
            raise ValueError(f"Missing keys: {list(result.keys())}")

        result["faithfulness"] = float(result["faithfulness"])
        result["correctness"] = float(result["correctness"])

        return result

    except Exception as e:
        # DEBUG: print the actual failure so you know what's wrong
        raw_preview = raw[:200] if "raw" in dir() else "N/A"
        print(f"  [Judge] FAILED: {type(e).__name__}: {str(e)[:120]}")
        print(f"  [Judge] raw preview: {raw_preview}")
        return {
            "faithfulness": None,
            "correctness": None,
            "reasoning": f"Judge call failed: {e}",
            "raw_preview": raw_preview,
        }


def compute_retrieval_precision(retrieved_chunks: list[dict], expected_source_files: list[str]) -> float:
    """Fraction of top-k retrieved chunks whose source_file is one of the
    expected source files for this question."""
    if not retrieved_chunks:
        return 0.0
    hits = sum(1 for c in retrieved_chunks if c["source_file"] in expected_source_files)
    return hits / len(retrieved_chunks)


def compute_hit_at_k(retrieved_chunks: list[dict], expected_source_files: list[str]) -> bool:
    """Whether AT LEAST ONE expected source file appears anywhere in the
    top-k retrieved chunks -- a looser, recall-oriented signal."""
    retrieved_files = {c["source_file"] for c in retrieved_chunks}
    return len(retrieved_files & set(expected_source_files)) > 0


def run_full_evaluation() -> list[dict]:
    with open(EVAL_SET_PATH, encoding="utf-8") as f:
        eval_set = json.load(f)

    # Load existing results keyed by id. A row only counts as "done" if it
    # has a REAL judge score -- earlier runs saved rows with the agent
    # answer but null faithfulness/correctness (judge failed at the time),
    # and those need the judge re-run, not a full skip.
    existing = {}
    if REPORT_PATH.exists():
        with open(REPORT_PATH, encoding="utf-8") as f:
            for r in json.load(f):
                existing[r["id"]] = r

    fully_done = {rid for rid, r in existing.items() if r.get("faithfulness") is not None}
    print(f"Resuming: {len(fully_done)} fully complete, "
          f"{len(existing) - len(fully_done)} need judge re-run, "
          f"{len(eval_set) - len(existing)} not started.")

    results = []
    for i, entry in enumerate(eval_set):
        rid = entry["id"]

        if rid in fully_done:
            results.append(existing[rid])
            continue

        print(f"[{i+1}/{len(eval_set)}] {rid}: {entry['question'][:60]}...")

        # Retrieval is local/free -- always recompute, cheap and simple.
        retrieved_chunks = retrieve_chunks(entry["question"], n_results=RETRIEVAL_K)
        precision = compute_retrieval_precision(retrieved_chunks, entry["expected_source_files"])
        hit = compute_hit_at_k(retrieved_chunks, entry["expected_source_files"])
        context_text = "\n\n".join(c["text"] for c in retrieved_chunks)

        # Reuse the existing agent answer if we already have one -- don't
        # re-burn Groq tokens on a question that was only the JUDGE's fault.
        if rid in existing and existing[rid].get("agent_answer"):
            agent_answer = existing[rid]["agent_answer"]
            latency = existing[rid].get("latency_seconds", 0)
            provider_used = existing[rid].get("agent_provider", "groq")
            print("  [Reuse] agent answer from previous run, re-judging only")
        else:
            start = time.time()
            agent_answer = ask(entry["question"], verbose=False)
            latency = round(time.time() - start, 2)
            provider_used = _last_provider_used["provider"]

        judged = judge_with_gemini(
            question=entry["question"],
            context=context_text,
            reference_answer=entry["reference_answer"],
            agent_answer=agent_answer,
        )

        results.append({
            "id": rid,
            "category": entry["category"],
            "question": entry["question"],
            "expected_source_files": entry["expected_source_files"],
            "retrieved_source_files": [c["source_file"] for c in retrieved_chunks],
            "retrieval_precision_at_k": precision,
            "hit_at_k": hit,
            "agent_answer": agent_answer,
            "agent_provider": provider_used,
            "reference_answer": entry["reference_answer"],
            "latency_seconds": latency,
            "faithfulness": judged.get("faithfulness"),
            "correctness": judged.get("correctness"),
            "judge_reasoning": judged.get("reasoning"),
            "judge_raw_preview": judged.get("raw_preview", ""),
        })

        # Write after EVERY question, not just at the end, so a mid-run
        # crash doesn't lose completed work.
        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        time.sleep(SLEEP_BETWEEN_QUESTIONS)

    return results


@pytest.fixture(scope="module")
def eval_results():
    """Runs the full evaluation exactly once, shared across all test
    functions below, since each run costs real API calls."""
    return run_full_evaluation()


def _valid_scores(results, key):
    return [r[key] for r in results if r[key] is not None]


def test_retrieval_precision_meets_threshold(eval_results):
    scores = [r["retrieval_precision_at_k"] for r in eval_results]
    avg = sum(scores) / len(scores)
    print(f"\nAverage retrieval precision@{RETRIEVAL_K}: {avg:.3f}")
    assert avg >= 0.3, f"Retrieval precision {avg:.3f} below minimum threshold 0.3"


def test_hit_rate_meets_threshold(eval_results):
    hits = sum(1 for r in eval_results if r["hit_at_k"])
    hit_rate = hits / len(eval_results)
    print(f"\nHit@{RETRIEVAL_K} rate: {hit_rate:.3f} ({hits}/{len(eval_results)})")
    assert hit_rate >= 0.5, f"Hit rate {hit_rate:.3f} below minimum threshold 0.5"


def test_faithfulness_meets_threshold(eval_results):
    scores = _valid_scores(eval_results, "faithfulness")
    assert scores, "No valid faithfulness scores returned by judge"
    avg = sum(scores) / len(scores)
    print(f"\nAverage faithfulness: {avg:.3f} (n={len(scores)})")
    assert avg >= 0.6, f"Faithfulness {avg:.3f} below minimum threshold 0.6"


def test_correctness_meets_threshold(eval_results):
    scores = _valid_scores(eval_results, "correctness")
    assert scores, "No valid correctness scores returned by judge"
    avg = sum(scores) / len(scores)
    print(f"\nAverage correctness: {avg:.3f} (n={len(scores)})")
    assert avg >= 0.5, f"Correctness {avg:.3f} below minimum threshold 0.5"


def test_latency_is_reasonable(eval_results):
    latencies = [r["latency_seconds"] for r in eval_results]
    avg = sum(latencies) / len(latencies)
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    print(f"\nAverage latency: {avg:.2f}s, p95: {p95:.2f}s")
    assert avg < 20, f"Average latency {avg:.2f}s exceeds 20s threshold"