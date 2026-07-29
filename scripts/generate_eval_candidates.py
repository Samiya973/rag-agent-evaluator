"""
generate_eval_candidates.py
Drafts candidate eval questions grounded in each paper's Abstract/Results/
Conclusion sections (the sections most likely to contain specific,
verifiable facts). Groq generates the draft; you verify each one against
the cited evidence snippet before trusting it as ground truth -- this
script does NOT replace human verification, it makes verification fast
instead of requiring a full re-read.
"""

import os
import json
import csv
import time
from pathlib import Path
from collections import defaultdict

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CHUNKS_PATH = Path("data/processed/chunks.json")
MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_PATH = Path("eval_set_draft.json")

GROQ_MODEL = "llama-3.3-70b-versatile"
KEY_SECTIONS = {"abstract", "results", "conclusion", "conclusions", "discussion"}
QUESTIONS_PER_PAPER = 2  # keep low per paper; spread across multiple papers per category instead

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def clean_section_name(section: str) -> str:
    import re
    cleaned = re.sub(r"[\*_]", "", section)
    cleaned = re.sub(r"^\d+(\.\d+)*\.?\s*", "", cleaned)
    return cleaned.strip().lower()


def get_key_text_per_paper() -> dict:
    """source_file -> concatenated Abstract/Results/Conclusion text (capped)."""
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)

    by_paper = defaultdict(list)
    for c in chunks:
        if clean_section_name(c["section"]) in KEY_SECTIONS:
            by_paper[c["source_file"]].append(c["text"])

    return {
        paper: " ".join(texts)[:2500]  # cap context length per paper
        for paper, texts in by_paper.items()
    }


def load_manifest_by_category() -> dict:
    by_cat = defaultdict(list)
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            filename = row["filename"].replace(".pdf", ".md")
            by_cat[row["category"]].append(filename)
    return by_cat


GENERATION_PROMPT = """You are drafting evaluation questions for a RAG system test set.
Below is text (Abstract/Results/Conclusion) from an academic paper.

Generate exactly {n} question-answer pairs STRICTLY grounded in this text.
Rules:
- Questions must be answerable ONLY from the text below, with a specific factual or conceptual answer.
- At least one question should target a specific number/metric if the text contains one (RMSE, accuracy, F1, etc.).
- The reference_answer must be a short, accurate paraphrase -- NOT a direct quote.
- The evidence field must be a SHORT verbatim excerpt (under 15 words) from the text that supports the answer, so a human can quickly verify it.
- Do NOT invent facts not present in the text.

Output ONLY valid JSON, no markdown fences, no preamble. Format:
[{{"question": "...", "reference_answer": "...", "evidence": "..."}}, ...]

TEXT:
{text}
"""


def generate_for_paper(paper_name: str, text: str, n: int = QUESTIONS_PER_PAPER) -> list[dict]:
    if not text.strip():
        return []
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": GENERATION_PROMPT.format(n=n, text=text)}],
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        # strip accidental markdown fences if the model adds them anyway
        raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(raw)
    except Exception as e:
        print(f"  FAILED for {paper_name}: {e}")
        return []


def build_draft():
    key_texts = get_key_text_per_paper()
    by_category = load_manifest_by_category()

    all_entries = []
    entry_id = 1

    for category, papers in sorted(by_category.items()):
        # pick up to 3 papers per category to spread questions across, not just paper #1
        sample_papers = [p for p in papers if p in key_texts][:3]
        print(f"\n{category}: generating from {sample_papers}")

        for paper in sample_papers:
            candidates = generate_for_paper(paper, key_texts[paper])
            for c in candidates:
                all_entries.append({
                    "id": f"eval_{entry_id:03d}",
                    "category": category,
                    "question_type": "single_paper",
                    "question": c.get("question", ""),
                    "reference_answer": c.get("reference_answer", ""),
                    "evidence": c.get("evidence", ""),
                    "expected_source_files": [paper],
                    "verified": False,  # YOU flip this to true after checking
                })
                entry_id += 1
            time.sleep(1)  # gentle on Groq rate limits

    OUTPUT_PATH.write_text(json.dumps(all_entries, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_entries)} draft entries to {OUTPUT_PATH}")
    print("Next: verify each entry's 'evidence' snippet against the source, "
          "fix anything wrong, set verified=true, then trim/curate down to ~20.")


if __name__ == "__main__":
    build_draft()