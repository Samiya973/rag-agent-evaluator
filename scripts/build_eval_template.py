"""
build_eval_template.py
Generates a template for eval_set.json -- pre-fills structure and category
distribution, but the actual questions and reference answers must be
hand-written by someone who has read the papers (that's you, not me --
I haven't read your corpus, only retrieved snippets from it).
"""

import csv
import json
from pathlib import Path
from collections import defaultdict

MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_PATH = Path("eval_set_template.json")

QUESTIONS_PER_CATEGORY = 5
CROSS_CATEGORY_QUESTIONS = 5


def load_papers_by_category() -> dict:
    by_category = defaultdict(list)
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            filename = row["filename"].replace(".pdf", ".md")
            by_category[row["category"]].append(filename)
    return by_category


def build_template():
    by_category = load_papers_by_category()
    eval_entries = []
    entry_id = 1

    for category, papers in sorted(by_category.items()):
        for _ in range(QUESTIONS_PER_CATEGORY):
            eval_entries.append({
                "id": f"eval_{entry_id:03d}",
                "category": category,
                "question_type": "single_paper",  # or "cross_paper" -- see guidance below
                "question": "",  # TODO: write a real question about this category
                "reference_answer": "",  # TODO: short, correct answer in your own words
                "expected_source_files": [],  # TODO: which paper(s) should this retrieve from? (filenames from this category, see 'available_papers')
                "available_papers": papers,  # reference list -- not used by the harness, just for you while writing
            })
            entry_id += 1

    for _ in range(CROSS_CATEGORY_QUESTIONS):
        eval_entries.append({
            "id": f"eval_{entry_id:03d}",
            "category": "cross-category",
            "question_type": "cross_paper",
            "question": "",
            "reference_answer": "",
            "expected_source_files": [],
            "available_papers": "any category",
        })
        entry_id += 1

    OUTPUT_PATH.write_text(json.dumps(eval_entries, indent=2), encoding="utf-8")
    print(f"Wrote {len(eval_entries)} template entries to {OUTPUT_PATH}")
    print(f"  {QUESTIONS_PER_CATEGORY} per category x {len(by_category)} categories = "
          f"{QUESTIONS_PER_CATEGORY * len(by_category)} single-paper questions")
    print(f"  + {CROSS_CATEGORY_QUESTIONS} cross-category questions")
    print(f"\nNext: open {OUTPUT_PATH}, fill in question/reference_answer/"
          f"expected_source_files for each entry, then save as eval_set.json "
          f"(remove the 'available_papers' hint field once done).")


if __name__ == "__main__":
    build_template()