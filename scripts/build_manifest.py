"""
build_manifest.py
Generates a manifest template mapping each processed paper to its category
and title. Auto-fills a guessed title from the extracted text; category is
left blank for manual fill-in since filenames don't reliably indicate it.
"""

import csv
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = Path("data/processed/manifest_template.csv")

VALID_CATEGORIES = ["RUL", "EEG", "meta-learning", "avalanche"]


def guess_title(md_text: str) -> str:
    """
    Pull a likely title from the extracted markdown: the first non-empty
    line, since pymupdf4llm usually renders the paper's title as the
    first heading/line on page 1.
    """
    for line in md_text.split("\n"):
        stripped = line.strip().lstrip("#").strip()
        if len(stripped) > 10:  # skip stray short/blank artifacts
            return stripped
    return "(title not detected — check manually)"


def build_manifest():
    md_files = sorted(PROCESSED_DIR.glob("*.md"))

    if not md_files:
        print(f"No .md files found in {PROCESSED_DIR.resolve()}")
        return

    rows = []
    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        rows.append({
            "filename": md_path.name,
            "guessed_title": guess_title(text),
            "category": "",   # fill manually: RUL / EEG / meta-learning / avalanche
            "notes": "",       # e.g. "own paper", "optional addition"
        })

    with open(MANIFEST_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "guessed_title", "category", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {MANIFEST_PATH}")
    print(f"Valid categories: {VALID_CATEGORIES}")
    print("Open the CSV, fill in 'category' for each row, then save as manifest.csv (remove _template).")


if __name__ == "__main__":
    build_manifest()