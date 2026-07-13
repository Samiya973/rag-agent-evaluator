"""
extract.py
Extracts clean, correctly-ordered text from the PDF corpus in data/papers/
and writes one .md file per paper into data/processed/.

Two-column IEEE layout is handled by pymupdf4llm.to_markdown(), which
detects column boundaries geometrically rather than relying on raw
content-stream order (which interleaves columns incorrectly).
"""

import pymupdf4llm
from pathlib import Path
from collections import Counter

PAPERS_DIR = Path("data/papers")
PROCESSED_DIR = Path("data/processed")


def extract_paper(pdf_path: Path) -> str:
    """Extract markdown text from a single PDF, in correct reading order."""
    md_text = pymupdf4llm.to_markdown(str(pdf_path))
    return md_text


def strip_repeated_lines(text: str, min_repeats: int = 3) -> str:
    """
    Remove lines that repeat near-identically across the document —
    typically running headers/footers (journal name, page numbers,
    conference banners) rather than real content.
    """
    lines = text.split("\n")

    # Normalize for comparison: strip whitespace, collapse page-number-like
    # lines (e.g. "Page 3", "3", "IEEE IMPACT 2026") so near-duplicates match
    def normalize(line: str) -> str:
        stripped = line.strip()
        # collapse any line that's mostly digits (likely a page number)
        if stripped.isdigit():
            return "<PAGE_NUM>"
        return stripped.lower()

    normalized_counts = Counter(normalize(l) for l in lines if l.strip())

    cleaned_lines = []
    for line in lines:
        norm = normalize(line)
        # drop lines that are empty-normalized artifacts or repeat 3+ times
        if norm == "<PAGE_NUM>":
            continue
        if normalized_counts[norm] >= min_repeats and len(norm) > 0:
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def process_all_papers():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(PAPERS_DIR.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDFs found in {PAPERS_DIR.resolve()}")
        return

    print(f"Found {len(pdf_files)} PDFs. Extracting...\n")

    for pdf_path in pdf_files:
        try:
            raw_md = extract_paper(pdf_path)
            cleaned_md = strip_repeated_lines(raw_md)

            out_path = PROCESSED_DIR / f"{pdf_path.stem}.md"
            out_path.write_text(cleaned_md, encoding="utf-8")

            print(f"  OK   {pdf_path.name} -> {out_path.name} "
                  f"({len(cleaned_md)} chars)")
        except Exception as e:
            print(f"  FAIL {pdf_path.name}: {e}")

    print("\nDone. Now manually spot-check 2-3 outputs against the "
          "original PDFs for paragraph integrity and column order "
          "before moving to chunking.")


if __name__ == "__main__":
    process_all_papers()