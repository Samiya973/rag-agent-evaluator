"""
chunk.py
Splits extracted markdown papers into retrieval-sized chunks.

Strategy: section-aware first (split on markdown headers that
pymupdf4llm detected from font size), since a question like "what was
the RMSE improvement" should retrieve the Results section specifically,
not a random 200-word window. Falls back to fixed-size sliding-window
chunking for papers where header detection didn't produce enough
sections (formatting varies across 24 papers from different journals).

Output: one combined data/processed/chunks.json containing all chunks
with metadata (source file, section title, category).
"""

import json
import re
import csv
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
MANIFEST_PATH = Path("data/processed/manifest.csv")
OUTPUT_PATH = Path("data/processed/chunks.json")

MAX_WORDS = 140   # kept under all-MiniLM-L6-v2's ~256 token limit
                  # (words are an approximation for tokens — see flag below)
OVERLAP_WORDS = 40
MIN_HEADERS_FOR_SECTION_MODE = 3

EXCLUDED_SECTIONS = {
    "references", "acknowledgments", "acknowledgements",
    "orcid", "disclosure statement", "data availability statement",
    "article history", "supplementary material", "conflict of interest",
    "funding",
}


def is_excluded_section(section_title: str) -> bool:
    """
    Check if a section should be dropped (citations/metadata, not content).
    Strips markdown bold/italic markers and leading numbering (e.g. '6. ')
    before comparing, since headers come through as '**6. Conclusion**' or
    '**_2.1. Study area_**'.
    """
    cleaned = re.sub(r"[\*_]", "", section_title)          # strip ** and _
    cleaned = re.sub(r"^\d+(\.\d+)*\.?\s*", "", cleaned)     # strip "6. " / "2.1. "
    cleaned = cleaned.strip().lower()
    return cleaned in EXCLUDED_SECTIONS

def load_manifest() -> dict:
    """filename -> category, so every chunk carries its category."""
    if not MANIFEST_PATH.exists():
        print(f"Warning: {MANIFEST_PATH} not found, chunks will have no category.")
        return {}
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return {row["filename"].replace(".pdf", ".md"): row["category"]
                for row in csv.DictReader(f)}


def split_into_sections(md_text: str) -> list[tuple[str, str]]:
    """
    Split on markdown headers (# / ## / ###). Returns list of
    (section_title, section_text) tuples. If fewer than
    MIN_HEADERS_FOR_SECTION_MODE headers are found, returns a single
    ("full_text", whole_document) tuple, signalling fallback mode.
    """
    header_pattern = re.compile(r"^(#{1,6})\s+(.*)", re.MULTILINE)
    headers = list(header_pattern.finditer(md_text))

    if len(headers) < MIN_HEADERS_FOR_SECTION_MODE:
        return [("full_text", md_text)]

    sections = []
    for i, match in enumerate(headers):
        title = match.group(2).strip()
        start = match.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(md_text)
        body = md_text[start:end].strip()
        if body:
            sections.append((title, body))
    return sections


def sliding_window_chunk(text: str, max_words: int = MAX_WORDS,
                          overlap: int = OVERLAP_WORDS) -> list[str]:
    """Split text into overlapping word-count windows."""
    words = text.split()
    if len(words) <= max_words:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = start + max_words
        chunks.append(" ".join(words[start:end]))
        start += max_words - overlap
    return chunks


def chunk_all_papers():
    manifest = load_manifest()
    md_files = sorted(PROCESSED_DIR.glob("*.md"))
    md_files = [f for f in md_files if f.name != "manifest_template.csv"]

    all_chunks = []
    section_mode_count = 0
    fallback_mode_count = 0

    for md_path in md_files:
        text = md_path.read_text(encoding="utf-8")
        category = manifest.get(md_path.name, "")
        sections = split_into_sections(text)

        if len(sections) == 1 and sections[0][0] == "full_text":
            fallback_mode_count += 1
        else:
            section_mode_count += 1

        for section_idx, (section_title, section_text) in enumerate(sections):
            if is_excluded_section(section_title):
                continue
            sub_chunks = sliding_window_chunk(section_text)
            for i, chunk_text in enumerate(sub_chunks):
                all_chunks.append({
                    "chunk_id": f"{md_path.stem}__s{section_idx}__c{i}",
                    "source_file": md_path.name,
                    "category": category,
                    "section": section_title,
                    "word_count": len(chunk_text.split()),
                    "text": chunk_text,
                })

    OUTPUT_PATH.write_text(json.dumps(all_chunks, indent=2), encoding="utf-8")

    print(f"Papers in section mode (header-based): {section_mode_count}")
    print(f"Papers in fallback mode (no reliable headers): {fallback_mode_count}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Written to {OUTPUT_PATH}")


if __name__ == "__main__":
    chunk_all_papers()