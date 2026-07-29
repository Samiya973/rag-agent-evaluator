"""
src/citation_accuracy.py

Checks whether the papers the agent CITES in its answer actually match the
papers that were RETRIEVED for that question. Catches citation hallucination:
an answer that sounds well-sourced but cites a paper that was never pulled.

Relies on the exact citation format your SYSTEM_PROMPT already enforces:
    (source: <filename>, section: <section>)
This is regex extraction against a known, consistent format -- not fuzzy
NLP matching -- because the agent has been instructed to always cite this way.
"""

import re

# Matches up to the literal ", section:" boundary your SYSTEM_PROMPT
# guarantees, instead of stopping at any comma or paren -- your corpus
# filenames themselves contain parentheses (e.g. "2)Avalanche mapping
# using Deep learing(1999).md"), which broke a naive [^,)]+ pattern.
CITATION_PATTERN = re.compile(r"source:\s*(.*?)\s*,\s*section:", re.IGNORECASE)


def _normalize(filename: str) -> str:
    """Strip .md extension and surrounding whitespace/quotes so citations
    missing the extension (a real inconsistency in the agent's output)
    still match correctly against retrieved_source_files."""
    f = filename.strip().strip('"').strip("'")
    if f.lower().endswith(".md"):
        f = f[:-3]
    return f.lower()


def extract_cited_sources(answer: str) -> list[str]:
    """Pulls every filename cited in the answer, in (source: X, section: Y)
    format. Deduped, preserving first-seen order -- citing the same correct
    paper three times shouldn't count as three separate accuracy events."""
    matches = CITATION_PATTERN.findall(answer)
    seen = []
    for m in matches:
        m = m.strip()
        if m and m not in seen:
            seen.append(m)
    return seen


def citation_accuracy(answer: str, retrieved_source_files: list[str]) -> dict:
    """
    Returns:
        {
            "accuracy": float or None,   # fraction of citations that were actually retrieved
            "cited": list[str],          # what the agent cited (deduped, original form)
            "hallucinated": list[str],   # cited but NOT in retrieved_source_files
        }
    accuracy is None if the agent made no citations at all -- that's a
    different failure mode (not citing) from citing the wrong thing, and
    they shouldn't be averaged together silently.
    """
    cited = extract_cited_sources(answer)

    if not cited:
        return {"accuracy": None, "cited": [], "hallucinated": []}

    retrieved_normalized = {_normalize(f) for f in retrieved_source_files}
    hallucinated = [c for c in cited if _normalize(c) not in retrieved_normalized]
    correct_count = len(cited) - len(hallucinated)

    return {
        "accuracy": correct_count / len(cited),
        "cited": cited,
        "hallucinated": hallucinated,
    }