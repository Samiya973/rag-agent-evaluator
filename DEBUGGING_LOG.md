# Debugging Log

Real episodes from building this project, kept for interview reference.

**1. Gemini judge model chase.** `gemini-2.0-flash-lite` → free quota silently
set to 0. `gemini-2.5-flash-lite` → 404, deprecated for new users. Fixed by
querying the API directly for models actually available to the key, landed
on `gemini-flash-lite-latest` (auto-updating alias, won't break on the next
model cycle).

**2. PowerShell env var shadowing.** Rotated Gemini API keys but kept getting
429s from the *old* key. Cause: `load_dotenv()` doesn't override an env var
already set in the terminal session. Fixed with `load_dotenv(override=True)`.

**3. Resume-logic bug.** Eval harness treated "row exists in report" as "row
is done," so it silently skipped re-running the judge on 32 rows that had
agent answers but null judge scores from earlier failures. Fixed to check
for a real judge score, not just presence.

**4. DeepSeek fallback: built, then reversed.** Added a paid fallback for
Groq rate limits; top-up cost was real money on a student budget. Token math
showed one clean 32-question run fits Groq's free daily budget — the actual
problem was re-running debug attempts, not needing more quota. Removed the
paid dependency, kept the reasoning.

**5. Citation regex bug.** Corpus filenames contain literal parentheses
(`2)Avalanche mapping...(1999).md`), which broke a naive comma/paren-based
regex. Caught via a standalone test before trusting the metric, fixed to
match the guaranteed `, section:` boundary instead.

**6. Confidence miscalibration finding.** Self-rated confidence failed to
separate a real hallucination (eval_unans_006, 0.0) from correct refusals
(also 0.0) — identical values, unsplittable by any threshold. Documented as
a negative finding, not shipped as a refusal gate.

**7. Same-model judge bias, measured.** Re-judged 10 questions with Groq
(same family as agent) vs Gemini: +0.220 faithfulness inflation.

**8. Avalanche retrieval failure, traced precisely.** Perfect hit@5 and
citation accuracy, lowest correctness (0.167) of any category. Inspected the
actual retrieved chunk text: not garbled extraction — the correct sentence
existed cleanly elsewhere in the document but was never retrieved. Built
hybrid dense+BM25 retrieval, verified it recovers the missing chunk and the
agent then answers correctly.

**9. Streamlit hardening.** Unescaped corpus HTML tags (`<sup>`) risked
breaking page layout — fixed with `html.escape()`. Fake cache-status badge
(guessed from question text) replaced with the real cache-hit flag. Stacked
bar chart implied a false "combined score" for two independent metrics —
switched to grouped Altair bars. p95 latency disagreed between pytest
(19.52s) and pandas `.quantile()` (18.49s) on identical data — unified to
one method. Live-query cap was checked *after* the API call, defeating its
purpose — moved the check before the call.

**10. PDF-upload scope decision.** Considered full corpus-style upload;
rejected — would require session-isolated indexing and abandons the fixed,
measured corpus that the whole eval framework depends on. Built a scoped,
clearly-labeled experimental version instead: simple extraction, in-memory,
separate query cap.