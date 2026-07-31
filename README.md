# RAG Agent Evaluator

**A RAG evaluation framework that documents what actually breaks, not just what works.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://rag-agent-evaluator-k9rc2tpp3f5cq25rjrn3ea.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](tests/test_eval.py)

**[🔴 Live Demo](https://rag-agent-evaluator-k9rc2tpp3f5cq25rjrn3ea.streamlit.app/)** · **[📋 Debugging Log](DEBUGGING_LOG.md)** · **[🧪 Eval Harness](tests/test_eval.py)**

---

## What this is

A RAG pipeline (Groq agent, cross-model Gemini judge, ChromaDB + MiniLM retrieval) evaluated over 24 academic papers spanning avalanche detection, EEG emotion recognition, meta-learning, and predictive maintenance — 40 hand-verified questions, including 8 designed to be unanswerable.

Most RAG portfolio projects stop at "here are my final metrics." This one instead asks: **when it's wrong, why is it wrong** — and answers that with evidence, not guesses. Five specific findings below, each traced to a root cause and independently verified, not just asserted.

## Results

| Metric | Score | Threshold |
|---|---|---|
| Retrieval Precision@5 | **0.537** | ≥ 0.30 ✅ |
| Hit@5 | **0.844** (27/32) | ≥ 0.50 ✅ |
| Faithfulness (Gemini judge) | **0.725** | ≥ 0.60 ✅ |
| Correctness | **0.506** | ≥ 0.50 ✅ |
| Citation Accuracy | **90.6%** | ≥ 70% ✅ |
| Avg / p95 Latency | 4.53s / 19.52s | < 20s / < 30s ✅ |
| Unanswerable questions correctly refused | **6/8** | — |

*Correctness sits closer to its threshold than the other metrics deliberately reported as-is — Finding #1 and #4 below explain the specific, traceable reason why, rather than smoothing it over.*

## Five findings

**1. Retrieval can miss the answer even when it retrieves the right paper.**
For *"What is the F1 score of the FSVM model with YCbCr colour space?"*, dense retrieval pulled 4 of 5 chunks from the correct paper — but never surfaced the one sentence with the actual answer (0.87). The agent answered 0.80 instead, from an adjacent sentence about a different kernel, at full self-rated confidence (1.0). The independent judge correctly scored this 0.0 faithfulness.

**2. Same-model judging inflates scores — measured, not cited from a paper.**
Re-judged a 10-question sample with Groq (same family as the agent) instead of Gemini. Faithfulness inflated by **+0.220**. Correctness moved far less (+0.040) — it's graded against an external reference answer, giving the judge something objective to anchor to regardless of which model judges; faithfulness is more subjective and easier to rationalize in the judge's own favor.

**3. Self-rated confidence doesn't separate hallucination from correct refusal.**
Tested a self-rated confidence score against judge faithfulness across all 40 questions. It failed to distinguish a genuine hallucination (0.0 confidence) from several *correct* refusals on unanswerable questions (also 0.0) — identical values, no threshold could split them. Scores also clustered at round numbers (0, 0.2, 0.5, 0.8, 1.0) rather than behaving as a continuous probability. Documented as a negative finding, not shipped as a refusal gate.

**4. One category has perfect retrieval but the lowest correctness of any category.**
Avalanche/Environmental Sensing: hit@5 = 1.0, citation accuracy = 1.0, correctness = 0.167 — the lowest of any category. Root-caused by inspecting the actual retrieved chunk text: not a garbled extraction (ruled out directly), but dense embeddings ranking a table-adjacent answer sentence below several nearby sentences discussing similar-but-different numbers.

**5. Built and verified a fix for Finding #1 — scoped honestly, not oversold.**
Built a standalone hybrid retrieval module (dense + BM25, Reciprocal Rank Fusion) and tested it on the exact Finding #1 case. The correct chunk — absent from dense-only retrieval's top 5 — was recovered at rank 5, and the agent then answered 0.87 correctly. Full pipeline integration and a 32-question before/after re-run were scoped but not completed given the timeline — reported here as verified-on-one-case, not a measured pipeline-wide improvement.

*Full process — every debugging episode, including two reversed decisions and one caught mid-build — in [DEBUGGING_LOG.md](DEBUGGING_LOG.md).*

## Architecture

```
Question → Groq Agent (llama-3.3-70b-versatile, tool-calling)
              ↓ retrieve_chunks tool
         ChromaDB (dense, MiniLM) + BM25 (hybrid module, standalone)
              ↓
         Answer + citations + self-rated confidence
              ↓
Gemini Judge (cross-model family) → faithfulness + correctness
```

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Agent | Groq, `llama-3.3-70b-versatile` | Fast, free-tier sufficient for one clean eval run/day |
| Judge | Gemini, `gemini-flash-lite-latest` | Different model family — eliminates same-model self-preference bias (Finding #2) |
| Embeddings | `sentence-transformers` (MiniLM-L6-v2) | Local, free |
| Vector store | ChromaDB (persistent) | Zero-cost, local-first |
| Extraction | PyMuPDF (`pymupdf4llm`), column-aware | Preserves reading order in multi-column papers |
| Hybrid retrieval | BM25 + dense, RRF fusion | Standalone module fixing Finding #1's failure mode |
| Testing | pytest, incremental-save eval harness | Regression protection, resumable on interruption |
| Frontend | Streamlit | Live demo, cached suggested questions, session-capped live queries |

A DeepSeek fallback was built for Groq's rate limits, then **removed** — the actual token math showed one clean 32-question run fits inside Groq's free daily budget, and repeated debugging runs (not genuine need) caused the earlier quota exhaustion. Chose not to spend real money solving a problem caching and scheduling already solved for free. Full reasoning in the debugging log.

## Repo structure

```
src/          agent, cache, confidence, citation accuracy, rate limiter, hybrid retrieval
analysis/     Phase 3 scripts — refusal threshold, bias check, category breakdown
scripts/      corpus build/ingest pipeline
tests/        pytest eval harness (40 questions)
app.py        Streamlit demo (Ask / Evaluate / Findings tabs)
eval_report.json   full per-question results
```

## Run it locally

```bash
git clone https://github.com/Samiya973/rag-agent-evaluator.git
cd rag-agent-evaluator
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# .env with GROQ_API_KEY and GEMINI_API_KEY

python -m pytest tests\test_eval.py -v -s     # run the eval suite
streamlit run app.py                           # run the demo
```

## What's next

- Full hybrid-retrieval integration + 32-question before/after re-run (Finding #5)
- Calibrated confidence scoring (Finding #3's negative result as the starting point)
- Expand the unanswerable-question set beyond 8 for a more robust refusal threshold

---

Built by [Samiya Kamal](https://linkedin.com/in/samiya-kamal-8231582a1) — B.Tech AI, Aligarh Muslim University.