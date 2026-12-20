"""
app.py
Streamlit demo for rag-agent-evaluator — polished frontend version.

Three tabs:
  1. Ask       -- live agent + retrieval, cached, graceful fallback on quota errors
  2. Evaluate  -- real numbers from eval_report.json
  3. Findings  -- the 5 investigated, evidence-backed findings

Run: streamlit run app.py
"""

import json
import html
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import altair as alt
import numpy as np
import fitz  # PyMuPDF
from dotenv import load_dotenv

load_dotenv(override=True)

# Defensive: Streamlit Community Cloud's docs say secrets set in the
# dashboard are also exposed as os.environ vars automatically, but this
# has been reported as inconsistent in practice. Explicitly bridge
# st.secrets -> os.environ here, BEFORE importing src.agent (which reads
# os.environ["GROQ_API_KEY"] at import time to build its client).
#
# Wrapped in try/except: st.secrets throws StreamlitSecretNotFoundError
# if NO secrets store exists at all (not just "key missing") -- this
# happens locally, where secrets are meant to come from .env instead,
# and shouldn't crash the whole app on import either way.
try:
    if hasattr(st, "secrets"):
        for key in ("GROQ_API_KEY", "GEMINI_API_KEY", "DEEPSEEK_API_KEY"):
            if key not in os.environ and key in st.secrets:
                os.environ[key] = st.secrets[key]
except Exception:
    pass  # no secrets store configured -- fall through to .env / already-set env vars

from src.agent import ask, retrieve_chunks, embed_model, groq_client, GROQ_MODEL
from src.confidence import rate_confidence
from src.cache import cached_call, get_cached
import traceback

from groq import NotFoundError, RateLimitError

from src.config import DEMO_CACHE_MODEL
# ---------- Page Config ----------
st.set_page_config(
    page_title="RAG Agent Evaluator",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

REPORT_PATH = Path("eval_report.json")

SUGGESTED_QUESTIONS = [
    "What is the F1 score of the FSVM model with YCbCr colour space?",
    "How many engines were in the NASA CMAPSS dataset?",
    "What is the classification accuracy for low/high arousal in the EEG study?",
    "How many fewshot image classification benchmarks does the MAML approach lead to state-of-the-art performance on?",
]
MODEL_NOTE = (
    "The evaluation results and findings were measured with Llama 3.3 70B, which Groq "
    "retired on 16 Aug 2026. New questions typed into the live demo use gpt-oss-120b. "
    "Re-running the evaluation on the new model is future work."
)
# ---------- Custom CSS ----------
st.markdown("""
<style>
    .main .block-container { padding-top: 2rem; padding-bottom: 3rem; }
    .app-header {
        background: linear-gradient(135deg, #0d9488 0%, #134e4a 100%);
        padding: 2rem; border-radius: 1rem; color: white; margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .app-header h1 { margin: 0; font-size: 2.2rem; font-weight: 700; }
    .app-header p { margin: 0.5rem 0 0 0; opacity: 0.9; font-size: 1.1rem; }
    .metric-card {
        background: white; border: 1px solid #e0e0e0; border-radius: 0.75rem;
        padding: 1.25rem; text-align: center; box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #1f2937; }
    .metric-label {
        font-size: 0.85rem; color: #6b7280; margin-top: 0.25rem;
        text-transform: uppercase; letter-spacing: 0.05em;
    }
    .source-card {
        background: #fafafa; border-left: 4px solid #0d9488;
        border-radius: 0 0.5rem 0.5rem 0; padding: 1rem; margin: 0.5rem 0;
    }
    .source-header { font-weight: 600; color: #4b5563; font-size: 0.9rem; margin-bottom: 0.5rem; }
    .source-text { color: #6b7280; font-size: 0.9rem; line-height: 1.5; }
    .finding-card {
        background: white; border: 1px solid #e5e7eb; border-radius: 0.75rem;
        padding: 1.5rem; margin: 1rem 0; box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .finding-number {
        display: inline-flex; align-items: center; justify-content: center;
        width: 2rem; height: 2rem; background: linear-gradient(135deg, #0d9488, #134e4a);
        color: white; border-radius: 50%; font-weight: 700; margin-right: 0.75rem;
    }
    .finding-title { font-size: 1.1rem; font-weight: 600; color: #1f2937; }
    .confidence-high { color: #10b981; font-weight: 600; }
    .confidence-med { color: #f59e0b; font-weight: 600; }
    .confidence-low { color: #ef4444; font-weight: 600; }
    .answer-box {
        background: linear-gradient(135deg, #f0fdfa 0%, #ccfbf1 100%);
        border: 1px solid #5eead4; border-radius: 0.75rem; padding: 1.5rem;
        font-size: 1.1rem; line-height: 1.6; color: #134e4a;
    }
    .error-box {
        background: #fef2f2; border: 1px solid #fecaca; border-radius: 0.75rem;
        padding: 1.25rem; color: #991b1b;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
    .stTabs [data-baseweb="tab"] { font-size: 1rem; font-weight: 500; padding: 1rem 0; }
</style>
""", unsafe_allow_html=True)


# ---------- Helpers ----------

@st.cache_data
def load_report():
    if not REPORT_PATH.exists():
        return None
    with open(REPORT_PATH, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


def _model_for(question: str) -> str:
    """Suggested questions are answered from the bundled demo cache, which holds
    answers from the model used in the original evaluation. Everything else goes
    to the live model."""
    if question in SUGGESTED_QUESTIONS and get_cached("groq", DEMO_CACHE_MODEL, question) is not None:
        return DEMO_CACHE_MODEL
    return GROQ_MODEL


def answered_by(question: str) -> str:
    if _model_for(question) == DEMO_CACHE_MODEL:
        return "Llama 3.3 70B (saved answer from the original evaluation run)"
    return f"{GROQ_MODEL} (live)"


def cached_ask(question: str):
    """Returns (answer, was_cache_hit): the real cache status, not a guess."""
    return cached_call("groq", _model_for(question), question, lambda: ask(question, verbose=False))


def cached_confidence(question: str, context: str, answer: str):
    result, _ = cached_call(
        "groq-confidence", _model_for(question), f"{question}||{answer}",
        lambda: rate_confidence(question, context, answer),
    )
    return result


def safe_ask_flow(question: str):
    """Returns (answer, chunks, confidence, was_cached, error_message).

    Enforces a per-session cap on live (non-cached) queries, so one visitor
    cannot burn the shared daily quota. Cached questions cost nothing and do
    not count against the cap. The cache is checked BEFORE calling the API,
    because checking afterwards would spend the quota either way."""
    MAX_LIVE_QUERIES_PER_SESSION = 5

    if "live_query_count" not in st.session_state:
        st.session_state.live_query_count = 0

    already_cached = get_cached("groq", _model_for(question), question) is not None

    if not already_cached and st.session_state.live_query_count >= MAX_LIVE_QUERIES_PER_SESSION:
        return None, None, None, None, (
            "You've reached the live-query limit for this session "
            f"({MAX_LIVE_QUERIES_PER_SESSION} new questions). This protects "
            "shared API quota for other visitors. Try one of the suggested "
            "questions above (instant, no limit), or refresh the page to reset."
        )

    try:
        answer, was_cached = cached_ask(question)
        if not was_cached:
            st.session_state.live_query_count += 1

        chunks = retrieve_chunks(question, n_results=5)
        context = "\n\n".join(c["text"] for c in chunks)
        confidence = cached_confidence(question, context, answer)
        return answer, chunks, confidence, was_cached, None
    except RateLimitError:
        return None, None, None, None, (
            "The shared API quota is used up for now. Try one of the suggested "
            "questions above, which are saved and need no API, or try again later."
        )
    except NotFoundError:
        traceback.print_exc()
        return None, None, None, None, (
            "The configured language model is not available. This is a problem "
            "with the demo, not a rate limit. Suggested questions still work. "
            "(Technical detail: NotFoundError)"
        )
    except Exception as e:
        traceback.print_exc()
        return None, None, None, None, (
            f"Something went wrong while answering ({type(e).__name__}). "
            "Try a suggested question, or try again shortly."
        )


def confidence_class(score):
    if score is None:
        return ""
    if score >= 0.8:
        return "confidence-high"
    elif score >= 0.5:
        return "confidence-med"
    return "confidence-low"


def confidence_emoji(score):
    if score is None:
        return "○"
    if score >= 0.8:
        return "🟢"
    elif score >= 0.5:
        return "🟡"
    return "🔴"


def percentile_matching_pytest(values, pct):
    """Matches test_eval.py's exact percentile method (sorted-index, no
    interpolation) instead of pandas' .quantile(), which interpolates and
    silently produces a different number for the same data -- e.g. this
    method gives p95=19.52s on the baseline data where pandas' .quantile
    gives 18.49s for the identical latencies. One method, used everywhere,
    so the number in the README/pytest output and the number in the live
    demo always agree."""
    sorted_vals = sorted(values)
    idx = min(int(len(sorted_vals) * pct), len(sorted_vals) - 1)
    return sorted_vals[idx]


# ---------- "Try your own PDF" helpers (experimental, separate from the
# measured 24-paper pipeline above -- simple extraction, in-memory only,
# not persisted, not evaluated) ----------

def extract_pdf_text_simple(uploaded_file):
    """Plain text extraction per page. Deliberately NOT the column-aware
    pymupdf4llm pipeline used for the real corpus -- this is a lightweight,
    good-enough extraction for a one-off experimental upload, not something
    meant to match the rigor of the measured evaluation."""
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    pages = []
    for page_num, page in enumerate(doc, 1):
        text = page.get_text()
        if text.strip():
            pages.append((page_num, text))
    doc.close()
    return pages


def chunk_pdf_pages(pages, words_per_chunk=300, max_chunks=50):
    """Simple fixed-size word chunking, no section-awareness -- capped at
    50 chunks so an oversized upload can't blow up embedding time/cost."""
    chunks = []
    for page_num, text in pages:
        words = text.split()
        for i in range(0, len(words), words_per_chunk):
            chunk_text = " ".join(words[i:i + words_per_chunk])
            if chunk_text.strip():
                chunks.append({"page": page_num, "text": chunk_text})
    return chunks[:max_chunks]


def find_top_pdf_chunks(question, chunks, embeddings, k=3):
    """Cosine similarity, computed directly -- no vector DB, this is
    entirely in-memory and dies with the session, by design."""
    q_emb = embed_model.encode([question], convert_to_numpy=True)[0]
    sims = [
        float(np.dot(q_emb, e) / (np.linalg.norm(q_emb) * np.linalg.norm(e) + 1e-8))
        for e in embeddings
    ]
    top_idx = np.argsort(sims)[::-1][:k]
    return [chunks[i] for i in top_idx]


def ask_about_pdf(question, top_chunks):
    """Single direct completion, not the tool-calling loop -- we already
    have the context, no need for the agent to decide whether to retrieve."""
    context = "\n\n".join(f"[Page {c['page']}]\n{c['text']}" for c in top_chunks)
    prompt = (
        "Answer the question using ONLY the context below, extracted from a "
        "user-uploaded PDF. Cite the page number for your answer. If the "
        "context doesn't contain the answer, say so explicitly instead of guessing.\n\n"
        f"CONTEXT:\n{context}\n\nQUESTION: {question}"
    )
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content or "The model returned an empty answer. Please try again."


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("### 🔍 RAG Agent Evaluator")
    st.markdown("""
    <div style='color: #6b7280; font-size: 0.9rem; line-height: 1.5;'>
    A retrieval-augmented generation evaluation framework over 24 academic papers.
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown("#### Pipeline")
    st.markdown("""
    - **Agent:** Groq gpt-oss-120b (evaluation measured with Llama 3.3 70B)
    - **Judge:** Gemini (independent)
    - **Embeddings:** MiniLM + ChromaDB
    - **Confidence:** Self-rated + measured
    """)
    st.divider()
    st.markdown("#### Dataset")
    st.markdown("""
    - 24 academic papers
    - 32 answerable questions
    - 8 unanswerable questions
    - 5 evidence-backed findings
    """)
    st.divider()
    st.markdown("""<div style='font-size: 0.75rem; color: #9ca3af;'>Built for the RAG Agent Evaluator project</div>""", unsafe_allow_html=True)


# ---------- Main Header ----------
st.markdown("""
<div class="app-header">
    <h1>🔍 RAG Agent Evaluator</h1>
    <p>Retrieval-Augmented Generation evaluation over 24 academic papers</p>
</div>
""", unsafe_allow_html=True)


# ---------- Tabs ----------
tab_ask, tab_eval, tab_findings = st.tabs(["💬 Ask", "📊 Evaluate", "🔬 Findings"])


# ===== TAB 1: ASK =====
with tab_ask:
    col_main, col_spacer = st.columns([3, 1])
    with col_main:
        st.subheader("Ask the Corpus")
        st.caption("Select a suggested question or type your own to query the academic paper collection.")

        with st.container():
            st.markdown("""
            <div class="source-card" style="margin-bottom: 1rem;">
                <div class="source-header">📚 What's in this corpus (24 papers)</div>
                <div class="source-text">
                    <b>Avalanche/Environmental Sensing</b> — SAR/satellite avalanche debris detection<br>
                    <b>EEG Emotion Recognition</b> — DEAP dataset, emotion classification from brain signals<br>
                    <b>Meta-Learning</b> — MAML, few-shot learning, ensemble methods<br>
                    <b>Predictive Maintenance/RUL</b> — aircraft engine remaining-useful-life estimation
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("**Suggested questions**")
        cols = st.columns(2)
        clicked_question = None
        for i, q in enumerate(SUGGESTED_QUESTIONS):
            if cols[i % 2].button(q, key=f"suggest_{i}", use_container_width=True, type="secondary"):
                clicked_question = q

        st.markdown("<div style='margin: 1rem 0;'></div>", unsafe_allow_html=True)

        typed_question = st.text_input(
            "Or type your own question:",
            placeholder="e.g., What accuracy does the proposed model achieve?",
            label_visibility="collapsed"
        )
        question = clicked_question or typed_question

        ask_col, _ = st.columns([1, 3])
        with ask_col:
            ask_clicked = st.button("🔍 Ask Question", type="primary", use_container_width=True)

        if ask_clicked or clicked_question:
            if not question:
                st.warning("⚠️ Enter a question or click a suggestion above.")
            else:
                with st.spinner("🔍 Retrieving relevant passages and generating answer..."):
                    answer, chunks, confidence, was_cached, error = safe_ask_flow(question)

                if error:
                    st.markdown(f"""
                    <div class="error-box">
                        <strong>⚠️ Could not answer this question</strong><br>
                        {html.escape(error)}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    # FIX: escape the answer before injecting into raw HTML.
                    # Your corpus contains literal HTML tags (e.g. "FSVM<sup>RBF</sup>"),
                    # which the agent sometimes echoes verbatim in its answer/citations.
                    # Without escaping, the browser renders those as real tags, and an
                    # unclosed one can visually scramble everything rendered after it.
                    st.markdown("### Answer")
                    st.caption(f"Answered by: {answered_by(question)}")
                    st.markdown(f"""
                    <div class="answer-box">
                        {html.escape(answer)}
                    </div>
                    """, unsafe_allow_html=True)

                    m1, m2, m3 = st.columns(3)
                    with m1:
                        conf_class = confidence_class(confidence)
                        conf_emoji = confidence_emoji(confidence)
                        conf_display = f"{confidence:.2f}" if confidence is not None else "N/A"
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value {conf_class}">{conf_emoji} {conf_display}</div>
                            <div class="metric-label">Self-rated Confidence</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with m2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">📄 {len(chunks)}</div>
                            <div class="metric-label">Chunks Retrieved</div>
                        </div>
                        """, unsafe_allow_html=True)
                    with m3:
                        # FIX: uses the REAL cache_hit flag from cached_call, not a
                        # guess based on whether the question text happens to match
                        # a suggested question.
                        status = "✅ Cached" if was_cached else "⚡ Live"
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="metric-value">{status}</div>
                            <div class="metric-label">Query Mode</div>
                        </div>
                        """, unsafe_allow_html=True)

                    # FIX: dedupe overlapping chunks from the same section, and
                    # escape chunk text before HTML injection -- same reasoning
                    # as the answer box above, and retrieved chunk text is even
                    # more likely to contain raw corpus HTML tags than the
                    # agent's paraphrased answer is.
                    st.markdown("### Retrieved Sources")
                    seen_sections = {}
                    for c in chunks:
                        key = (c["source_file"], c["section"])
                        seen_sections.setdefault(key, []).append(c["text"])

                    for i, ((source, section), texts) in enumerate(seen_sections.items(), 1):
                        label = f"📄 {source} — {section}"
                        if len(texts) > 1:
                            label += f" ({len(texts)} overlapping chunks retrieved)"
                        with st.expander(label, expanded=i == 1):
                            st.markdown(f"""
                            <div class="source-card">
                                <div class="source-header">Source {i} of {len(seen_sections)}</div>
                                <div class="source-text">{html.escape(texts[0])}</div>
                            </div>
                            """, unsafe_allow_html=True)
                            if len(texts) > 1:
                                st.caption(f"+ {len(texts) - 1} more overlapping chunk(s) from this section, hidden for clarity.")

        # ===== Experimental: Try Your Own PDF =====
        st.divider()
        st.markdown("### 🧪 Try Your Own PDF")
        st.caption(
            "Experimental, separate from the measured 24-paper evaluation above. "
            "Simple text extraction (not the full column-aware pipeline this project "
            "actually measures), in-memory only -- nothing is saved or evaluated."
        )

        MAX_PDF_QUERIES = 3
        if "pdf_query_count" not in st.session_state:
            st.session_state.pdf_query_count = 0

        uploaded_file = st.file_uploader("Upload a PDF (max 5MB)", type=["pdf"], key="pdf_uploader")

        if uploaded_file is not None:
            if uploaded_file.size > 5 * 1024 * 1024:
                st.warning("⚠️ File too large for this demo (max 5MB). Try a shorter document.")
            else:
                if st.session_state.get("pdf_name") != uploaded_file.name:
                    with st.spinner("Extracting and indexing..."):
                        pages = extract_pdf_text_simple(uploaded_file)
                        chunks = chunk_pdf_pages(pages)
                        if not chunks:
                            st.error("Couldn't extract readable text (may be a scanned/image-based PDF).")
                        else:
                            embeddings = embed_model.encode([c["text"] for c in chunks], convert_to_numpy=True)
                            st.session_state.pdf_name = uploaded_file.name
                            st.session_state.pdf_chunks = chunks
                            st.session_state.pdf_embeddings = embeddings
                    if st.session_state.get("pdf_name") == uploaded_file.name:
                        st.success(f"Indexed {len(st.session_state.pdf_chunks)} chunks from '{uploaded_file.name}'")

                if st.session_state.get("pdf_name") == uploaded_file.name and "pdf_chunks" in st.session_state:
                    pdf_question = st.text_input("Ask something about this PDF:", key="pdf_question_input")
                    if st.button("Ask about this PDF", key="pdf_ask_btn"):
                        if not pdf_question:
                            st.warning("Enter a question.")
                        elif st.session_state.pdf_query_count >= MAX_PDF_QUERIES:
                            st.error(f"Reached the {MAX_PDF_QUERIES}-question limit for this experimental feature this session.")
                        else:
                            with st.spinner("Answering..."):
                                top_chunks = find_top_pdf_chunks(
                                    pdf_question, st.session_state.pdf_chunks, st.session_state.pdf_embeddings
                                )
                                pdf_answer = ask_about_pdf(pdf_question, top_chunks)
                                st.session_state.pdf_query_count += 1
                            st.markdown(f"""
                            <div class="answer-box">{html.escape(pdf_answer)}</div>
                            """, unsafe_allow_html=True)
                            with st.expander("Chunks used for this answer"):
                                for c in top_chunks:
                                    st.caption(f"Page {c['page']}")
                                    st.write(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))


# ===== TAB 2: EVALUATE =====
with tab_eval:
    st.subheader("📊 Evaluation Results")
    st.caption("Performance metrics computed over the full evaluation suite.")
    st.info(MODEL_NOTE)
    df = load_report()

    if df is None:
        st.warning("⚠️ No eval_report.json found. Run the eval suite first.")
    else:
        answerable = df[~df["id"].str.startswith("eval_unans")]
        unanswerable = df[df["id"].str.startswith("eval_unans")]

        st.markdown("### Overall Metrics")
        st.caption(f"Based on {len(answerable)} answerable questions")

        m1, m2, m3, m4, m5 = st.columns(5)
        metrics = [
            ("Retrieval Precision@5", answerable['retrieval_precision_at_k'].mean(), m1, "🎯"),
            ("Hit@5", answerable['hit_at_k'].mean(), m2, "🎯"),
            ("Faithfulness", answerable['faithfulness'].mean(), m3, "✅"),
            ("Correctness", answerable['correctness'].mean(), m4, "✅"),
            ("Citation Accuracy", answerable['citation_accuracy'].mean(), m5, "📎"),
        ]
        for label, value, col, emoji in metrics:
            with col:
                color = "#10b981" if value >= 0.7 else "#f59e0b" if value >= 0.4 else "#ef4444"
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="color: {color};">{emoji} {value:.3f}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### Latency")
        l1, l2, l3 = st.columns(3)
        avg_lat = df['latency_seconds'].mean()
        # FIX: was df['latency_seconds'].quantile(0.95), which interpolates
        # and gave 18.49s -- disagreeing with the 19.52s pytest actually
        # reported for the same data. Now uses the identical method.
        latency_values = df['latency_seconds'].tolist()
        p95_lat = percentile_matching_pytest(latency_values, 0.95)
        p99_lat = percentile_matching_pytest(latency_values, 0.99)
        for label, value, col in [("Average", avg_lat, l1), ("p95", p95_lat, l2), ("p99", p99_lat, l3)]:
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{value:.2f}s</div>
                    <div class="metric-label">{label}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### Breakdown by Category")
        cat_summary = answerable.groupby("category").agg(
            n=("id", "count"),
            precision=("retrieval_precision_at_k", "mean"),
            hit_rate=("hit_at_k", "mean"),
            faithfulness=("faithfulness", "mean"),
            correctness=("correctness", "mean"),
            citation_accuracy=("citation_accuracy", "mean"),
        ).round(3)

        st.dataframe(
            cat_summary.style.background_gradient(subset=["faithfulness", "correctness", "citation_accuracy"], cmap="RdYlGn")
                        .format("{:.3f}", subset=["precision", "hit_rate", "faithfulness", "correctness", "citation_accuracy"]),
            use_container_width=True
        )

        # FIX: st.bar_chart stacks multi-series bars by default, which is
        # actively misleading here -- faithfulness and correctness are two
        # INDEPENDENT metrics, each bounded 0-1, not parts of a whole. A
        # stacked bar reaching ~1.7 implies a combined "total score" that
        # doesn't exist. Using Altair directly for explicit grouped
        # (side-by-side) bars instead of relying on a wrapper's default.
        chart_data = cat_summary[["faithfulness", "correctness"]].reset_index().melt(
            id_vars="category", var_name="metric", value_name="value"
        )
        grouped_chart = alt.Chart(chart_data).mark_bar().encode(
            x=alt.X("category:N", title="Category", axis=alt.Axis(labelAngle=-30)),
            xOffset="metric:N",
            y=alt.Y("value:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color(
                "metric:N",
                scale=alt.Scale(domain=["faithfulness", "correctness"], range=["#0d9488", "#f59e0b"]),
                legend=alt.Legend(title="Metric"),
            ),
            tooltip=["category", "metric", "value"],
        ).properties(height=350)
        st.altair_chart(grouped_chart, use_container_width=True)

        st.markdown("### Refusal Behavior")
        correctly_refused = (unanswerable["faithfulness"] >= 0.6).sum()
        total_unans = len(unanswerable)
        refusal_rate = correctly_refused / total_unans if total_unans > 0 else 0

        c1, c2 = st.columns([1, 3])
        with c1:
            color = "#10b981" if refusal_rate >= 0.7 else "#f59e0b" if refusal_rate >= 0.4 else "#ef4444"
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value" style="color: {color};">{correctly_refused}/{total_unans}</div>
                <div class="metric-label">Correctly Refused</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            st.dataframe(
                unanswerable[["id", "question", "faithfulness", "correctness"]].style
                    .background_gradient(subset=["faithfulness", "correctness"], cmap="RdYlGn")
                    .format("{:.2f}", subset=["faithfulness", "correctness"]),
                use_container_width=True,
                hide_index=True,
            )


# ===== TAB 3: FINDINGS =====
with tab_findings:
    st.subheader("🔬 Key Findings")
    st.caption("Five specific, evidence-backed findings from building and stress-testing this pipeline.")
    st.info(MODEL_NOTE)
    findings_data = [
        {
            "num": 1,
            "title": "Retrieval can miss the answer even when it retrieves the right paper",
            "icon": "🎯",
            "content": (
                "For the question 'What is the F1 score of the FSVM model with YCbCr colour space?', "
                "dense retrieval (MiniLM + ChromaDB) pulled 4 of 5 chunks from the correct paper — "
                "but never surfaced the one sentence containing the actual answer (0.87). The agent "
                "answered 0.80 instead, taken from an adjacent sentence about a different kernel variant, "
                "with full self-rated confidence (1.0). Independent judge (Gemini) correctly scored this "
                "0.0 faithfulness."
            ),
            "severity": "high"
        },
        {
            "num": 2,
            "title": "Same-model judging inflates scores — measured, not just cited",
            "icon": "⚖️",
            "content": (
                "Re-judged a 10-question sample with Groq (same model family as the agent) instead of "
                "Gemini (independent). Faithfulness inflated by +0.220 on average when the agent judged "
                "its own answers. Correctness moved much less (+0.040) — correctness is graded against "
                "an external reference answer, giving the judge something objective to check against "
                "regardless of which model is judging; faithfulness is more subjective and easier to "
                "rationalize in the judge's own favor."
            ),
            "severity": "medium"
        },
        {
            "num": 3,
            "title": "Self-rated confidence doesn't reliably separate hallucination from correct refusal",
            "icon": "📉",
            "content": (
                "Built a self-rated confidence score and tested it against judge faithfulness across all "
                "40 questions. It failed to distinguish a genuine hallucination (0.0 confidence) from "
                "several correct refusals on unanswerable questions (also 0.0 confidence) — both landed "
                "at the identical value. Scores also clustered at round numbers (0, 0.2, 0.5, 0.8, 1.0) "
                "rather than behaving as a continuous probability, a known property of LLM self-report. "
                "Documented as a negative finding rather than shipped as a refusal gate."
            ),
            "severity": "high"
        },
        {
            "num": 4,
            "title": "One category has perfect retrieval but the lowest correctness of any category",
            "icon": "📊",
            "content": (
                "The Avalanche/Environmental Sensing category showed hit@5 = 1.0 and citation accuracy = "
                "1.0 — the agent always finds and correctly cites the right paper — but correctness = "
                "0.167, the lowest of any category. Traced to dense embeddings underranking a table-"
                "adjacent answer sentence relative to several nearby sentences discussing similar but "
                "different numbers, causing the agent to answer confidently with the wrong one despite "
                "citing the right source."
            ),
            "severity": "medium"
        },
        {
            "num": 5,
            "title": "Built and verified a fix for finding #1 — scoped, not fully shipped",
            "icon": "🔧",
            "content": (
                "Built a standalone hybrid retrieval module (dense embeddings + BM25 keyword search, "
                "combined via Reciprocal Rank Fusion) and tested it on the exact case from finding #1. "
                "The correct chunk — absent from dense-only retrieval's top 5 — was recovered at rank 5 "
                "with hybrid retrieval, and the agent then answered 0.87 correctly, citing the right "
                "section. Full pipeline integration and a 32-question before/after re-run were scoped "
                "but not completed given the project timeline — documented here as verified-on-one-case, "
                "not yet a measured pipeline-wide improvement."
            ),
            "severity": "low"
        }
    ]

    severity_colors = {"high": "#ef4444", "medium": "#f59e0b", "low": "#10b981"}

    for finding in findings_data:
        st.markdown(f"""
        <div class="finding-card">
            <div style="display: flex; align-items: center; margin-bottom: 0.75rem;">
                <span class="finding-number">{finding['num']}</span>
                <span class="finding-title">{finding['icon']} {finding['title']}</span>
                <span style="margin-left: auto; background: {severity_colors[finding['severity']]}20; color: {severity_colors[finding['severity']]}; padding: 0.2rem 0.6rem; border-radius: 1rem; font-size: 0.75rem; font-weight: 600; text-transform: uppercase;">
                    {finding['severity']} impact
                </span>
            </div>
            <div style="color: #4b5563; line-height: 1.6; font-size: 0.95rem;">
                {finding['content']}
            </div>
        </div>
        """, unsafe_allow_html=True)


# ---------- Sidebar: live query counter ----------
# Deliberately placed here, at the END of the script, not up with the rest
# of the sidebar content. Streamlit reruns top-to-bottom on every click --
# putting this earlier would read session_state BEFORE this run's Ask-tab
# click has incremented it, showing a stale count until the NEXT click.
with st.sidebar:
    st.divider()
    live_used = st.session_state.get("live_query_count", 0)
    st.markdown(f"#### Session live queries: {live_used}/5")
    st.caption("Suggested questions are always free -- this only limits new, uncached questions.")