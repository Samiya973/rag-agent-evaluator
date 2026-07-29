"""
src/hybrid_retrieval.py

Combines your existing dense retrieval (MiniLM + ChromaDB) with BM25
keyword search, fused via Reciprocal Rank Fusion (RRF).

Why: eval_001 showed dense embeddings underranking a table-heavy numeric
sentence ("F1 score of FSVM-RBF... 0.87") in favor of adjacent prose about
other FSVM variants. BM25 scores by exact term overlap -- strong for exact
numbers/kernel names, weak for paraphrase/semantic similarity. Combining
both should catch cases either one misses alone.

Built as a separate module, not a modification to agent.py's retrieve_chunks,
so it can be tested standalone before risking the working pipeline.
"""

from pathlib import Path
from rank_bm25 import BM25Okapi
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_DIR = Path("data/processed/chroma_db")
COLLECTION_NAME = "papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
RRF_K = 60  # standard RRF constant

print("Loading embedding model (hybrid_retrieval)...")
_embed_model = SentenceTransformer(EMBED_MODEL_NAME)

print("Connecting to Chroma (hybrid_retrieval)...")
_chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
_collection = _chroma_client.get_collection(name=COLLECTION_NAME)

# Load the ENTIRE corpus once at import time to build the BM25 index.
# This is a one-time cost per process -- fine for eval/demo scale (1,839
# chunks), would need revisiting for a much larger corpus.
print("Building BM25 index over full corpus...")
_all_data = _collection.get(include=["documents", "metadatas"])
_all_docs = _all_data["documents"]
_all_metas = _all_data["metadatas"]
_tokenized_corpus = [doc.lower().split() for doc in _all_docs]
_bm25 = BM25Okapi(_tokenized_corpus)
print(f"BM25 index built over {len(_all_docs)} chunks.")


def hybrid_search(query: str, n_results: int = 5, candidate_pool: int = 20) -> list[dict]:
    """
    Runs both dense (ChromaDB) and BM25 search, fuses rankings via RRF,
    returns top n_results in the same dict shape as agent.py's
    retrieve_chunks (text, source_file, section, category) so it's a
    drop-in replacement once verified.
    """
    # --- Dense retrieval ---
    query_embedding = _embed_model.encode([query], convert_to_numpy=True)
    dense_results = _collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=candidate_pool,
    )
    dense_ids = dense_results["ids"][0]  # ranked list of chunk ids

    # --- BM25 retrieval ---
    tokenized_query = query.lower().split()
    bm25_scores = _bm25.get_scores(tokenized_query)
    # get_scores returns a score per corpus position, aligned with _all_docs order
    bm25_ranked_indices = sorted(range(len(bm25_scores)), key=lambda i: -bm25_scores[i])[:candidate_pool]
    all_ids = _all_data["ids"]
    bm25_ids = [all_ids[i] for i in bm25_ranked_indices]

    # --- Reciprocal Rank Fusion ---
    fused_scores = {}
    for rank, doc_id in enumerate(dense_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)
    for rank, doc_id in enumerate(bm25_ids):
        fused_scores[doc_id] = fused_scores.get(doc_id, 0) + 1 / (RRF_K + rank + 1)

    top_ids = sorted(fused_scores.keys(), key=lambda i: -fused_scores[i])[:n_results]

    # Build result dicts, looking up text/metadata by id from the full corpus load
    id_to_index = {doc_id: i for i, doc_id in enumerate(all_ids)}
    results = []
    for doc_id in top_ids:
        idx = id_to_index[doc_id]
        meta = _all_metas[idx]
        results.append({
            "text": _all_docs[idx],
            "source_file": meta["source_file"],
            "section": meta["section"],
            "category": meta["category"],
            "fused_score": round(fused_scores[doc_id], 4),
        })
    return results