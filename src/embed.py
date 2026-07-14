"""
embed.py
Embeds all chunks (from chunks.json) using a local sentence-transformers
model and stores them in a persistent Chroma vector database.

No API calls, no cost — embedding runs entirely on CPU locally.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/processed/chunks.json")
CHROMA_DIR = Path("data/processed/chroma_db")
COLLECTION_NAME = "papers"
MODEL_NAME = "all-MiniLM-L6-v2"

BATCH_SIZE = 64          # for encoding
CHROMA_ADD_BATCH = 500   # Chroma has an internal max batch size per add() call
MAX_SEQ_LENGTH = 256      # MiniLM's actual token limit — used to flag truncation


def load_chunks() -> list[dict]:
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        return json.load(f)


def check_truncation_risk(model: SentenceTransformer, chunks: list[dict]) -> int:
    """
    Our chunking used a word-count proxy (180 words) for staying under
    MiniLM's 256-token limit, since words and tokens aren't 1:1 for
    English (tokens run ~1.3x word count). This checks with the model's
    REAL tokenizer how many chunks actually exceed the limit and would
    get silently truncated (losing content, no error raised).
    """
    truncated_count = 0
    for chunk in chunks:
        token_ids = model.tokenizer.encode(chunk["text"], add_special_tokens=True)
        if len(token_ids) > MAX_SEQ_LENGTH:
            truncated_count += 1
    return truncated_count


def embed_and_store():
    print(f"Loading model: {MODEL_NAME} ...")
    model = SentenceTransformer(MODEL_NAME)

    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks.")

    truncated = check_truncation_risk(model, chunks)
    if truncated > 0:
        pct = 100 * truncated / len(chunks)
        print(f"WARNING: {truncated} chunks ({pct:.1f}%) exceed {MAX_SEQ_LENGTH} tokens "
              f"and will be silently truncated by the model — the tail end of "
              f"those chunks won't be embedded. Consider lowering MAX_WORDS in "
              f"chunk.py if this number is large.")
    else:
        print(f"No chunks exceed {MAX_SEQ_LENGTH} tokens. Safe.")

    texts = [c["text"] for c in chunks]
    print(f"Encoding {len(texts)} chunks in batches of {BATCH_SIZE} ...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    print(f"Connecting to Chroma at {CHROMA_DIR} ...")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Reset collection on every run so re-runs during iteration don't
    # accumulate stale/duplicate data from previous attempts.
    try:
        client.delete_collection(name=COLLECTION_NAME)
        print(f"Cleared existing '{COLLECTION_NAME}' collection.")
    except Exception:
        pass  # collection didn't exist yet — fine

    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {
            "source_file": c["source_file"],
            "category": c["category"],
            "section": c["section"],
            "word_count": c["word_count"],
        }
        for c in chunks
    ]

    print("Writing to Chroma...")
    for start in range(0, len(chunks), CHROMA_ADD_BATCH):
        end = start + CHROMA_ADD_BATCH
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=texts[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"  Added {min(end, len(chunks))}/{len(chunks)}")

    print(f"\nDone. Collection '{COLLECTION_NAME}' now has {collection.count()} items.")

    # Quick sanity check: run one test query
    test_query = "what accuracy did the model achieve"
    test_embedding = model.encode([test_query], convert_to_numpy=True)
    results = collection.query(query_embeddings=test_embedding.tolist(), n_results=3)
    print(f"\nSanity check query: '{test_query}'")
    for i, (doc_id, meta) in enumerate(zip(results["ids"][0], results["metadatas"][0])):
        print(f"  {i+1}. {doc_id}  [{meta['source_file']} / {meta['section']}]")


if __name__ == "__main__":
    embed_and_store()