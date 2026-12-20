"""
agent.py
Tool-calling RAG agent: the LLM (Groq) decides when to call retrieve_chunks
as a whitelisted tool over the Chroma vector store, then answers grounded
in what it retrieved.

Chroma connection is lazy/optional: if the vector DB isn't available
(e.g. missing on a fresh deployment), retrieve_chunks returns an empty
list instead of crashing the whole app on import.
"""

import os
import json
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, BadRequestError, RateLimitError
import chromadb
from sentence_transformers import SentenceTransformer
from src.config import GROQ_MODEL
load_dotenv()

CHROMA_DIR = Path("data/processed/chroma_db")
COLLECTION_NAME = "papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


VALID_CATEGORIES = {
    "Predictive Maintenance/RUL",
    "EEG Emotion Recognition",
    "Meta-Learning",
    "Avalanche/Environmental Sensing",
}

# Tracks which provider answered the most recent question (used by
# test_eval.py's report). Always "groq" now -- the DeepSeek fallback was
# built then removed (see DEBUGGING_LOG.md, episode 4).
_last_provider_used = {"provider": "groq"}

print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

print("Connecting to Chroma...")
CHROMA_AVAILABLE = True
try:
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
except Exception as e:
    print(f"Chroma unavailable ({type(e).__name__}: {e}) -- live retrieval disabled.")
    CHROMA_AVAILABLE = False
    collection = None

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def retrieve_chunks(query: str, n_results: int = 5, category: str | None = None) -> list[dict]:
    """Embed `query` and search Chroma for the most similar chunks.
    Returns an empty list if Chroma isn't available rather than raising."""
    if not CHROMA_AVAILABLE:
        return []

    query_embedding = embed_model.encode([query], convert_to_numpy=True)
    where_filter = {"category": category} if category else None

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=n_results,
        where=where_filter,
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "source_file": meta["source_file"],
            "section": meta["section"],
            "category": meta["category"],
            "distance": round(dist, 4),
        })
    return chunks


TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "retrieve_chunks",
            "description": (
                "Search the research paper corpus for chunks of text relevant "
                "to a query. Use this whenever the user asks a question that "
                "requires looking up information from the papers -- never "
                "answer from memory."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query, phrased as a natural-language question or topic.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of chunks to retrieve. Default 5.",
                    },
                    "category": {
                        "type": "string",
                        "enum": sorted(VALID_CATEGORIES),
                        "description": "Optional: restrict search to one paper category.",
                    },
                },
                "required": ["query"],
            },
        },
    }
]

AVAILABLE_TOOLS = {"retrieve_chunks": retrieve_chunks}

SYSTEM_PROMPT = (
    "You are a research assistant answering questions ONLY using the "
    "retrieve_chunks tool over a corpus of academic papers. Never answer "
    "from your own knowledge. Always call retrieve_chunks at least once "
    "before answering. When you answer, cite the source paper and section "
    "for every claim, like this: (source: <filename>, section: <section>). "
    "Use exactly that format with round brackets and no other bracket style. "
    "Write plain text without markdown formatting such as ** or #. "
    "If the retrieved chunks don't contain enough information to answer "
    "confidently, say so explicitly instead of guessing."
)


def ask(question: str, verbose: bool = True, max_retries: int = 2, max_tool_rounds: int = 3) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    for round_num in range(max_tool_rounds):
        response_message = None
        for attempt in range(max_retries + 1):
            try:
                response = groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    tools=TOOL_SCHEMA,
                    tool_choice="auto",
                    temperature=0,
                )
                response_message = response.choices[0].message
                _last_provider_used["provider"] = "groq"
                break
            except RateLimitError as e:
                if verbose:
                    print(f"  [Stop] Groq daily quota exhausted: {e}")
                raise
            except BadRequestError as e:
                if "tool_use_failed" in str(e) and attempt < max_retries:
                    if verbose:
                        print(f"  [retry {attempt + 1}] malformed tool call, retrying...")
                    time.sleep(1)
                    continue
                return "Sorry, the model failed to generate a valid tool call after retries. Try rephrasing the question."

        tool_calls = response_message.tool_calls

        if not tool_calls:
                    return response_message.content or "The model returned an empty answer. Please try again."

        messages.append({
            "role": "assistant",
            "content": response_message.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tool_call in tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            if func_name not in AVAILABLE_TOOLS:
                result = f"Error: unknown tool {func_name}"
            else:
                if verbose:
                    print(f"  [tool call, round {round_num + 1}] {func_name}({func_args})")
                retrieved = AVAILABLE_TOOLS[func_name](**func_args)
                result = json.dumps(retrieved)

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

    return "Reached max tool-call rounds without a final answer. The question may need to be more specific."


if __name__ == "__main__":
    print("RAG agent ready. Type a question (or 'quit' to exit).\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer = ask(q)
        print(f"\nAgent: {answer}\n")