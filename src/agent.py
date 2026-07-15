"""
agent.py
Tool-calling RAG agent: the LLM (Groq) decides when to call retrieve_chunks
as a whitelisted tool over the Chroma vector store, then answers grounded
in what it retrieved. Same pattern as the Mini Data-Query Agent --
structured function-calling over a whitelisted function, not free-form
prompting.
"""

import os
import json
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq,BadRequestError
import chromadb
from sentence_transformers import SentenceTransformer
import time
load_dotenv()

CHROMA_DIR = Path("data/processed/chroma_db")
COLLECTION_NAME = "papers"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.3-70b-versatile"

VALID_CATEGORIES = {
    "Predictive Maintenance/RUL",
    "EEG Emotion Recognition",
    "Meta-Learning",
    "Avalanche/Environmental Sensing",
}

print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)

print("Connecting to Chroma...")
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
collection = chroma_client.get_collection(name=COLLECTION_NAME)

groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])


def retrieve_chunks(query: str, n_results: int = 5, category: str | None = None) -> list[dict]:
    """Embed `query` and search Chroma for the most similar chunks."""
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
                break
            except BadRequestError as e:
                if "tool_use_failed" in str(e) and attempt < max_retries:
                    if verbose:
                        print(f"  [retry {attempt + 1}] malformed tool call, retrying...")
                    time.sleep(1)
                    continue
                return "Sorry, the model failed to generate a valid tool call after retries. Try rephrasing the question."

        tool_calls = response_message.tool_calls

        if not tool_calls:
            # Model is done calling tools and has given a final answer
            return response_message.content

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

    tool_calls = response_message.tool_calls

    if not tool_calls:
        if verbose:
            print("WARNING: model answered without calling retrieve_chunks.")
        return response_message.content

    # Re-add the assistant's tool-call message as a plain dict -- appending
    # the SDK object directly can break serialization on the next call.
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
                print(f"  [tool call] {func_name}({func_args})")
            retrieved = AVAILABLE_TOOLS[func_name](**func_args)
            result = json.dumps(retrieved)

        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })

    final_response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0,
    )

    return final_response.choices[0].message.content


if __name__ == "__main__":
    print("RAG agent ready. Type a question (or 'quit' to exit).\n")
    while True:
        q = input("You: ").strip()
        if q.lower() in {"quit", "exit"}:
            break
        answer = ask(q)
        print(f"\nAgent: {answer}\n")