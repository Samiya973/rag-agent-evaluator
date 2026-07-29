"""
prewarm_cache.py
Run this ONCE, locally, before deploying. Pre-populates the disk cache for
all 4 suggested questions so they're instant and quota-free from the very
first visitor -- including the one time it matters most, an interview.

Run: python prewarm_cache.py
"""

import time
from dotenv import load_dotenv
load_dotenv(override=True)

from src.agent import ask, retrieve_chunks
from src.confidence import rate_confidence
from src.cache import cached_call

SUGGESTED_QUESTIONS = [
    "What is the F1 score of the FSVM model with YCbCr colour space?",
    "How many engines were in the NASA CMAPSS dataset?",
    "What is the classification accuracy for low/high arousal in the EEG study?",
    "How many fewshot image classification benchmarks does the MAML approach lead to state-of-the-art performance on?",
]

for i, q in enumerate(SUGGESTED_QUESTIONS, 1):
    print(f"[{i}/{len(SUGGESTED_QUESTIONS)}] Pre-warming: {q[:60]}...")

    answer, _ = cached_call("groq", "llama-3.3-70b-versatile", q, lambda: ask(q, verbose=False))
    chunks = retrieve_chunks(q, n_results=5)
    context = "\n\n".join(c["text"] for c in chunks)
    cached_call(
        "groq-confidence", "llama-3.3-70b-versatile", f"{q}||{answer}",
        lambda: rate_confidence(q, context, answer)
    )
    time.sleep(2)

print("\nDone. All 4 suggested questions are now cached.")
print("IMPORTANT: the .cache/ folder this creates must be committed to your")
print("GitHub repo (not gitignored) so the deployed app starts warm too --")
print("we'll cover this in the GitHub step, not now.")