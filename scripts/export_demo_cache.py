"""
Copies the cached answers and confidence scores for the 4 suggested questions
from the local .cache/ into demo_cache/, which is committed to the repo.
Those answers were produced by llama-3.3-70b-versatile during the original
evaluation run, before Groq retired that model.

Run from the project root: python scripts/export_demo_cache.py
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.cache import CACHE_DIR, DEMO_CACHE_DIR, _cache_key  # noqa: E402
from src.config import DEMO_CACHE_MODEL  # noqa: E402

SUGGESTED_QUESTIONS = [
    "What is the F1 score of the FSVM model with YCbCr colour space?",
    "How many engines were in the NASA CMAPSS dataset?",
    "What is the classification accuracy for low/high arousal in the EEG study?",
    "How many fewshot image classification benchmarks does the MAML approach lead to state-of-the-art performance on?",
]

DEMO_CACHE_DIR.mkdir(exist_ok=True)
copied = 0

for q in SUGGESTED_QUESTIONS:
    print("=" * 70)
    print("Q:", q)

    answer_file = CACHE_DIR / f"{_cache_key('groq', DEMO_CACHE_MODEL, q)}.json"
    if not answer_file.exists():
        print("  MISSING answer in .cache/. Run prewarm_cache.py with the old model, or tell me.")
        continue
    answer = json.loads(answer_file.read_text(encoding="utf-8"))["response"]
    print("A:", answer)
    shutil.copy(answer_file, DEMO_CACHE_DIR / answer_file.name)
    copied += 1

    conf_file = CACHE_DIR / f"{_cache_key('groq-confidence', DEMO_CACHE_MODEL, f'{q}||{answer}')}.json"
    if conf_file.exists():
        print("Confidence:", json.loads(conf_file.read_text(encoding="utf-8"))["response"])
        shutil.copy(conf_file, DEMO_CACHE_DIR / conf_file.name)
        copied += 1
    else:
        print("  MISSING confidence score for this question.")

print("=" * 70)
print(f"Copied {copied} of 8 files into {DEMO_CACHE_DIR}/")