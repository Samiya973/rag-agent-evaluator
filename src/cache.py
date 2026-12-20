"""
src/cache.py

Disk cache for LLM and judge calls, so repeat runs do not re-spend API tokens.
The cache key includes provider and model, so switching models never returns
an answer that came from a different model.

Two folders:
  .cache/       local, gitignored, written at runtime
  demo_cache/   committed to the repo and read-only; holds the answers for the
                suggested demo questions, so the deployed app never needs the
                API for them
"""

import hashlib
import json
from pathlib import Path

CACHE_DIR = Path(".cache")
DEMO_CACHE_DIR = Path("demo_cache")
CACHE_DIR.mkdir(exist_ok=True)


def _cache_key(provider: str, model: str, prompt: str) -> str:
    raw = f"{provider}:{model}:{prompt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached(provider: str, model: str, prompt: str):
    key = _cache_key(provider, model, prompt)
    for directory in (CACHE_DIR, DEMO_CACHE_DIR):
        path = directory / f"{key}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)["response"]
    return None


def set_cached(provider: str, model: str, prompt: str, response):
    key = _cache_key(provider, model, prompt)
    path = CACHE_DIR / f"{key}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({
            "provider": provider,
            "model": model,
            "prompt": prompt,
            "response": response,
        }, f, indent=2)


def cached_call(provider: str, model: str, prompt: str, call_fn):
    """
    Wraps any call_fn() (no-arg callable that hits the API) with caching.
    Returns (response, was_cache_hit).
    """
    hit = get_cached(provider, model, prompt)
    if hit is not None:
        return hit, True
    result = call_fn()
    set_cached(provider, model, prompt, result)
    return result, False