"""
src/cache.py

Disk cache for LLM/judge calls. Prevents re-burning API tokens on repeat
eval runs -- the exact problem that just cost you your daily Groq budget
mid-run. Cache key includes provider + model so switching providers never
returns a stale response from a different model.
"""

import hashlib
import json
import os
from pathlib import Path

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)


def _cache_key(provider: str, model: str, prompt: str) -> str:
    raw = f"{provider}:{model}:{prompt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached(provider: str, model: str, prompt: str):
    key = _cache_key(provider, model, prompt)
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data["response"]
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
    Usage:
        result = cached_call("groq", "llama-3.3-70b-versatile", prompt,
                              lambda: groq_client.chat.completions.create(...))
    """
    hit = get_cached(provider, model, prompt)
    if hit is not None:
        return hit, True  # (response, was_cache_hit)
    result = call_fn()
    set_cached(provider, model, prompt, result)
    return result, False