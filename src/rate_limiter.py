"""
src/rate_limiter.py

Fixes the Gemini judge 429 RESOURCE_EXHAUSTED errors seen in your last run.
Root cause: 32 judge calls fired with no delay -> blew past Gemini
Flash-Lite's 15 requests/minute free-tier limit almost immediately.

This gives you:
1. A hard floor delay between calls to stay under 15 RPM (we use 12/min to leave headroom)
2. Exponential backoff + retry specifically for 429s, so a transient rate-limit
   hit doesn't kill the whole eval run
"""

import time
import functools


class RateLimiter:
    """Simple token-bucket style limiter: enforces a minimum gap between calls."""

    def __init__(self, calls_per_minute: int = 12):
        self.min_interval = 60.0 / calls_per_minute
        self._last_call = 0.0

    def wait(self):
        elapsed = time.time() - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.time()


# Shared limiter instance for all Gemini judge calls
gemini_limiter = RateLimiter(calls_per_minute=12)


def with_retry_and_rate_limit(limiter: RateLimiter, max_retries: int = 4):
    """
    Decorator: rate-limits calls via `limiter`, and retries on 429 with
    exponential backoff (2s, 4s, 8s, 16s) before giving up.
    """
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_err = None
            for attempt in range(max_retries):
                limiter.wait()
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    is_rate_limit = "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e)
                    if is_rate_limit and attempt < max_retries - 1:
                        backoff = 2 ** (attempt + 1)
                        print(f"  [RateLimit] 429 hit, backing off {backoff}s (attempt {attempt+1}/{max_retries})")
                        time.sleep(backoff)
                        last_err = e
                        continue
                    raise
            raise last_err
        return wrapper
    return decorator