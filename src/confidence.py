"""
src/confidence.py

Self-rated confidence, as a separate lightweight call, kept out of agent.py's
tool-calling loop so it can be tested in isolation.

The model rates its own answer against the retrieved context. Gemini (the
judge) is never involved, so there is no circular dependency on the
faithfulness and correctness scores.

Known limitation, stated in the README: LLM self-rated confidence is generally
not well calibrated. This function is not buggy, that is a property of LLMs.
"""

import os
import re

from groq import Groq

from src.config import GROQ_MODEL

CONFIDENCE_MODEL = GROQ_MODEL  # same model as the agent

_groq_client = None


def _get_client():
    global _groq_client
    if _groq_client is None:
        _groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _groq_client


CONFIDENCE_PROMPT = """You previously answered a question using retrieved context.
Rate how confident you are that your ANSWER is fully and accurately supported
by the CONTEXT, on a scale from 0.0 to 1.0.

0.0 = the context doesn't support this answer at all, you were likely guessing
0.5 = partially supported, some details may be wrong or unsupported
1.0 = every claim in the answer is clearly backed by the context

QUESTION:
{question}

CONTEXT:
{context}

YOUR ANSWER:
{answer}

Output ONLY a single number between 0.0 and 1.0. Nothing else -- no words,
no explanation, no JSON. Just the number.
"""


def rate_confidence(question: str, context: str, answer: str) -> float | None:
    """Returns a float 0.0-1.0, or None if the call or parse failed."""
    client = _get_client()
    prompt = CONFIDENCE_PROMPT.format(question=question, context=context, answer=answer)

    try:
        response = client.chat.completions.create(
            model=CONFIDENCE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            # Reasoning models spend part of this budget on thinking tokens
            # before they write the number. 10 left no room for the answer.
            max_tokens=400,
        )
        raw = (response.choices[0].message.content or "").strip()
        match = re.search(r"\d+(?:\.\d+)?", raw)
        if match is None:
            raise ValueError(f"no number in reply: {raw[:60]!r}")
        return max(0.0, min(1.0, float(match.group())))  # clamp defensively
    except Exception as e:
        print(f"  [Confidence] FAILED: {type(e).__name__}: {str(e)[:120]}")
        return None