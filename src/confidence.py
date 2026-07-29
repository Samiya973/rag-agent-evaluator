"""
src/confidence.py

Self-rated confidence, as a separate lightweight call -- NOT baked into
agent.py's main tool-calling loop, deliberately, so it can be tested and
debugged in isolation without risking the already-working agent pipeline.

Design: the agent (same Groq model) rates its own answer against the
context it retrieved. This is still "self-rated," not judge-derived --
Gemini (the judge) is never involved here, so there's no circular
dependency on faithfulness/correctness scores.

Known limitation to be upfront about (and worth stating in your README):
LLM self-rated confidence is generally NOT well-calibrated -- models tend
to be overconfident. That's not a bug in this function, it's a documented
property of LLMs. Phase 3 will check exactly how uncalibrated this one is
by comparing these scores against the judge's actual faithfulness scores.
"""

import os
from groq import Groq

CONFIDENCE_MODEL = "llama-3.3-70b-versatile"  # same model as the agent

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
    """Returns a float 0.0-1.0, or None if the call/parse failed."""
    client = _get_client()
    prompt = CONFIDENCE_PROMPT.format(question=question, context=context, answer=answer)

    try:
        response = client.chat.completions.create(
            model=CONFIDENCE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=10,
        )
        raw = response.choices[0].message.content.strip()
        value = float(raw)
        return max(0.0, min(1.0, value))  # clamp defensively
    except Exception as e:
        print(f"  [Confidence] FAILED: {type(e).__name__}: {str(e)[:120]}")
        return None