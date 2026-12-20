"""One place for model names, so a provider retiring a model is a one-line change."""
import os

from dotenv import load_dotenv

load_dotenv()

# Groq retired llama-3.3-70b-versatile on 16 Aug 2026. openai/gpt-oss-120b is
# Groq's recommended replacement. Override locally with the GROQ_MODEL env var.
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# The model that produced the bundled demo answers in demo_cache/ during the
# original evaluation run. Used only to look those answers up.
DEMO_CACHE_MODEL = "llama-3.3-70b-versatile"