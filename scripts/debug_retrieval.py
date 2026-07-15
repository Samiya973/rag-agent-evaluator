"""
debug_retrieval.py
Bypass the agent entirely -- query Chroma directly and print raw results
with distances. Used to isolate retrieval failures from generation/agent
failures.
"""
from src.agent import retrieve_chunks

TEST_QUERIES = [
    ("RMSE meta-learning RUL papers", None),
    ("colour space conversion avalanche", "Avalanche/Environmental Sensing"),
    ("EEG frequency band emotion recognition", None),
]

for query, category in TEST_QUERIES:
    print(f"\n{'='*60}\nQuery: '{query}' | category filter: {category}\n{'='*60}")
    results = retrieve_chunks(query, n_results=5, category=category)
    if not results:
        print("  NO RESULTS RETURNED")
    for r in results:
        print(f"  [{r['distance']}] {r['source_file']} / {r['section']}")
        print(f"      {r['text'][:150]}...")



