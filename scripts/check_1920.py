"""Check patch 1.9.20 matches and Claude mentions
"""
import json

with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

p_1920 = [k for k, v in corpus.items() if v["patch"] == "1.9.20"]
print(f"Total 1.9.20 docs: {len(p_1920)}")
print("Sample 1.9.20 IDs:", p_1920[:5])

claude_docs = [k for k, v in corpus.items() if "claude" in k.lower() or "claude" in v["hero"].lower() or "claude" in v["blue_picks"].lower() or "claude" in v["red_picks"].lower()]
print(f"Total Claude docs: {len(claude_docs)}")
for c in claude_docs[:5]:
    print(" ", c, corpus[c]["patch"], corpus[c]["date"], corpus[c]["type"])
