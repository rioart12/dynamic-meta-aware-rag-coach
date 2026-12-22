"""Find specific patch docs
"""
import json

with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

for name in ["claude", "bruno", "brody", "roger", "harith", "nolan"]:
    docs = [k for k, v in corpus.items() if v["type"] == "patch_changes" and name in v["hero"].lower()]
    print(name, docs)
