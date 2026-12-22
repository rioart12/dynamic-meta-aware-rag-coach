"""Find all patch changes documents
"""
import json

with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

patch_docs = [v for v in corpus.values() if v["type"] == "patch_changes"]
print(f"Total patch changes docs: {len(patch_docs)}")
heroes_in_patches = sorted(list(set(v["hero"] for v in patch_docs)))
print(f"Unique targets: {len(heroes_in_patches)}")
print("Sample targets:", heroes_in_patches[:25])
