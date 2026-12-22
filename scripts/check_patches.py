"""List tournaments and their patches
"""
import json

with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

pro_matches = [v for v in corpus.values() if v["type"] == "pro_match_evidence"]
by_patch = {}
for m in pro_matches:
    by_patch.setdefault(m["patch"], []).append((m["id"], m["date"], m["title"]))

for patch in sorted(by_patch.keys()):
    items = by_patch[patch]
    print(f"Patch {patch}: {len(items)} matches (dates {items[0][1]} to {items[-1][1]})")
    print(f"  First: {items[0][0]} -> {items[0][2]}")
    print(f"  Last : {items[-1][0]} -> {items[-1][2]}")
