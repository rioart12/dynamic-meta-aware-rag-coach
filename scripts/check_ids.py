"""Check exact IDs
"""
import json

with open("rag_corpus_index.json", "r", encoding="utf-8") as f:
    corpus = json.load(f)

print("MSC 2024 matches:")
msc = [k for k in corpus.keys() if "msc" in k.lower()]
print(msc[:10])

print("Claude patch changes:")
claude_pc = [k for k, v in corpus.items() if "claude" in k.lower() and v["type"] == "patch_changes"]
print(claude_pc)

print("MPL S14 matches:")
s14 = [k for k in corpus.keys() if "s14" in k.lower()]
print(s14[:5])
