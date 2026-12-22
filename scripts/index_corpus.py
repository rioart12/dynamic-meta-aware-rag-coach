"""Inspect corpus helper to get document IDs
"""
import json
from pathlib import Path

corpus = {}
for p in Path('rag_documents').rglob('*.json'):
    if p.name == 'corpus_manifest.json': continue
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        did = data.get('document_id')
        corpus[did] = {
            'id': did,
            'patch': str(data.get('metadata', {}).get('patch')),
            'date': str(data.get('metadata', {}).get('date')),
            'type': str(data.get('metadata', {}).get('document_type')),
            'hero': str(data.get('metadata', {}).get('hero')),
            'title': str(data.get('title')),
            'blue_picks': str(data.get('metadata', {}).get('blue_picks', '')),
            'red_picks': str(data.get('metadata', {}).get('red_picks', '')),
        }
    except Exception as e:
        print(f"Error reading {p}: {e}")

print(f"Corpus indexed: {len(corpus)} documents.")

# Save corpus index summary for easy lookup
with open('rag_corpus_index.json', 'w', encoding='utf-8') as f:
    json.dump(corpus, f, indent=2)

print("Saved rag_corpus_index.json")
