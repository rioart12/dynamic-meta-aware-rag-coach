"""Corpus query helper to find matches and documents
"""
import json

with open('rag_corpus_index.json', 'r', encoding='utf-8') as f:
    corpus = json.load(f)

heroes_to_check = ['Nolan', 'Claude', 'Terizla', 'Yu Zhong', 'Estes', 'Barats', 'Kaja', 'Gord', 'Guinevere', 
                   'Valentina', 'Roger', 'Harith', 'Fredrinn', 'Faramis', 'Brody', 'Beatrix', 'Pharsa', 'Novaria', 
                   'Chou', 'Paquito', 'Franco', 'Diggie', 'Hylos', 'Cecilion', 'Joy', 'Masha', 'Vexana', 'Nana', 
                   'Mathilda', 'Baxia', 'Wanwan', 'Suyou']

for h in heroes_to_check:
    h_lower = h.lower().replace(' ', '_')
    docs = [d for d in corpus.values() if h_lower in d['id'].lower() or h.lower() in d['hero'].lower() or h.lower() in d['title'].lower() or h.lower() in d['blue_picks'].lower() or h.lower() in d['red_picks'].lower()]
    types = {}
    for d in docs:
        types.setdefault(d['type'], []).append((d['id'], d['patch'], d['date']))
    print(f"=== {h} (Total docs: {len(docs)}) ===")
    for t, items in types.items():
        print(f"  {t}: {len(items)} docs (e.g. {items[0][0]} [{items[0][1]} / {items[0][2]}])")
