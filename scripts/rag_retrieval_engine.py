"""RAG Retrieval Engine Core
==========================
Pure Python deterministic Okapi BM25 implementation and document loader for E05.
Zero external ML/LLM dependencies, 100% deterministic, exact reproducibility.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Dict, List, Any, Tuple


def tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words."""
    return re.findall(r"\b[a-zA-Z0-9_\.\-]+\b", text.lower())


class DocumentCorpus:
    """Loads and holds the 700 structured JSON documents."""

    def __init__(self, corpus_dir: Path):
        self.corpus_dir = corpus_dir
        self.documents: Dict[str, Dict[str, Any]] = {}
        self.doc_ids: List[str] = []
        self.doc_tokens: Dict[str, List[str]] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.avg_doc_len: float = 0.0
        self.df: Dict[str, int] = {}  # Document frequency of terms
        self.idf: Dict[str, float] = {}
        self._load_corpus()

    def _load_corpus(self):
        for json_path in self.corpus_dir.rglob("*.json"):
            if json_path.name == "corpus_manifest.json":
                continue
            try:
                doc = json.loads(json_path.read_text(encoding="utf-8"))
                did = doc["document_id"]
                self.documents[did] = doc
                self.doc_ids.append(did)

                # Tokenize title + text
                full_text = f"{doc.get('title', '')} {doc.get('text', '')}"
                tokens = tokenize(full_text)
                self.doc_tokens[did] = tokens
                self.doc_lengths[did] = len(tokens)
            except Exception as e:
                print(f"Error loading {json_path}: {e}")

        total_docs = len(self.documents)
        if total_docs == 0:
            raise ValueError(f"No documents found in {self.corpus_dir}")

        self.avg_doc_len = sum(self.doc_lengths.values()) / total_docs

        # Calculate document frequencies
        for did, tokens in self.doc_tokens.items():
            unique_terms = set(tokens)
            for t in unique_terms:
                self.df[t] = self.df.get(t, 0) + 1

        # Calculate IDF (Okapi BM25 standard)
        for term, freq in self.df.items():
            self.idf[term] = math.log((total_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def bm25_score(self, query_tokens: List[str], doc_id: str, k1: float = 1.5, b: float = 0.75) -> float:
        """Compute BM25 score for a specific document."""
        tokens = self.doc_tokens[doc_id]
        doc_len = self.doc_lengths[doc_id]
        if doc_len == 0:
            return 0.0

        score = 0.0
        # Compute term frequency in document
        tf: Dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1

        len_norm = 1.0 - b + b * (doc_len / self.avg_doc_len)

        for q_term in query_tokens:
            if q_term not in self.idf:
                continue
            term_tf = tf.get(q_term, 0)
            if term_tf > 0:
                numerator = term_tf * (k1 + 1.0)
                denominator = term_tf + k1 * len_norm
                score += self.idf[q_term] * (numerator / denominator)

        return score
