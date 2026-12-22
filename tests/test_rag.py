"""Unit Tests for Dynamic Meta-Aware RAG Engine (E08)
===================================================
Tests:
1. Strict Temporal Filter (zero lookahead leakage)
2. Patch Compatibility Filter
3. Recency Scoring Exponential Decay
4. Source Priority Authority Weighting
"""

import unittest
from datetime import datetime
from app.rag.filters import is_temporally_valid, is_patch_compatible, parse_date
from app.rag.ranking import (
    compute_recency_score,
    compute_patch_compatibility_score,
    compute_source_priority_score,
    compute_multifactor_score,
)


class TestRAGFiltersAndRanking(unittest.TestCase):

    def test_temporal_filter(self):
        # Valid: Doc before or equal to decision date
        self.assertTrue(is_temporally_valid("2023-12-15", "2023-12-15"))
        self.assertTrue(is_temporally_valid("2023-10-01", "2023-12-15"))
        # Invalid: Future doc (leakage)
        self.assertFalse(is_temporally_valid("2023-12-17", "2023-12-15"))
        self.assertFalse(is_temporally_valid("2026-08-20", "2023-12-15"))

    def test_patch_compatibility(self):
        # Valid: Same patch or older
        self.assertTrue(is_patch_compatible("1.8.44", "1.8.44"))
        self.assertTrue(is_patch_compatible("1.8.20", "1.8.44"))
        self.assertTrue(is_patch_compatible("1.7.44", "1.8.44"))
        # Invalid: Future patch
        self.assertFalse(is_patch_compatible("2.1.88", "1.8.44"))
        self.assertFalse(is_patch_compatible("1.9.20", "1.8.44"))

    def test_recency_score_decay(self):
        dec_date = datetime(2023, 12, 15)
        d_same_day = datetime(2023, 12, 15)
        d_60_days_ago = datetime(2023, 10, 16)

        score_same = compute_recency_score(d_same_day, dec_date, tau_days=60.0)
        score_60d = compute_recency_score(d_60_days_ago, dec_date, tau_days=60.0)

        self.assertAlmostEqual(score_same, 1.0, places=3)
        self.assertAlmostEqual(score_60d, 0.3678, places=2)  # exp(-1) ~ 0.368
        self.assertGreater(score_same, score_60d)

    def test_patch_scoring(self):
        self.assertEqual(compute_patch_compatibility_score("1.8.44", "1.8.44"), 1.00)
        self.assertEqual(compute_patch_compatibility_score("1.8.30", "1.8.44"), 0.60)
        self.assertEqual(compute_patch_compatibility_score("1.7.44", "1.8.44"), 0.25)
        self.assertEqual(compute_patch_compatibility_score("2.1.88", "1.8.44"), 0.00)

    def test_source_weights(self):
        self.assertEqual(compute_source_priority_score("esports_match_record"), 1.00)
        self.assertEqual(compute_source_priority_score("official_patch_notes"), 0.90)
        self.assertEqual(compute_source_priority_score("unknown_type"), 0.70)


if __name__ == "__main__":
    unittest.main()
