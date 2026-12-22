"""Unit Tests for Data Loaders and Corpus Integrity (E08)
========================================================
"""

import unittest
from app.data.loader import load_hero_metadata, get_hero_names, load_patch_changes
from app.rag.retriever import load_rag_corpus
from app.models.xgboost_model import load_xgboost_model


class TestDataLoaders(unittest.TestCase):

    def test_hero_metadata(self):
        df_hero = load_hero_metadata()
        self.assertGreaterEqual(len(df_hero), 120)
        self.assertIn("hero_name", df_hero.columns)
        self.assertIn("role_primary", df_hero.columns)
        self.assertIn("base_hp", df_hero.columns)

    def test_hero_names(self):
        names = get_hero_names()
        self.assertGreaterEqual(len(names), 120)
        self.assertIn("Wanwan", names)
        self.assertIn("Nolan", names)

    def test_patch_changes(self):
        df_patches = load_patch_changes()
        self.assertGreater(len(df_patches), 0)
        self.assertIn("patch_version", df_patches.columns)

    def test_rag_corpus_loading(self):
        corpus = load_rag_corpus()
        self.assertEqual(len(corpus.documents), 700)
        self.assertGreater(len(corpus.idf), 1000)

    def test_xgboost_artifact_loading(self):
        model, metadata = load_xgboost_model()
        self.assertIsNotNone(model)
        self.assertIsNotNone(metadata)
        self.assertEqual(len(metadata["features"]), 20)


if __name__ == "__main__":
    unittest.main()
