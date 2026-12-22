"""Unit Tests for Draft Win Prediction and Validation (E08)
==========================================================
"""

import unittest
from app.utils.validation import validate_draft
from app.models.xgboost_model import extract_draft_features, predict_draft_win_rate


class TestDraftPredictionAndValidation(unittest.TestCase):

    def test_duplicate_hero_prevention(self):
        # Case with duplicate hero in Blue
        blue = ["Terizla", "Terizla", "Valentina", "Ixia", "Diggie"]
        red = ["Dyrroth", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Joy"]
        valid, errors = validate_draft(blue, red, bans)
        self.assertFalse(valid)
        self.assertTrue(any("Duplicate hero detected in Blue" in e for e in errors))

    def test_cross_team_duplicate_prevention(self):
        # Hero picked by both Blue and Red
        blue = ["Terizla", "Baxia", "Valentina", "Ixia", "Diggie"]
        red = ["Terizla", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Joy"]
        valid, errors = validate_draft(blue, red, bans)
        self.assertFalse(valid)
        self.assertTrue(any("picked by both Blue and Red" in e for e in errors))

    def test_banned_hero_pick_prevention(self):
        # Hero is in ban list and in picks
        blue = ["Terizla", "Baxia", "Valentina", "Ixia", "Diggie"]
        red = ["Dyrroth", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Diggie", "Joy"]
        valid, errors = validate_draft(blue, red, bans)
        self.assertFalse(valid)
        self.assertTrue(any("Banned hero selected" in e for e in errors))

    def test_valid_draft_passes(self):
        blue = ["Terizla", "Baxia", "Valentina", "Ixia", "Diggie"]
        red = ["Dyrroth", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Joy", "Wanwan", "Angela", "Nolan"]
        valid, errors = validate_draft(blue, red, bans)
        self.assertTrue(valid)
        self.assertEqual(len(errors), 0)

    def test_feature_extraction_shape(self):
        blue = ["Terizla", "Baxia", "Valentina", "Ixia", "Diggie"]
        red = ["Dyrroth", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Joy", "Wanwan"]
        feat_df = extract_draft_features(blue, red, bans, target_patch="1.8.44")
        self.assertEqual(len(feat_df), 1)
        self.assertIn("diff_total_base_hp", feat_df.columns)
        self.assertIn("diff_avg_pro_wr", feat_df.columns)
        self.assertIn("blue_counter_hits", feat_df.columns)

    def test_prediction_output_structure(self):
        blue = ["Terizla", "Baxia", "Valentina", "Ixia", "Diggie"]
        red = ["Dyrroth", "Hayabusa", "Kadita", "Bruno", "Kaja"]
        bans = ["Joy", "Wanwan"]
        pred = predict_draft_win_rate(blue, red, bans, target_patch="1.8.44")
        if pred is not None:
            self.assertIn("blue_win_prob", pred)
            self.assertIn("red_win_prob", pred)
            self.assertIn("predicted_winner", pred)
            self.assertIn("confidence", pred)
            self.assertAlmostEqual(pred["blue_win_prob"] + pred["red_win_prob"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
