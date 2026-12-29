import unittest
from evaluation.metrics.ocr import (
    ctc_greedy_decode,
    edit_distance,
    masked_edit_lower_bound,
    score_masked,
)


class PartialOcrMetricsTest(unittest.TestCase):
    def test_masked_positions_do_not_require_a_match(self):
        score = score_masked("A*B", "AXB")
        self.assertEqual(score["visible_correct"], 2)
        self.assertTrue(score["all_visible_correct"])

    def test_short_output_is_counted_as_incorrect_in_strict_metric(self):
        score = score_masked("A*B", "AB")
        self.assertEqual(score["visible_count"], 2)
        self.assertEqual(score["visible_correct"], 0)
        self.assertFalse(score["length_matches"])

    def test_edit_distance_handles_insertions_and_substitutions(self):
        self.assertEqual(edit_distance("ABC", "AXBC"), 1)
        self.assertEqual(edit_distance("ABC", "ADC"), 1)

    def test_masked_edit_allows_hidden_character_or_omission(self):
        self.assertEqual(masked_edit_lower_bound("A*B", "AXB"), 0)
        self.assertEqual(masked_edit_lower_bound("A*B", "AB"), 0)
        self.assertEqual(masked_edit_lower_bound("A*B", "AC"), 1)
        self.assertEqual(masked_edit_lower_bound("A*B", "AXYB"), 1)

    def test_all_masked_pattern_is_not_scored(self):
        with self.assertRaises(ValueError):
            masked_edit_lower_bound("**", "AB")

    def test_ctc_repeats_are_separated_by_blanks(self):
        self.assertEqual(ctc_greedy_decode([0, 1, 1, 0, 1, 2, 0], "AB"), "AAB")
        with self.assertRaises(ValueError):
            ctc_greedy_decode([3], "AB")


if __name__ == "__main__":
    unittest.main()
