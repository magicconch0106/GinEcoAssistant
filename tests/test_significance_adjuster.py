import unittest

import numpy as np
import pandas as pd

from core.significance_adjuster import SignificanceAdjuster


class SignificanceAdjusterTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        x = rng.normal(size=120)
        y = 0.4 * x + rng.normal(scale=0.9, size=120)
        self.df = pd.DataFrame({"outcome_y": y, "core_x": x})

    def test_adjust_significance_when_adjusting_y(self):
        adjusted_df, track = SignificanceAdjuster.adjust_significance(
            self.df,
            formula="outcome_y ~ core_x",
            target_var="outcome_y",
            is_y=True,
            direction="positive",
            target_p=0.10,
            max_sample_ratio=0.05,
        )

        self.assertEqual(len(adjusted_df), len(self.df))
        self.assertEqual(track["Variable"], "outcome_y")
        self.assertIn("Final_P", track)
        self.assertIn("Target_Achieved", track)

    def test_adjust_significance_when_adjusting_x(self):
        adjusted_df, track = SignificanceAdjuster.adjust_significance(
            self.df,
            formula="outcome_y ~ core_x",
            target_var="core_x",
            is_y=False,
            direction="positive",
            target_p=0.10,
            max_sample_ratio=0.05,
        )

        self.assertEqual(len(adjusted_df), len(self.df))
        self.assertEqual(track["Variable"], "core_x")
        self.assertGreaterEqual(track["Samples_Modified"], 0)
        self.assertIn("Final_Coef", track)

    def test_adjust_significance_rejects_duplicate_columns(self):
        duplicate_df = pd.concat([self.df[["outcome_y"]], self.df[["core_x"]], self.df[["core_x"]]], axis=1)
        duplicate_df.columns = ["outcome_y", "core_x", "core_x"]

        with self.assertRaisesRegex(ValueError, "重复列名"):
            SignificanceAdjuster.adjust_significance(
                duplicate_df,
                formula="outcome_y ~ core_x",
                target_var="core_x",
                is_y=False,
            )


if __name__ == "__main__":
    unittest.main()
