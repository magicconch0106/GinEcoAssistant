import unittest

import numpy as np
import pandas as pd

from core.econometrics import Econometrics


def build_panel_data(seed=42):
    rng = np.random.default_rng(seed)
    entities = range(40)
    years = range(2018, 2024)
    rows = []

    for entity in entities:
        entity_effect = rng.normal()
        prev_x = rng.normal()
        for year in years:
            control = rng.normal()
            shock = rng.normal(scale=0.5)
            x = 0.7 * prev_x + 0.4 * control + rng.normal(scale=0.4)
            mediator = 0.8 * x + 0.3 * control + rng.normal(scale=0.4)
            y = 0.8 * x + 0.5 * mediator + 0.6 * control + entity_effect + shock
            alt_y = y + rng.normal(scale=0.3)
            alt_x = x + rng.normal(scale=0.2)
            rows.append(
                {
                    "firm_id": entity,
                    "year": year,
                    "y": y,
                    "x": x,
                    "mediator": mediator,
                    "control": control,
                    "alt_y": alt_y,
                    "alt_x": alt_x,
                }
            )
            prev_x = x

    return pd.DataFrame(rows)


class EconometricsTests(unittest.TestCase):
    def test_run_regression_includes_controls(self):
        df = build_panel_data()
        result, model_type = Econometrics.run_regression(
            df,
            "y",
            ["x"],
            control_vars=["control"],
        )
        self.assertEqual(model_type, "OLS")
        self.assertIn("control", result.params.index)

    def test_endogeneity_defaults_to_lagged_instrument(self):
        df = build_panel_data()
        result = Econometrics.run_endogeneity_analysis(
            df,
            "y",
            "x",
            control_vars=["control"],
            instrument_vars=[],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="robust",
        )
        self.assertEqual(result["generated_instrument"], "L1_x")
        self.assertIn("L1_x", result["instruments"])
        self.assertIn("x", result["diagnostics"]["first_stage"].index)

    def test_endogeneity_clustered_with_string_ids_runs(self):
        df = build_panel_data()
        df["firm_id"] = df["firm_id"].map(lambda value: f"F{value:03d}")
        result = Econometrics.run_endogeneity_analysis(
            df,
            "y",
            "x",
            control_vars=["control"],
            instrument_vars=[],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="clustered",
            cluster_cols=["firm_id", "year"],
        )
        self.assertIn("x", result["diagnostics"]["first_stage"].index)
        self.assertTrue(result["diagnostics"]["wu_hausman"]["valid"] or pd.isna(result["diagnostics"]["wu_hausman"]["stat"]))

    def test_two_way_clustered_regression_runs(self):
        df = build_panel_data()
        result, model_type = Econometrics.run_regression(
            df,
            "y",
            ["x"],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="clustered",
            cluster_cols=["firm_id", "year"],
            control_vars=["control"],
        )
        self.assertEqual(model_type, "AbsorbingLS")
        self.assertIn("x", result.params.index)

    def test_high_dimensional_fixed_effects_with_interaction_runs(self):
        df = build_panel_data()
        df["industry"] = np.where(df["firm_id"] % 2 == 0, "制造业", "服务业")
        df["region"] = np.where(df["year"] <= 2020, "东部", "西部")

        result, model_type = Econometrics.run_regression(
            df,
            "y",
            ["x"],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            other_fe_vars=["industry"],
            interaction_fe_pairs=[("industry", "region")],
            cov_type="clustered",
            cluster_cols=["firm_id", "year"],
            control_vars=["control"],
        )

        self.assertEqual(model_type, "AbsorbingLS")
        self.assertIn("x", result.params.index)

    def test_robustness_suite_contains_extended_specs(self):
        df = build_panel_data()
        summary_df, _ = Econometrics.run_robustness_suite(
            df,
            "y",
            "x",
            control_vars=["control"],
            replace_y_vars=["alt_y"],
            replace_x_vars=["alt_x"],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="robust",
        )
        specs = set(summary_df["Specification"].tolist())
        self.assertIn("Baseline", specs)
        self.assertIn("Winsorized 2%", specs)
        self.assertIn("80% Subsample", specs)
        self.assertIn("Alternative Y", specs)
        self.assertIn("Alternative X", specs)
        self.assertIn("Lagged X", specs)
        self.assertIn("Lead X Placebo", specs)

    def test_control_search_respects_max_controls(self):
        df = build_panel_data()
        rng = np.random.default_rng(2026)
        df["noise_control"] = rng.normal(size=len(df))

        result = Econometrics.search_optimal_controls(
            df,
            "y",
            "x",
            candidate_controls=["control", "noise_control"],
            max_controls=1,
            cov_type="robust",
        )

        self.assertLessEqual(len(result["selected_controls"]), 1)
        self.assertIn("control", result["selected_controls"])
        self.assertFalse(result["history"].empty)

    def test_mediation_bootstrap_returns_ci(self):
        df = build_panel_data()
        result = Econometrics.run_mediation_analysis(
            df,
            "y",
            "x",
            "mediator",
            control_vars=["control"],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="clustered",
            cluster_cols=["firm_id", "year"],
            bootstrap=True,
            bootstrap_reps=200,
            ci_level=0.95,
            random_state=123,
        )
        bootstrap = result["bootstrap"]
        self.assertIsNotNone(bootstrap)
        self.assertGreaterEqual(bootstrap["reps_used"], 100)
        self.assertIn("indirect_effect", result["effects"])
        self.assertLess(bootstrap["ci_low"], bootstrap["ci_high"])

    def test_mediation_progress_callback_reports_updates(self):
        df = build_panel_data()
        progress_updates = []

        def on_progress(progress, message):
            progress_updates.append((progress, message))

        Econometrics.run_mediation_analysis(
            df,
            "y",
            "x",
            "mediator",
            control_vars=["control"],
            entity_col="firm_id",
            time_col="year",
            fe_entity=True,
            fe_time=True,
            cov_type="robust",
            bootstrap=True,
            bootstrap_reps=60,
            ci_level=0.95,
            random_state=123,
            progress_callback=on_progress,
        )

        self.assertTrue(progress_updates)
        self.assertEqual(progress_updates[-1][0], 100)
        self.assertTrue(any("Bootstrap" in message or "抽样" in message for _, message in progress_updates))


if __name__ == "__main__":
    unittest.main()
