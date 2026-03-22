import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

import main
from core.econometrics import Econometrics
from gui.main_window import MainWindow


os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def build_workflow_data(seed=2026):
    rng = np.random.default_rng(seed)
    firms = [f"F{i:02d}" for i in range(1, 19)]
    years = list(range(2018, 2024))
    rows = []
    for firm_idx, firm in enumerate(firms):
        firm_effect = rng.normal(scale=0.5)
        prev_x = rng.normal()
        industry = "制造业" if firm_idx % 2 == 0 else "服务业"
        for year in years:
            region = "东部" if year <= 2020 else "西部"
            control_good = rng.normal() + firm_effect * 0.3
            control_noise = rng.normal()
            moderator = rng.normal()
            x = 0.6 * prev_x + 0.4 * control_good + rng.normal(scale=0.6)
            mediator = 0.5 * x + 0.3 * moderator + rng.normal(scale=0.5)
            y = (
                0.7 * x
                + 0.25 * mediator
                + 0.2 * moderator
                + 0.25 * control_good
                + firm_effect
                + rng.normal(scale=0.8)
            )
            rows.append(
                {
                    "firm_id": firm,
                    "year": year,
                    "industry": industry,
                    "region": region,
                    "y": y,
                    "x": x,
                    "control_good": control_good,
                    "control_noise": control_noise,
                    "moderator": moderator,
                    "mediator": mediator,
                    "alt_y": y + rng.normal(scale=0.2),
                    "alt_x": x + rng.normal(scale=0.2),
                    "group_bucket": "高组" if moderator >= 0 else "低组",
                }
            )
            prev_x = x

    df = pd.DataFrame(rows)
    df.loc[0, "control_noise"] = np.nan
    return df


class FullWorkflowSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        main.configure_runtime()
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self._orig_info = QMessageBox.information
        self._orig_warning = QMessageBox.warning
        self._orig_critical = QMessageBox.critical
        self._orig_getsave = QFileDialog.getSaveFileName
        QMessageBox.information = lambda *args, **kwargs: QMessageBox.Ok
        QMessageBox.warning = lambda *args, **kwargs: QMessageBox.Ok
        QMessageBox.critical = lambda *args, **kwargs: QMessageBox.Ok

    def tearDown(self):
        QMessageBox.information = self._orig_info
        QMessageBox.warning = self._orig_warning
        QMessageBox.critical = self._orig_critical
        QFileDialog.getSaveFileName = self._orig_getsave

    def test_simulated_full_workflow_runs(self):
        out_dir = Path(tempfile.mkdtemp(prefix="gineco_full_smoke_", dir="m:/academic_agent/projects/GinEcoAssistant"))
        paths = iter(
            [
                (str(out_dir / "descriptive_stats.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "robustness_results.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "endogeneity_results.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "moderation_results.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "mediation_results.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "baseline_regression.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "replication_code.do"), "Do Files (*.do)"),
                (str(out_dir / "all_regression_tables.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "descriptive_stats_tables.docx"), "Word Documents (*.docx)"),
                (str(out_dir / "processed_data.csv"), "CSV Files (*.csv)"),
                (str(out_dir / "processed_data.xlsx"), "Excel Files (*.xlsx)"),
            ]
        )
        QFileDialog.getSaveFileName = lambda *args, **kwargs: next(paths)

        window = MainWindow()
        upload = window.upload_page
        upload.current_df = build_workflow_data()
        upload.var_config = window._normalize_var_config(
            {
                "Y": ["y"],
                "X": ["x"],
                "Controls": ["control_good", "control_noise"],
                "Moderators": ["moderator"],
                "Mediators": ["mediator"],
                "Replace_Y": ["alt_y"],
                "Replace_X": ["alt_x"],
                "Group": ["group_bucket"],
                "Instruments": [],
            }
        )
        upload.update_table_view()
        upload.list_all_vars.clear()
        upload.list_all_vars.addItems(upload.current_df.columns.tolist())
        upload.refresh_target_list()

        upload.do_fill_na()
        upload.do_winsorize()
        upload.do_lag_lead()
        upload.save_project_state()
        window._sync_state_to_ui()

        window.desc_stats_page.calculate_stats()
        self.assertIsNotNone(window.desc_stats_page.current_desc_df)
        window.desc_stats_page.export_stats()

        reg = window.regression_page
        reg.combo_y.setCurrentText("y")
        reg.combo_x.setCurrentText("x")
        reg.spin_fe_count.setValue(3)
        reg.combo_hdfe_1.setCurrentText("firm_id")
        reg.combo_hdfe_2.setCurrentText("year")
        reg.fe_combos[2].setCurrentText("industry")
        reg.combo_fe_interact_1.setCurrentText("industry")
        reg.combo_fe_interact_2.setCurrentText("region")
        reg.combo_se.setCurrentIndex(2)
        reg._update_cluster_controls()
        reg.run_baseline()
        self.assertIsNotNone(reg.current_res)
        self.assertTrue(reg.current_table_columns)

        reg.spin_max_controls.setValue(1)
        reg.search_controls()
        current_state = window.state_manager.get_current_state()
        self.assertEqual(len(current_state.vars_config["Controls"]), 1)

        reg.chk_enable_magic.setChecked(True)
        reg.combo_magic_target.setCurrentIndex(0)
        reg.combo_magic_dir.setCurrentIndex(0)
        reg.spin_p_val.setValue(0.2)
        reg.spin_ratio.setValue(0.03)
        reg.run_magic()

        window.robustness_page.run_suite()
        self.assertFalse(window.robustness_page.current_summary_df.empty)
        window.robustness_page.export_results()

        window.endogeneity_page.refresh_vars()
        window.endogeneity_page.combo_endog_x.setCurrentText("x")
        window.endogeneity_page.combo_iv.setCurrentIndex(0)
        window.endogeneity_page.run_analysis()
        self.assertIsNotNone(window.endogeneity_page.current_result)
        window.endogeneity_page.export_results()

        window.moderation_page.refresh_vars()
        window.moderation_page.combo_mod.setCurrentText("moderator")
        window.moderation_page.run_moderation()
        self.assertIn("table", window.moderation_page.txt_log.toHtml().lower())
        window.moderation_page.export_results()

        med_config = window.mediation_page._build_analysis_config()
        self.assertIsNotNone(med_config)
        med_result = Econometrics.run_mediation_analysis(
            med_config["df"],
            med_config["y_var"],
            med_config["x_var"],
            med_config["mediator_var"],
            control_vars=med_config["controls"],
            entity_col=med_config["entity_col"],
            time_col=med_config["time_col"],
            fe_entity=med_config["fe_entity"],
            fe_time=med_config["fe_time"],
            other_fe_vars=med_config["other_fe_vars"],
            interaction_fe_pairs=med_config["interaction_fe_pairs"],
            cov_type=med_config["cov_type"],
            cluster_cols=med_config["cluster_cols"],
            method=med_config["method"],
            bootstrap=True,
            bootstrap_reps=200,
            ci_level=0.95,
            random_state=123,
        )
        window.mediation_page._render_result(med_config, med_result)
        self.assertIn("table", window.mediation_page.txt_log.toHtml().lower())
        window.mediation_page.export_results()

        window.heterogeneity_page.refresh_vars()
        window.heterogeneity_page.combo_group.setCurrentText("group_bucket")
        window.heterogeneity_page.run_heterogeneity()
        self.assertIn("table", window.heterogeneity_page.txt_log.toHtml().lower())

        reg.export_results()
        window.export_page.export_stata_code()
        window.export_page.export_all_regression_tables()
        window.export_page.export_stats_tables()
        window.export_page.export_csv()
        window.export_page.export_excel()

        self.assertTrue((out_dir / "descriptive_stats.docx").exists())
        self.assertTrue((out_dir / "baseline_regression.docx").exists())
        self.assertTrue((out_dir / "baseline_regression_stata.do").exists())
        self.assertTrue((out_dir / "robustness_results.docx").exists())
        self.assertTrue((out_dir / "endogeneity_results.docx").exists())
        self.assertTrue((out_dir / "mediation_results.docx").exists())
        self.assertTrue((out_dir / "moderation_results.docx").exists())
        self.assertTrue((out_dir / "replication_code.do").exists())
        self.assertTrue((out_dir / "all_regression_tables.docx").exists())
        self.assertTrue((out_dir / "descriptive_stats_tables.docx").exists())
        self.assertTrue((out_dir / "processed_data.csv").exists())
        self.assertTrue((out_dir / "processed_data.xlsx").exists())


if __name__ == "__main__":
    unittest.main()
