import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QComboBox, QGroupBox, QTextEdit, QMessageBox, QTabWidget,
    QTableWidget, QTableWidgetItem, QHeaderView
)

from core.econometrics import Econometrics
from core.econometrics_did import run_did_twfe, run_parallel_trends_test, run_psm, run_placebo_did
from core.exporter import Exporter

class DIDPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.exporter = Exporter()
        self.current_export_sections = []
        self.current_did_result = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        self.tabs = QTabWidget()

        # Tab 1: Configuration & Basic DID
        tab_config = QWidget()
        layout_config = QVBoxLayout(tab_config)

        group_config = QGroupBox("1. 双重差分设定")
        vbox_config = QVBoxLayout()
        
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("处理组虚拟变量 (Treat):"))
        self.combo_treat = QComboBox()
        row1.addWidget(self.combo_treat)
        
        row1.addWidget(QLabel("期后虚拟变量 (Post):"))
        self.combo_post = QComboBox()
        row1.addWidget(self.combo_post)
        row1.addStretch()
        vbox_config.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("时间变量 (用于平行趋势):"))
        self.combo_time = QComboBox()
        row2.addWidget(self.combo_time)
        
        row2.addWidget(QLabel("政策实施年份 (Policy Year):"))
        self.combo_policy_year = QComboBox()
        row2.addWidget(self.combo_policy_year)
        row2.addStretch()
        vbox_config.addLayout(row2)

        lbl_spec = QLabel("注意：因变量(Y)和控制变量(Controls)将自动沿用基准回归页面的当前配置。")
        lbl_spec.setProperty("role", "section-note")
        vbox_config.addWidget(lbl_spec)

        btn_run_basic = QPushButton("运行基准 TWFE DID")
        btn_run_basic.setProperty("class", "action-btn")
        btn_run_basic.clicked.connect(self.run_basic_did)
        vbox_config.addWidget(btn_run_basic)

        group_config.setLayout(vbox_config)
        layout_config.addWidget(group_config)
        
        self.txt_log_basic = QTextEdit()
        self.txt_log_basic.setReadOnly(True)
        layout_config.addWidget(self.txt_log_basic, 1)

        self.tabs.addTab(tab_config, "基准 DID")

        # Tab 2: Parallel Trends
        tab_pt = QWidget()
        layout_pt = QVBoxLayout(tab_pt)
        
        btn_run_pt = QPushButton("执行平行趋势检验与动态效应")
        btn_run_pt.setProperty("class", "action-btn")
        btn_run_pt.clicked.connect(self.run_parallel_trends)
        layout_pt.addWidget(btn_run_pt)
        
        self.figure_pt = plt.figure(figsize=(7, 5), facecolor="#0f172a")
        self.canvas_pt = FigureCanvas(self.figure_pt)
        layout_pt.addWidget(self.canvas_pt, 1)
        
        self.tabs.addTab(tab_pt, "平行趋势")

        # Tab 3: PSM-DID
        tab_psm = QWidget()
        layout_psm = QVBoxLayout(tab_psm)
        
        btn_run_psm = QPushButton("1:1 最近邻倾向得分匹配 (Caliper=0.05)")
        btn_run_psm.setProperty("class", "action-btn")
        btn_run_psm.clicked.connect(self.run_psm_matching)
        layout_psm.addWidget(btn_run_psm)
        
        lbl_psm_note = QLabel("匹配完成后的平衡性检验表如下。基准 DID 现将在匹配样本上运行。")
        lbl_psm_note.setProperty("role", "section-note")
        layout_psm.addWidget(lbl_psm_note)
        
        self.table_psm = QTableWidget()
        layout_psm.addWidget(self.table_psm, 1)

        self.tabs.addTab(tab_psm, "PSM 匹配")

        # Tab 4: Placebo Test
        tab_placebo = QWidget()
        layout_placebo = QVBoxLayout(tab_placebo)
        
        btn_run_placebo = QPushButton("运行时间/结果安慰剂检验 (500 次重抽样)")
        btn_run_placebo.setProperty("class", "error-btn")
        btn_run_placebo.clicked.connect(self.run_placebo)
        layout_placebo.addWidget(btn_run_placebo)
        
        self.figure_placebo = plt.figure(figsize=(7, 5), facecolor="#0f172a")
        self.canvas_placebo = FigureCanvas(self.figure_placebo)
        layout_placebo.addWidget(self.canvas_placebo, 1)
        
        self.tabs.addTab(tab_placebo, "安慰剂检验")

        layout.addWidget(self.tabs)

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state: return
        all_vars = state.df.columns.tolist() if state.df is not None else []
        
        for combo in [self.combo_treat, self.combo_post, self.combo_time]:
            current = combo.currentText()
            combo.clear()
            combo.addItems(all_vars)
            if current in all_vars:
                combo.setCurrentText(current)
                
        time_var = self.combo_time.currentText()
        if time_var and state.df is not None and time_var in state.df.columns:
            unique_years = [str(int(y)) for y in sorted(state.df[time_var].dropna().unique()) if str(y).replace('.','').isdigit()]
            current_year = self.combo_policy_year.currentText()
            self.combo_policy_year.clear()
            self.combo_policy_year.addItems(unique_years)
            if current_year in unique_years:
                self.combo_policy_year.setCurrentText(current_year)

    def _get_base_config(self):
        config = self.main_window.regression_page.get_model_config(show_messages=False)
        if not config:
            QMessageBox.warning(self, "错误", "请先在基准回归页面设定主规格(Y, Controls, FE)。")
            return None
        return config

    def run_basic_did(self):
        config = self._get_base_config()
        if not config: return
        
        treat_var = self.combo_treat.currentText()
        post_var = self.combo_post.currentText()
        if not treat_var or not post_var:
            QMessageBox.warning(self, "错误", "请选择 Treat 和 Post 虚拟变量。")
            return
            
        try:
            res, model_type, did_var = run_did_twfe(
                config["df"], config["y_var"], treat_var, post_var,
                control_vars=config["controls"], entity_col=config["entity_col"], time_col=config["time_col"],
                fe_entity=config["fe_entity"], fe_time=config["fe_time"], other_fe_vars=config.get("other_fe_vars"),
                interaction_fe_pairs=config.get("interaction_fe_pairs"), cov_type=config["cov_type"], cluster_cols=config["cluster_cols"]
            )
            self.current_did_result = res
            
            indicator_rows, stats_rows = self.exporter.build_standard_notes(config, res)
            col = self.exporter.build_model_column_from_result(
                res, dep_var_label=config["y_var"], column_label="TWFE DID",
                indicator_rows=indicator_rows, stats_rows=stats_rows
            )
            html = self.exporter.render_regression_three_line_html([col], title="表：TWFE DID 基准回归")
            self.txt_log_basic.setHtml(html)
            self.current_export_sections = [{"type": "regression", "title": "表：TWFE DID 基准回归", "model_columns": [col]}]
            QMessageBox.information(self, "成功", "双重差分基准回归运行完成！")
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e))

    def _style_ax(self, ax):
        self.figure_pt.patch.set_facecolor("#0f172a")
        self.figure_placebo.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#111c2d")
        ax.grid(True, color="#274164", linestyle="--", linewidth=0.6, alpha=0.35)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    def run_parallel_trends(self):
        config = self._get_base_config()
        if not config: return
        treat_var = self.combo_treat.currentText()
        time_col = self.combo_time.currentText()
        policy_year = self.combo_policy_year.currentText()
        
        try:
            policy_year = int(policy_year)
            res, _, x_vars, rel_times = run_parallel_trends_test(
                config["df"], config["y_var"], treat_var, time_col, policy_year,
                control_vars=config["controls"], entity_col=config["entity_col"],
                fe_entity=config["fe_entity"], fe_time=config["fe_time"],
                other_fe_vars=config.get("other_fe_vars"), interaction_fe_pairs=config.get("interaction_fe_pairs"),
                cov_type=config["cov_type"], cluster_cols=config["cluster_cols"]
            )
            
            coefs = []
            cis_low = []
            cis_high = []
            for var in x_vars:
                coef = res.params.get(var, 0)
                se = res.bse.get(var, 0)
                coefs.append(coef)
                cis_low.append(coef - 1.96*se)
                cis_high.append(coef + 1.96*se)
                
            self.figure_pt.clear()
            ax = self.figure_pt.add_subplot(111)
            ax.errorbar(rel_times, coefs, yerr=[np.array(coefs)-np.array(cis_low), np.array(cis_high)-np.array(coefs)], 
                        fmt='o', color='teal', capsize=5, capthick=1.5, ecolor='lightseagreen')
            ax.axhline(0, color='red', linestyle='--', linewidth=1)
            ax.axvline(0, color='gray', linestyle=':', linewidth=1)
            ax.set_title("Parallel Trends and Dynamic Effects (Event Study)")
            ax.set_xlabel("Years Relative to Treatment")
            ax.set_ylabel("Estimated Coefficient")
            self._style_ax(ax)
            self.figure_pt.tight_layout()
            self.canvas_pt.draw_idle()
            QMessageBox.information(self, "成功", "平行趋势与动态效应检验完成！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"平行趋势检验失败: {str(e)}")

    def run_psm_matching(self):
        config = self._get_base_config()
        if not config: return
        treat_var = self.combo_treat.currentText()
        if not treat_var: return
        
        try:
            matched_df, balance_df = run_psm(config["df"], treat_var, config["controls"])
            
            self.table_psm.clear()
            self.table_psm.setRowCount(balance_df.shape[0])
            self.table_psm.setColumnCount(balance_df.shape[1])
            self.table_psm.setHorizontalHeaderLabels(balance_df.columns)
            
            for i in range(balance_df.shape[0]):
                for j in range(balance_df.shape[1]):
                    val = balance_df.iat[i, j]
                    text = f"{val:.3f}" if isinstance(val, (float, np.floating)) else str(val)
                    self.table_psm.setItem(i, j, QTableWidgetItem(text))
            self.table_psm.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
            
            QMessageBox.information(self, "完成", "PSM匹配与平衡性检验完毕。")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"PSM 匹配失败: {str(e)}")

    def run_placebo(self):
        config = self._get_base_config()
        if not config: return
        treat_var = self.combo_treat.currentText()
        post_var = self.combo_post.currentText()
        time_col = self.combo_time.currentText()
        
        try:
            results = run_placebo_did(
                config["df"], config["y_var"], treat_var, post_var, time_col,
                control_vars=config["controls"], entity_col=config["entity_col"],
                fe_entity=config["fe_entity"], fe_time=config["fe_time"],
                other_fe_vars=config.get("other_fe_vars"), interaction_fe_pairs=config.get("interaction_fe_pairs"),
                cov_type=config["cov_type"], cluster_cols=config["cluster_cols"], reps=500
            )
            
            self.figure_placebo.clear()
            ax = self.figure_placebo.add_subplot(111)
            ax.hist(results["placebo_coefs"], bins=30, color='teal', alpha=0.7, density=True)
            ax.axvline(results["true_coef"], color='red', linestyle='-', linewidth=2, label=f"True Coef = {results['true_coef']:.4f}")
            ax.set_title("Placebo Test: Distribution of Estimated Coefficients")
            ax.set_xlabel("Estimated Coefficient")
            ax.set_ylabel("Density")
            ax.legend()
            self._style_ax(ax)
            self.figure_placebo.tight_layout()
            self.canvas_placebo.draw_idle()
            
            QMessageBox.information(self, "完成", "安慰剂检验完成！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"安慰剂检验失败: {str(e)}")
