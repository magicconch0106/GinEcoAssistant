import pandas as pd
from PyQt5.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.econometrics import Econometrics
from core.exporter import Exporter


class EndogeneityPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_result = None
        self.current_export_sections = []
        self.exporter = Exporter()
        self.step_titles = [
            "1. 工具变量设置",
            "2. 诊断结果",
            "3. 估计输出",
        ]
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        intro = QLabel("本页默认沿用基准回归页当前规格。诊断结果会先用一句话概括，再分表展示检验和第一阶段信息。")
        intro.setWordWrap(True)
        intro.setProperty("role", "section-note")
        layout.addWidget(intro)

        nav_frame = QFrame()
        nav_frame.setObjectName("StepNavigator")
        nav_layout = QHBoxLayout(nav_frame)
        nav_layout.setContentsMargins(10, 10, 10, 10)
        nav_layout.setSpacing(10)

        self.step_group = QButtonGroup(self)
        self.step_group.setExclusive(True)
        self.step_buttons = []
        for index, title in enumerate(self.step_titles):
            button = QPushButton(title)
            button.setCheckable(True)
            button.setProperty("step-nav", "true")
            button.clicked.connect(lambda checked, i=index: self._set_step(i))
            self.step_group.addButton(button, index)
            self.step_buttons.append(button)
            nav_layout.addWidget(button)
        layout.addWidget(nav_frame)

        self.step_stack = QStackedWidget()
        self.step_stack.addWidget(self._build_config_step())
        self.step_stack.addWidget(self._build_diagnostics_step())
        self.step_stack.addWidget(self._build_output_step())
        layout.addWidget(self.step_stack, 1)

        self._set_step(0)

    def _build_config_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("工具变量与 2SLS 设置")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        self.lbl_spec_hint = QLabel("当前将沿用基准回归页的 Y / Controls / FE / 标准误规格。")
        self.lbl_spec_hint.setWordWrap(True)
        self.lbl_spec_hint.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_spec_hint)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("待处理的内生解释变量:"))
        self.combo_endog_x = QComboBox()
        row1.addWidget(self.combo_endog_x, 1)
        group_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("手动指定工具变量:"))
        self.combo_iv = QComboBox()
        self.combo_iv.addItem("未指定，自动使用滞后一期")
        row2.addWidget(self.combo_iv, 1)
        group_layout.addLayout(row2)

        self.chk_auto_lag = QCheckBox("当未指定工具变量时，自动使用 L1(X)")
        self.chk_auto_lag.setChecked(True)
        group_layout.addWidget(self.chk_auto_lag)

        action_row = QHBoxLayout()
        action_row.addStretch()
        self.btn_run = QPushButton("执行内生性分析")
        self.btn_run.setProperty("class", "action-btn")
        self.btn_run.clicked.connect(self.run_analysis)
        action_row.addWidget(self.btn_run)
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_diagnostics_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        summary_card = QFrame()
        summary_card.setObjectName("InlineStatusCard")
        summary_layout = QVBoxLayout(summary_card)
        summary_layout.setContentsMargins(14, 14, 14, 14)
        summary_layout.setSpacing(8)

        title = QLabel("诊断速览")
        title.setProperty("role", "page-subtitle")
        summary_layout.addWidget(title)

        self.lbl_result_summary = QLabel("运行后，这里会先概括 OLS 与 IV 系数差异，以及 Wu-Hausman 的结论。")
        self.lbl_result_summary.setWordWrap(True)
        self.lbl_result_summary.setProperty("role", "section-note")
        summary_layout.addWidget(self.lbl_result_summary)
        layout.addWidget(summary_card)

        tests_group = QGroupBox("检验结果")
        tests_layout = QVBoxLayout()
        tests_layout.addWidget(QLabel("Durbin / Wu-Hausman / 过度识别检验"))
        self.table_tests = QTableWidget()
        tests_layout.addWidget(self.table_tests)
        tests_layout.addWidget(QLabel("第一阶段诊断"))
        self.table_first_stage = QTableWidget()
        tests_layout.addWidget(self.table_first_stage)
        tests_group.setLayout(tests_layout)
        layout.addWidget(tests_group, 1)

        # 弱 IV 诊断卡片
        iv_strength_card = QFrame()
        iv_strength_card.setObjectName("InlineStatusCard")
        iv_strength_layout = QVBoxLayout(iv_strength_card)
        iv_strength_layout.setContentsMargins(14, 14, 14, 14)
        iv_strength_layout.setSpacing(8)
        iv_title = QLabel("工具变量强度诊断")
        iv_title.setProperty("role", "page-subtitle")
        iv_strength_layout.addWidget(iv_title)
        self.lbl_iv_strength = QLabel("运行后将显示第一阶段 F-statistic 与 Stock-Yogo 10% 临界值（16.38）的对比。")
        self.lbl_iv_strength.setWordWrap(True)
        self.lbl_iv_strength.setProperty("role", "section-note")
        iv_strength_layout.addWidget(self.lbl_iv_strength)
        layout.addWidget(iv_strength_card)
        return page

    def _build_output_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("完整估计输出")
        group_layout = QVBoxLayout()
        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setFontFamily("Cascadia Mono")
        self.text_log.setLineWrapMode(QTextEdit.NoWrap)
        self.text_log.setMinimumHeight(520)
        group_layout.addWidget(self.text_log)

        self.btn_export = QPushButton("导出 Word 三线表")
        self.btn_export.setProperty("class", "action-btn")
        self.btn_export.clicked.connect(self.export_results)
        group_layout.addWidget(self.btn_export)

        group.setLayout(group_layout)
        layout.addWidget(group, 1)
        return page

    def _set_step(self, index):
        self.step_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.step_buttons):
            button.setChecked(button_index == index)

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            return

        current_x = self.combo_endog_x.currentText()
        current_iv = self.combo_iv.currentText()

        x_vars = state.vars_config.get("X", [])
        iv_vars = state.vars_config.get("Instruments", [])

        self.combo_endog_x.clear()
        self.combo_endog_x.addItems(x_vars)
        if current_x in x_vars:
            self.combo_endog_x.setCurrentText(current_x)

        self.combo_iv.clear()
        self.combo_iv.addItem("未指定，自动使用滞后一期")
        self.combo_iv.addItems(iv_vars)
        if current_iv in iv_vars:
            self.combo_iv.setCurrentText(current_iv)

        base_config = self.main_window.regression_page.get_model_config(show_messages=False)
        if base_config:
            fe_text = "、".join(base_config.get("selected_fe_vars", [])) if base_config.get("selected_fe_vars") else "无"
            interaction_text = (
                "、".join(f"{left}×{right}" for left, right in base_config.get("interaction_fe_pairs", []))
                if base_config.get("interaction_fe_pairs")
                else "无"
            )
            self.lbl_spec_hint.setText(
                "当前沿用基准回归规格："
                f"Y={base_config['y_var']}，Controls={len(base_config['controls'])}，"
                f"固定效应={fe_text}，交乘FE={interaction_text}，SE={base_config['se_desc']}"
            )
        else:
            self.lbl_spec_hint.setText("当前将沿用基准回归页的 Y / Controls / FE / 标准误规格。")

    def _fill_table(self, table_widget, df):
        table_widget.clear()
        if df is None or df.empty:
            table_widget.setRowCount(0)
            table_widget.setColumnCount(0)
            return

        table_widget.setRowCount(df.shape[0])
        table_widget.setColumnCount(df.shape[1] + 1)
        headers = ["Name"] + [str(col) for col in df.columns]
        table_widget.setHorizontalHeaderLabels(headers)

        for i in range(df.shape[0]):
            table_widget.setItem(i, 0, QTableWidgetItem(str(df.index[i])))
            for j in range(df.shape[1]):
                value = df.iat[i, j]
                if isinstance(value, float):
                    text = f"{value:.4f}" if pd.notna(value) else ""
                else:
                    text = "" if pd.isna(value) else str(value)
                table_widget.setItem(i, j + 1, QTableWidgetItem(text))

        table_widget.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

    def _format_significance(self, p_value):
        if p_value is None or pd.isna(p_value):
            return "显著性无法判断"
        if p_value < 0.01:
            return "在 1% 水平显著"
        if p_value < 0.05:
            return "在 5% 水平显著"
        if p_value < 0.1:
            return "在 10% 水平边际显著"
        return "统计上不显著"

    def _build_summary(self, x_var, result):
        baseline_focus = result["baseline_focus"]
        iv_focus = result["iv_focus"]
        wu = result["diagnostics"]["wu_hausman"]

        baseline_coef = baseline_focus.get("coef", float("nan"))
        baseline_p = baseline_focus.get("p_value", float("nan"))
        iv_coef = iv_focus.get("coef", float("nan"))
        iv_p = iv_focus.get("p_value", float("nan"))

        if wu.get("valid") and pd.notna(wu.get("p_value")):
            if wu["p_value"] < 0.05:
                wu_text = f"Wu-Hausman p={wu['p_value']:.4f}，提示存在内生性证据。"
            else:
                wu_text = f"Wu-Hausman p={wu['p_value']:.4f}，暂未发现显著内生性证据。"
        else:
            wu_text = "Wu-Hausman 未返回稳定统计量。"

        return (
            f"OLS 中 {x_var} 的系数为 {baseline_coef:.4f}，{self._format_significance(baseline_p)}；"
            f"IV-2SLS 中该系数为 {iv_coef:.4f}，{self._format_significance(iv_p)}。"
            f"{wu_text} 工具变量为 {', '.join(result['instruments'])}。"
        )

    def run_analysis(self):
        config = self.main_window.regression_page.get_model_config(show_messages=True)
        if not config:
            return

        x_var = self.combo_endog_x.currentText() or config["x_var"]
        selected_iv = self.combo_iv.currentText()
        instrument_vars = []
        if selected_iv and not selected_iv.startswith("未指定"):
            instrument_vars = [selected_iv]
        elif not self.chk_auto_lag.isChecked():
            QMessageBox.warning(self, "提示", "请手动指定工具变量，或勾选自动使用滞后一期。")
            return

        try:
            result = Econometrics.run_endogeneity_analysis(
                config["df"],
                config["y_var"],
                x_var,
                control_vars=config["controls"],
                instrument_vars=instrument_vars,
                entity_col=config["entity_col"],
                time_col=config["time_col"],
                fe_entity=config["fe_entity"],
                fe_time=config["fe_time"],
                other_fe_vars=config.get("other_fe_vars", []),
                interaction_fe_pairs=config.get("interaction_fe_pairs", []),
                cov_type=config["cov_type"],
                cluster_cols=config["cluster_cols"],
            )
            self.current_result = result

            tests_df = pd.DataFrame(
                [
                    {
                        "Statistic": result["diagnostics"]["wu_hausman"]["stat"],
                        "PValue": result["diagnostics"]["wu_hausman"]["p_value"],
                        "Valid": result["diagnostics"]["wu_hausman"]["valid"],
                    },
                    {
                        "Statistic": result["diagnostics"]["durbin"]["stat"],
                        "PValue": result["diagnostics"]["durbin"]["p_value"],
                        "Valid": result["diagnostics"]["durbin"]["valid"],
                    },
                    {
                        "Statistic": result["diagnostics"]["sargan"]["stat"],
                        "PValue": result["diagnostics"]["sargan"]["p_value"],
                        "Valid": result["diagnostics"]["sargan"]["valid"],
                    },
                    {
                        "Statistic": result["diagnostics"]["basmann"]["stat"],
                        "PValue": result["diagnostics"]["basmann"]["p_value"],
                        "Valid": result["diagnostics"]["basmann"]["valid"],
                    },
                ],
                index=["Wu-Hausman", "Durbin", "Sargan", "Basmann"],
            )
            self._fill_table(self.table_tests, tests_df)
            self._fill_table(self.table_first_stage, result["diagnostics"]["first_stage"])

            summary_text = self._build_summary(x_var, result)
            self.lbl_result_summary.setText(summary_text)

            # 弱 IV 诊断卡片
            try:
                first_stage_diag = result["diagnostics"]["first_stage"]
                if hasattr(first_stage_diag, "loc"):
                    f_stat = first_stage_diag.iloc[0].get("f.stat", None) if len(first_stage_diag) > 0 else None
                else:
                    f_stat = None
                stock_yogo_10 = 16.38  # Stock-Yogo 10% maximal IV size
                if f_stat is not None and pd.notna(f_stat):
                    f_val = float(f_stat)
                    if f_val >= stock_yogo_10:
                        strength = "强工具变量 ✅"
                        color = "#22c55e"
                    elif f_val >= 10:
                        strength = "边际工具变量 ⚠"
                        color = "#f59e0b"
                    else:
                        strength = "弱工具变量 ❌"
                        color = "#ef4444"
                    self.lbl_iv_strength.setText(
                        f"<span style='color:{color};font-weight:600;'>{strength}</span>"
                        f"&nbsp;&nbsp;|&nbsp;&nbsp;第一阶段 F = {f_val:.2f}"
                        f"&nbsp;&nbsp;|&nbsp;&nbsp;Stock-Yogo 10% 临界值 = {stock_yogo_10}"
                    )
                else:
                    self.lbl_iv_strength.setText("未能提取第一阶段 F-statistic，可能是 AbsorbingLS 模型。")
            except Exception:
                self.lbl_iv_strength.setText("弱 IV 诊断信息提取失败。")

            indicator_rows, baseline_stats_rows = self.exporter.build_standard_notes(config, result["baseline_result"])
            indicator_rows = [{"label": "工具变量", "value": "、".join(result["instruments"])}] + indicator_rows
            _, iv_stats_rows = self.exporter.build_standard_notes(config, result["iv_result"])
            baseline_column = self.exporter.build_model_column_from_result(
                result["baseline_result"],
                dep_var_label=config["y_var"],
                column_label="OLS/FE",
                indicator_rows=indicator_rows,
                stats_rows=baseline_stats_rows,
                label_map={"const": "常数项"},
            )
            iv_column = self.exporter.build_model_column_from_result(
                result["iv_result"],
                dep_var_label=config["y_var"],
                column_label="IV-2SLS",
                indicator_rows=indicator_rows,
                stats_rows=iv_stats_rows,
                label_map={"const": "常数项"},
            )
            diagnostics_html = self.exporter.render_dataframe_three_line_html(
                tests_df,
                title="表：内生性诊断",
                include_index=True,
            )
            first_stage_html = self.exporter.render_dataframe_three_line_html(
                result["diagnostics"]["first_stage"],
                title="表：第一阶段诊断",
                include_index=True,
            )
            html = self.exporter.render_regression_three_line_html(
                [baseline_column, iv_column],
                title="表：内生性与 IV-2SLS 结果",
            )
            self.current_export_sections = [
                {
                    "type": "regression",
                    "title": "表：内生性与 IV-2SLS 结果",
                    "model_columns": [baseline_column, iv_column],
                },
                {
                    "type": "dataframe",
                    "title": "表：内生性诊断",
                    "df": tests_df,
                    "include_index": True,
                },
                {
                    "type": "dataframe",
                    "title": "表：第一阶段诊断",
                    "df": result["diagnostics"]["first_stage"],
                    "include_index": True,
                },
            ]
            self.text_log.setHtml(html + "<div style='height:16px'></div>" + diagnostics_html + "<div style='height:16px'></div>" + first_stage_html)
            self._set_step(1)
            QMessageBox.information(self, "完成", "内生性检验与 2SLS 已完成。")
        except Exception as exc:
            QMessageBox.critical(self, "失败", str(exc))

    def export_results(self):
        if self.current_result is None or not self.current_export_sections:
            QMessageBox.warning(self, "提示", "请先运行一次内生性分析。")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 Word",
            "Endogeneity_Results.docx",
            "Word Documents (*.docx)",
        )
        if not file_path:
            return

        try:
            self.exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(self, "成功", f"内生性结果已导出到：{file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
