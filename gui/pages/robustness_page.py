import pandas as pd
from PyQt5.QtWidgets import (
    QButtonGroup,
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


# 每项预设稳健性检验对应的学术威胁类型
THREAT_MAP = {
    "Baseline": "——",
    "Winsorize_2pct": "测量误差 / 极端值",
    "Exclude_2020_2022": "样本边界 / 外部冲击",
    "Subsample_80pct": "样本代表性",
    "Placebo_Lead1": "识别策略（时序假设）",
    "Placebo_Lag1": "识别策略（时序假设）",
}


class RobustnessPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_summary_df = pd.DataFrame()
        self.current_export_sections = []
        self.exporter = Exporter()
        self.step_titles = [
            "1. 方案说明",
            "2. 结果矩阵",
            "3. 运行日志",
        ]
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        intro = QLabel("稳健性页会沿用基准回归当前规格。结果矩阵前会先用一句话概括基准结果和整体稳健性表现。")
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
        self.step_stack.addWidget(self._build_intro_step())
        self.step_stack.addWidget(self._build_results_step())
        self.step_stack.addWidget(self._build_log_step())
        layout.addWidget(self.step_stack, 1)

        self._set_step(0)

    def _build_intro_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("稳健性方案")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        self.lbl_spec_hint = QLabel("当前将沿用基准回归页的主规格。")
        self.lbl_spec_hint.setWordWrap(True)
        self.lbl_spec_hint.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_spec_hint)

        note = QLabel(
            "预设包含：2% 缩尾、剔除 2020-2022、80% 子样本、替代 Y、替代 X、"
            "核心解释变量滞后项和超前项安慰剂。"
        )
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        threat_note = QLabel(
            "⚠ 每项检验均已标注对应学术威胁（测量误差 / 样本边界 / 识别策略等），"
            "结果矩阵的 Threat 列会自动填充。"
        )
        threat_note.setWordWrap(True)
        threat_note.setProperty("role", "section-note")
        group_layout.addWidget(threat_note)

        action_row = QHBoxLayout()
        action_row.addStretch()
        self.btn_run_suite = QPushButton("运行稳健性组合")
        self.btn_run_suite.setProperty("class", "action-btn")
        self.btn_run_suite.clicked.connect(self.run_suite)
        action_row.addWidget(self.btn_run_suite)
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_results_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        summary_card = QFrame()
        summary_card.setObjectName("InlineStatusCard")
        summary_layout = QVBoxLayout(summary_card)
        summary_layout.setContentsMargins(14, 14, 14, 14)
        summary_layout.setSpacing(8)

        title = QLabel("稳健性速览")
        title.setProperty("role", "page-subtitle")
        summary_layout.addWidget(title)

        self.lbl_result_summary = QLabel("运行后，这里会概括基准结果、成功规格数量以及系数方向是否稳定。")
        self.lbl_result_summary.setWordWrap(True)
        self.lbl_result_summary.setProperty("role", "section-note")
        summary_layout.addWidget(self.lbl_result_summary)
        layout.addWidget(summary_card)

        table_group = QGroupBox("稳健性矩阵")
        table_layout = QVBoxLayout()
        self.table_results = QTextEdit()
        self.table_results.setReadOnly(True)
        self.table_results.setMinimumHeight(520)
        table_layout.addWidget(self.table_results)

        self.btn_export = QPushButton("导出 Word 三线表")
        self.btn_export.setProperty("class", "action-btn")
        self.btn_export.clicked.connect(self.export_results)
        table_layout.addWidget(self.btn_export)

        table_group.setLayout(table_layout)
        layout.addWidget(table_group, 1)
        return page

    def _build_log_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        log_group = QGroupBox("运行日志")
        log_layout = QVBoxLayout()
        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setFontFamily("Cascadia Mono")
        self.text_log.setLineWrapMode(QTextEdit.NoWrap)
        self.text_log.setMinimumHeight(520)
        log_layout.addWidget(self.text_log)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group, 1)
        return page

    def _set_step(self, index):
        self.step_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.step_buttons):
            button.setChecked(button_index == index)

    def refresh_vars(self):
        config = self.main_window.regression_page.get_model_config(show_messages=False)
        if config:
            hdfe_text = "、".join(config.get("selected_fe_vars", [])) if config.get("selected_fe_vars") else "无"
            interaction_text = (
                "、".join(f"{left}×{right}" for left, right in config.get("interaction_fe_pairs", []))
                if config.get("interaction_fe_pairs")
                else "无"
            )
            self.lbl_spec_hint.setText(
                "当前沿用基准回归规格："
                f"Y={config['y_var']}，X={config['x_var']}，Controls={len(config['controls'])}，"
                f"固定效应={hdfe_text}，交乘FE={interaction_text}，SE={config['se_desc']}"
            )
        else:
            self.lbl_spec_hint.setText("当前将沿用基准回归页的主规格。")

    def _fill_table(self, df):
        if df is None or df.empty:
            self.table_results.clear()
            self.current_export_sections = []
            return
        self.current_export_sections = [
            {
                "type": "dataframe",
                "title": "表：稳健性结果矩阵",
                "df": df,
                "include_index": False,
            }
        ]
        self.table_results.setHtml(
            self.exporter.render_dataframe_three_line_html(
                df,
                title="表：稳健性结果矩阵",
                include_index=False,
            )
        )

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

    def _build_summary(self, summary_df):
        if summary_df.empty:
            return "本次稳健性检验未返回可用结果。"

        ok_df = summary_df[summary_df["Status"] == "ok"].copy()
        if ok_df.empty:
            return "所有预设稳健性规格都未能成功估计，请检查主规格与样本结构。"

        baseline_row = ok_df[ok_df["Specification"] == "Baseline"]
        if baseline_row.empty:
            baseline_row = ok_df.head(1)
        baseline_row = baseline_row.iloc[0]

        baseline_coef = baseline_row.get("Coef", float("nan"))
        baseline_p = baseline_row.get("PValue", float("nan"))
        same_sign_count = int((ok_df["Coef"].fillna(0) * baseline_coef >= 0).sum()) if pd.notna(baseline_coef) else 0

        return (
            f"共成功估计 {len(ok_df)} 个稳健性规格；基准规格中核心系数为 {baseline_coef:.4f}，"
            f"{self._format_significance(baseline_p)}。其中 {same_sign_count} 个成功规格与基准系数同号。"
        )

    def run_suite(self):
        config = self.main_window.regression_page.get_model_config(show_messages=True)
        if not config:
            return

        try:
            summary_df, log_text = Econometrics.run_robustness_suite(
                config["df"],
                config["y_var"],
                config["x_var"],
                control_vars=config["controls"],
                replace_y_vars=config["replace_y_vars"],
                replace_x_vars=config["replace_x_vars"],
                entity_col=config["entity_col"],
                time_col=config["time_col"],
                fe_entity=config["fe_entity"],
                fe_time=config["fe_time"],
                other_fe_vars=config.get("other_fe_vars", []),
                interaction_fe_pairs=config.get("interaction_fe_pairs", []),
                cov_type=config["cov_type"],
                cluster_cols=config["cluster_cols"],
            )

            # 添加 Threat 威胁映射列
            if "Specification" in summary_df.columns:
                summary_df.insert(
                    1,
                    "Threat",
                    summary_df["Specification"].map(
                        lambda s: next(
                            (v for k, v in THREAT_MAP.items() if k in str(s)),
                            "变量替换",
                        )
                    ),
                )
            self.current_summary_df = summary_df
            self.lbl_result_summary.setText(self._build_summary(summary_df))
            self._fill_table(summary_df)
            self.text_log.setPlainText(log_text)
            self._set_step(1)
            QMessageBox.information(self, "完成", "稳健性检验已完成。")
        except Exception as exc:
            QMessageBox.critical(self, "失败", str(exc))

    def export_results(self):
        if self.current_summary_df.empty or not self.current_export_sections:
            QMessageBox.warning(self, "提示", "请先运行一次稳健性检验。")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 Word",
            "Robustness_Results.docx",
            "Word Documents (*.docx)",
        )
        if not file_path:
            return

        try:
            self.exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(self, "成功", f"稳健性结果已导出到：{file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
