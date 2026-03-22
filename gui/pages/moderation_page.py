from PyQt5.QtWidgets import (
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QComboBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.econometrics import Econometrics
from core.exporter import Exporter


class ModerationPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.exporter = Exporter()
        self.current_export_sections = []
        self.current_result = None
        self.current_config = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        mod_group = QGroupBox("调节效应检验配置")
        mod_layout = QVBoxLayout()
        mod_layout.setSpacing(12)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(QLabel("选择调节变量 (Moderator):"))
        self.combo_mod = QComboBox()
        row1.addWidget(self.combo_mod, 1)
        row1.addStretch()
        mod_layout.addLayout(row1)

        btn_run = QPushButton("执行交互项回归检验")
        btn_run.setProperty("class", "action-btn")
        btn_run.clicked.connect(self.run_moderation)
        mod_layout.addWidget(btn_run)

        mod_group.setLayout(mod_layout)
        layout.addWidget(mod_group)

        summary_card = QFrame()
        summary_card.setObjectName("InlineStatusCard")
        summary_layout = QVBoxLayout(summary_card)
        summary_layout.setContentsMargins(14, 14, 14, 14)
        summary_layout.setSpacing(8)

        title = QLabel("结果速览")
        title.setProperty("role", "page-subtitle")
        summary_layout.addWidget(title)

        self.lbl_summary = QLabel("运行后，这里会先概括交互项的系数方向、显著性和调节含义。")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setProperty("role", "section-note")
        summary_layout.addWidget(self.lbl_summary)
        layout.addWidget(summary_card)

        output_group = QGroupBox("调节效应回归结果")
        output_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("这里将输出交互项的回归结果...")
        self.txt_log.setMinimumHeight(520)
        output_layout.addWidget(self.txt_log)

        self.btn_export = QPushButton("导出 Word 三线表")
        self.btn_export.setProperty("class", "action-btn")
        self.btn_export.clicked.connect(self.export_results)
        output_layout.addWidget(self.btn_export)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group, 1)

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            return
        current_mod = self.combo_mod.currentText()
        self.combo_mod.clear()
        self.combo_mod.addItems(state.vars_config.get("Moderators", []))
        if current_mod in state.vars_config.get("Moderators", []):
            self.combo_mod.setCurrentText(current_mod)

    def _build_summary(self, x, mod_var, interaction_name, result):
        focus = Econometrics.focus_row(result, interaction_name)
        coef = focus.get("coef")
        p_value = focus.get("p_value")
        if coef is None:
            return f"交互项 {x}×{mod_var} 未能稳定识别，请检查样本或共线性。"

        if p_value is not None and p_value < 0.05:
            effect_text = "提示调节效应显著存在"
        elif p_value is not None and p_value < 0.1:
            effect_text = "提示调节效应边际显著"
        else:
            effect_text = "暂未发现显著调节效应"

        direction = "增强" if coef > 0 else "削弱" if coef < 0 else "影响接近零"
        return (
            f"交互项 {x}×{mod_var} 的系数为 {coef:.4f}，{effect_text}。"
            f"从方向看，{mod_var} 对 {x} 作用于因变量的边际影响表现为{direction}。"
        )

    def run_moderation(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            return

        mod_var = self.combo_mod.currentText()
        x_vars = state.vars_config.get("X", [])
        y_vars = state.vars_config.get("Y", [])

        if not mod_var or not x_vars or not y_vars:
            QMessageBox.warning(self, "警告", "请确保在上传页面配置了目标 Y、核心解释 X，以及至少一个调节变量。")
            return

        y = y_vars[0]
        x = x_vars[0]
        controls = [var for var in state.vars_config.get("Controls", []) if var in state.df.columns and var not in [y, x, mod_var]]

        df = state.df.copy()
        interaction_name = f"{x}_X_{mod_var}"
        df[interaction_name] = df[x] * df[mod_var]

        try:
            base_config = self.main_window.regression_page.get_model_config(show_messages=False)
            if base_config:
                config = {
                    **base_config,
                    "controls": controls,
                }
                entity_col = config["entity_col"]
                time_col = config["time_col"]
                fe_entity = config["fe_entity"]
                fe_time = config["fe_time"]
                other_fe_vars = config.get("other_fe_vars", [])
                interaction_fe_pairs = config.get("interaction_fe_pairs", [])
                cov_type = config["cov_type"]
                cluster_cols = config["cluster_cols"]
            else:
                config = {
                    "controls": controls,
                    "fe_entity": False,
                    "fe_time": False,
                    "other_fe_vars": [],
                    "interaction_fe_pairs": [],
                }
                entity_col = None
                time_col = None
                fe_entity = False
                fe_time = False
                other_fe_vars = []
                interaction_fe_pairs = []
                cov_type = "robust"
                cluster_cols = []

            res, _ = Econometrics.run_regression(
                df,
                y,
                [x, mod_var, interaction_name],
                entity_col=entity_col,
                time_col=time_col,
                fe_entity=fe_entity,
                fe_time=fe_time,
                other_fe_vars=other_fe_vars,
                interaction_fe_pairs=interaction_fe_pairs,
                cov_type=cov_type,
                cluster_cols=cluster_cols,
                control_vars=controls,
            )

            indicator_rows, stats_rows = self.exporter.build_standard_notes(config, res)
            model_column = self.exporter.build_model_column_from_result(
                res,
                dep_var_label=y,
                column_label="调节回归",
                indicator_rows=indicator_rows,
                stats_rows=stats_rows,
                label_map={"const": "常数项", interaction_name: f"{x}×{mod_var}"},
            )
            self.current_result = res
            self.current_config = config
            self.current_export_sections = [
                {
                    "type": "regression",
                    "title": "表：调节效应回归结果",
                    "model_columns": [model_column],
                }
            ]
            self.lbl_summary.setText(self._build_summary(x, mod_var, interaction_name, res))
            self.txt_log.setHtml(
                self.exporter.render_regression_three_line_html(
                    [model_column],
                    title="表：调节效应回归结果",
                )
            )
        except Exception as exc:
            self.current_result = None
            self.current_export_sections = []
            self.txt_log.setPlainText(f"执行失败: {exc}")
            QMessageBox.critical(self, "失败", str(exc))

    def export_results(self):
        if self.current_result is None or not self.current_export_sections:
            QMessageBox.warning(self, "提示", "请先运行一次调节效应回归。")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 Word",
            "Moderation_Results.docx",
            "Word Documents (*.docx)",
        )
        if not file_path:
            return

        try:
            self.exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(self, "成功", f"调节效应结果已导出到：{file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
