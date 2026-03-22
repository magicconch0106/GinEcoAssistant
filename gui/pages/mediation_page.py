import pandas as pd

from PyQt5.QtCore import QObject, QThread, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.data_manager import DataManager
from core.econometrics import Econometrics
from core.exporter import Exporter


class MediationWorker(QObject):
    progress_changed = pyqtSignal(int, str)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, config, bootstrap_enabled, bootstrap_reps, ci_level):
        super().__init__()
        self.config = config
        self.bootstrap_enabled = bootstrap_enabled
        self.bootstrap_reps = bootstrap_reps
        self.ci_level = ci_level

    def _emit_progress(self, progress, message):
        progress = max(0, min(100, int(progress)))
        self.progress_changed.emit(progress, message)

    @pyqtSlot()
    def run(self):
        try:
            result = Econometrics.run_mediation_analysis(
                self.config["df"],
                self.config["y_var"],
                self.config["x_var"],
                self.config["mediator_var"],
                control_vars=self.config["controls"],
                entity_col=self.config["entity_col"],
                time_col=self.config["time_col"],
                fe_entity=self.config["fe_entity"],
                fe_time=self.config["fe_time"],
                other_fe_vars=self.config.get("other_fe_vars", []),
                interaction_fe_pairs=self.config.get("interaction_fe_pairs", []),
                cov_type=self.config["cov_type"],
                cluster_cols=self.config["cluster_cols"],
                method=self.config["method"],
                bootstrap=self.bootstrap_enabled,
                bootstrap_reps=self.bootstrap_reps,
                ci_level=self.ci_level,
                progress_callback=self._emit_progress,
            )
            self.finished.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class MediationPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.worker_thread = None
        self.worker = None
        self.active_config = None
        self.current_result = None
        self.current_export_sections = []
        self.exporter = Exporter()
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        config_group = QGroupBox("1. 中介机制配置")
        config_layout = QVBoxLayout()
        config_layout.setSpacing(12)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(QLabel("中介变量 (Mediator):"))
        self.combo_med = QComboBox()
        row1.addWidget(self.combo_med, 1)
        row1.addWidget(QLabel("检验方法:"))
        self.radio_2step = QRadioButton("两步法")
        self.radio_3step = QRadioButton("三步法")
        self.radio_2step.setChecked(True)
        row1.addWidget(self.radio_2step)
        row1.addWidget(self.radio_3step)
        row1.addStretch()
        config_layout.addLayout(row1)

        self.lbl_3step_warning = QLabel(
            "⚠ 三步法（Baron-Kenny）依赖 Sequential Ignorability 假设，"
            "易将混淆因素误判为中介。建议优先使用两步法（X→M 检验）或 Bootstrap 推断。"
        )
        self.lbl_3step_warning.setWordWrap(True)
        self.lbl_3step_warning.setProperty("role", "section-note")
        self.lbl_3step_warning.setStyleSheet("color: #f59e0b; font-weight: 500;")
        self.lbl_3step_warning.setVisible(False)
        self.radio_3step.toggled.connect(self.lbl_3step_warning.setVisible)
        config_layout.addWidget(self.lbl_3step_warning)
        # row1 already added above with warning

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        self.chk_bootstrap = QCheckBox("补充 bootstrap 中介效应检验")
        self.chk_bootstrap.setChecked(True)
        self.chk_bootstrap.toggled.connect(self._toggle_bootstrap_controls)
        row2.addWidget(self.chk_bootstrap)

        row2.addWidget(QLabel("重复次数:"))
        self.spin_bootstrap = QSpinBox()
        self.spin_bootstrap.setRange(200, 5000)
        self.spin_bootstrap.setSingleStep(100)
        self.spin_bootstrap.setValue(1000)
        row2.addWidget(self.spin_bootstrap)

        row2.addWidget(QLabel("置信水平:"))
        self.spin_ci = QDoubleSpinBox()
        self.spin_ci.setRange(0.80, 0.99)
        self.spin_ci.setSingleStep(0.01)
        self.spin_ci.setDecimals(2)
        self.spin_ci.setValue(0.95)
        row2.addWidget(self.spin_ci)
        row2.addStretch()
        config_layout.addLayout(row2)

        self.lbl_spec = QLabel("当前会尽量沿用基准回归页的 Y / X / Controls / FE / 标准误规格。")
        self.lbl_spec.setWordWrap(True)
        self.lbl_spec.setProperty("role", "section-note")
        config_layout.addWidget(self.lbl_spec)

        note = QLabel("提示：面板数据下 bootstrap 默认按个体维度重抽样，以减少组内相关带来的偏误。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        config_layout.addWidget(note)

        action_row = QHBoxLayout()
        action_row.addStretch()
        self.btn_run = QPushButton("执行中介效应检验")
        self.btn_run.setProperty("class", "action-btn")
        self.btn_run.clicked.connect(self.run_mediation)
        action_row.addWidget(self.btn_run)
        config_layout.addLayout(action_row)

        config_group.setLayout(config_layout)
        layout.addWidget(config_group)

        progress_group = QGroupBox("2. 执行进度")
        progress_layout = QVBoxLayout()
        self.progress_card = QFrame()
        self.progress_card.setObjectName("InlineStatusCard")
        progress_card_layout = QVBoxLayout(self.progress_card)
        progress_card_layout.setContentsMargins(14, 14, 14, 14)
        progress_card_layout.setSpacing(10)

        self.lbl_progress = QLabel("就绪，等待开始。")
        self.lbl_progress.setProperty("role", "section-note")
        self.lbl_progress.setWordWrap(True)
        progress_card_layout.addWidget(self.lbl_progress)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("%p%")
        progress_card_layout.addWidget(self.progress_bar)

        progress_layout.addWidget(self.progress_card)
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)

        output_group = QGroupBox("3. 结果输出")
        output_layout = QVBoxLayout()

        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFontFamily("Cascadia Mono")
        self.txt_log.setLineWrapMode(QTextEdit.NoWrap)
        self.txt_log.setMinimumHeight(520)
        output_layout.addWidget(self.txt_log)

        self.btn_export = QPushButton("导出 Word 三线表")
        self.btn_export.setProperty("class", "action-btn")
        self.btn_export.clicked.connect(self.export_results)
        output_layout.addWidget(self.btn_export)

        output_group.setLayout(output_layout)
        layout.addWidget(output_group, 1)

        self._toggle_bootstrap_controls(True)

    def _toggle_bootstrap_controls(self, checked):
        self.spin_bootstrap.setEnabled(checked)
        self.spin_ci.setEnabled(checked)

    def _set_running_state(self, running, message=None):
        widgets = [
            self.combo_med,
            self.radio_2step,
            self.radio_3step,
            self.chk_bootstrap,
            self.spin_bootstrap,
            self.spin_ci,
        ]
        for widget in widgets:
            widget.setEnabled(not running)

        self.btn_run.setEnabled(not running)
        self.btn_run.setText("计算中..." if running else "执行中介效应检验")

        if message:
            self.lbl_progress.setText(message)

        if not running and self.progress_bar.value() < 100:
            self.progress_bar.setValue(0)

    def _cleanup_worker(self):
        self.worker = None
        self.worker_thread = None

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            return

        current_med = self.combo_med.currentText()
        mediators = state.vars_config.get("Mediators", [])
        self.combo_med.clear()
        self.combo_med.addItems(mediators)
        if current_med in mediators:
            self.combo_med.setCurrentText(current_med)

        base_config = self.main_window.regression_page.get_model_config(show_messages=False)
        if base_config:
            hdfe_text = "、".join(base_config.get("selected_fe_vars", [])) if base_config.get("selected_fe_vars") else "无"
            interaction_text = (
                "、".join(f"{left}×{right}" for left, right in base_config.get("interaction_fe_pairs", []))
                if base_config.get("interaction_fe_pairs")
                else "无"
            )
            self.lbl_spec.setText(
                "当前将沿用基准回归规格："
                f"Y={base_config['y_var']}，X={base_config['x_var']}，"
                f"Controls={len(base_config['controls'])}，"
                f"固定效应={hdfe_text}，"
                f"交乘FE={interaction_text}，"
                f"SE={base_config['se_desc']}"
            )
        else:
            self.lbl_spec.setText("当前会尽量沿用基准回归页的 Y / X / Controls / FE / 标准误规格。")

    def _build_analysis_config(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            QMessageBox.warning(self, "提示", "当前没有可用于机制检验的数据。")
            return None

        med_var = self.combo_med.currentText()
        if not med_var:
            QMessageBox.warning(self, "提示", "请先选择中介变量。")
            return None

        base_config = self.main_window.regression_page.get_model_config(show_messages=False)
        if base_config:
            y_var = base_config["y_var"]
            x_var = base_config["x_var"]
            controls = base_config["controls"]
            entity_col = base_config["entity_col"]
            time_col = base_config["time_col"]
            fe_entity = base_config["fe_entity"]
            fe_time = base_config["fe_time"]
            other_fe_vars = base_config.get("other_fe_vars", [])
            interaction_fe_pairs = base_config.get("interaction_fe_pairs", [])
            cov_type = base_config["cov_type"]
            cluster_cols = base_config["cluster_cols"]
            se_desc = base_config["se_desc"]
        else:
            y_vars = state.vars_config.get("Y", [])
            x_vars = state.vars_config.get("X", [])
            if not y_vars or not x_vars:
                QMessageBox.warning(self, "提示", "请先在上传页配置 Y 和 X，或在基准回归页选择当前规格。")
                return None
            y_var = y_vars[0]
            x_var = x_vars[0]
            controls = [
                var
                for var in state.vars_config.get("Controls", [])
                if var in state.df.columns and var not in [y_var, x_var, med_var]
            ]
            entity_col, time_col = DataManager.infer_panel_columns(state.df)
            fe_entity = False
            fe_time = False
            other_fe_vars = []
            interaction_fe_pairs = []
            cov_type = "robust"
            cluster_cols = []
            se_desc = "稳健标准误 (HC1)"

        controls = [var for var in controls if var != med_var]
        method = "three_step" if self.radio_3step.isChecked() else "two_step"
        return {
            "df": state.df,
            "y_var": y_var,
            "x_var": x_var,
            "mediator_var": med_var,
            "controls": controls,
            "entity_col": entity_col,
            "time_col": time_col,
            "fe_entity": fe_entity,
            "fe_time": fe_time,
            "other_fe_vars": other_fe_vars,
            "interaction_fe_pairs": interaction_fe_pairs,
            "cov_type": cov_type,
            "cluster_cols": cluster_cols,
            "se_desc": se_desc,
            "method": method,
        }

    def _render_result(self, config, result):
        self.current_result = result
        effects = result["effects"]
        method_name = "三步法" if config["method"] == "three_step" else "两步法"
        indicator_rows, mediator_stats_rows = self.exporter.build_standard_notes(config, result["mediator_result"])
        indicator_rows = [{"label": "方法", "value": method_name}] + indicator_rows

        columns = []
        if config["method"] == "three_step":
            _, total_stats_rows = self.exporter.build_standard_notes(config, result["total_result"])
            columns.append(
                self.exporter.build_model_column_from_result(
                    result["total_result"],
                    dep_var_label=config["y_var"],
                    column_label="总效应",
                    indicator_rows=indicator_rows,
                    stats_rows=total_stats_rows,
                    label_map={"const": "常数项"},
                )
            )
        _, joint_stats_rows = self.exporter.build_standard_notes(config, result["joint_result"])
        columns.append(
            self.exporter.build_model_column_from_result(
                result["mediator_result"],
                dep_var_label=config["mediator_var"],
                column_label="a 路径",
                indicator_rows=indicator_rows,
                stats_rows=mediator_stats_rows,
                label_map={"const": "常数项"},
            )
        )
        columns.append(
            self.exporter.build_model_column_from_result(
                result["joint_result"],
                dep_var_label=config["y_var"],
                column_label="联合方程",
                indicator_rows=indicator_rows,
                stats_rows=joint_stats_rows,
                label_map={"const": "常数项"},
            )
        )

        effects_df = pd.DataFrame(
            {
                "指标": ["a 路径", "b 路径", "总效应 c", "直接效应 c'", "间接效应 a*b"],
                "数值": [
                    f"{effects['a_path']:.4f}",
                    f"{effects['b_path']:.4f}",
                    f"{effects['total_effect']:.4f}",
                    f"{effects['direct_effect']:.4f}",
                    f"{effects['indirect_effect']:.4f}",
                ],
            }
        )
        self.current_export_sections = [
            {
                "type": "regression",
                "title": "表：中介机制回归结果",
                "model_columns": columns,
            },
            {
                "type": "dataframe",
                "title": "表：中介效应分解",
                "df": effects_df,
                "include_index": False,
            },
        ]

        html_parts = [
            self.exporter.render_regression_three_line_html(columns, title="表：中介机制回归结果"),
            "<div style='height:16px'></div>",
            self.exporter.render_dataframe_three_line_html(effects_df, title="表：中介效应分解"),
        ]

        if result["bootstrap"] is not None:
            boot = result["bootstrap"]
            boot_df = pd.DataFrame(
                {
                    "指标": [
                        "重复次数",
                        "抽样单位",
                        "失败抽样",
                        "间接效应点估计",
                        "Bootstrap 均值",
                        "Bootstrap 标准差",
                        f"{int(boot['ci_level'] * 100)}% CI",
                        "Bootstrap p-value",
                        "区间是否排除 0",
                    ],
                    "数值": [
                        f"{boot['reps_used']} / {boot['reps_requested']}",
                        boot["bootstrap_cluster_col"] or "观测值",
                        str(boot["failures"]),
                        f"{boot['observed_indirect']:.4f}",
                        f"{boot['bootstrap_mean']:.4f}",
                        f"{boot['bootstrap_std']:.4f}",
                        f"[{boot['ci_low']:.4f}, {boot['ci_high']:.4f}]",
                        f"{boot['p_value']:.4f}",
                        "是" if boot["indirect_significant"] else "否",
                    ],
                }
            )
            html_parts.extend(
                [
                    "<div style='height:16px'></div>",
                    self.exporter.render_dataframe_three_line_html(boot_df, title="表：Bootstrap 中介效应"),
                ]
            )
            self.current_export_sections.append(
                {
                    "type": "dataframe",
                    "title": "表：Bootstrap 中介效应",
                    "df": boot_df,
                    "include_index": False,
                }
            )

        self.txt_log.setHtml("".join(html_parts))

    def _on_progress_changed(self, value, message):
        self.progress_bar.setValue(value)
        self.lbl_progress.setText(message)

    def _on_worker_finished(self, result):
        config = self.active_config
        self.progress_bar.setValue(100)
        self.lbl_progress.setText("中介效应检验完成。")
        self._set_running_state(False)
        if config is not None:
            self._render_result(config, result)
        QMessageBox.information(self, "完成", "中介效应检验已完成。")

    def _on_worker_failed(self, error_text):
        self._set_running_state(False, "执行失败，请检查当前规格。")
        self.progress_bar.setValue(0)
        QMessageBox.critical(self, "失败", error_text)

    def _start_worker(self, config):
        bootstrap_enabled = self.chk_bootstrap.isChecked()
        bootstrap_reps = self.spin_bootstrap.value()
        ci_level = self.spin_ci.value()

        self.worker_thread = QThread(self)
        self.worker = MediationWorker(config, bootstrap_enabled, bootstrap_reps, ci_level)
        self.worker.moveToThread(self.worker_thread)

        self.worker_thread.started.connect(self.worker.run)
        self.worker.progress_changed.connect(self._on_progress_changed)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.finished.connect(self.worker_thread.quit)
        self.worker.failed.connect(self.worker_thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.worker_thread.finished.connect(self.worker_thread.deleteLater)
        self.worker_thread.finished.connect(self._cleanup_worker)
        self.worker_thread.start()

    def run_mediation(self):
        if self.worker_thread is not None and self.worker_thread.isRunning():
            QMessageBox.information(self, "提示", "当前已有一个中介效应检验正在运行，请等待完成。")
            return

        config = self._build_analysis_config()
        if not config:
            return

        self.active_config = config
        self.txt_log.setPlainText("正在准备中介效应检验，请稍候...\n")
        self.progress_bar.setValue(0)
        self._set_running_state(True, "正在启动机制检验...")
        self._start_worker(config)

    def export_results(self):
        if self.current_result is None or not self.current_export_sections:
            QMessageBox.warning(self, "提示", "请先运行一次中介效应检验。")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 Word",
            "Mediation_Results.docx",
            "Word Documents (*.docx)",
        )
        if not file_path:
            return

        try:
            self.exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(self, "成功", f"中介结果已导出到：{file_path}")
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
