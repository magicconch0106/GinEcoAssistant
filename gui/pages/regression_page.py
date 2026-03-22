import pandas as pd
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.data_manager import DataManager
from core.econometrics import Econometrics
from core.exporter import Exporter
from core.significance_adjuster import SignificanceAdjuster
from core.state_manager import ProjectState


class RegressionPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.exporter = Exporter()
        self.current_res = None
        self.current_table_columns = []
        self.current_export_sections = []
        self.last_regression_info = {}
        self.step_titles = [
            "1. 模型配置",
            "2. 结果输出",
            "3. 显著性调整",
        ]
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        intro = QLabel("先设定基准规格，再运行回归。结果页会先给一句系数与显著性的速览，再展示完整回归表。")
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
        self.step_stack.addWidget(self._build_result_step())
        self.step_stack.addWidget(self._build_magic_step())
        layout.addWidget(self.step_stack, 1)

        self.chk_enable_magic.toggled.connect(self._toggle_magic_controls)
        self.combo_se.currentIndexChanged.connect(self._update_cluster_controls)

        self._toggle_magic_controls(False)
        self._update_cluster_controls()
        self._update_magic_availability()
        self._set_step(0)

    def _build_config_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("基准回归配置")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        row1.addWidget(QLabel("被解释变量 (Y):"))
        self.combo_y = QComboBox()
        row1.addWidget(self.combo_y, 1)
        row1.addWidget(QLabel("核心解释变量 (X):"))
        self.combo_x = QComboBox()
        row1.addWidget(self.combo_x, 1)
        group_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        row2.addWidget(QLabel("标准误方案:"))
        self.combo_se = QComboBox()
        self.combo_se.addItems(
            [
                "普通标准误",
                "稳健标准误 (HC1)",
                "按个体聚类",
                "自定义聚类",
            ]
        )
        row2.addWidget(self.combo_se, 1)
        group_layout.addLayout(row2)

        row3 = QHBoxLayout()
        row3.setSpacing(12)
        self.lbl_cluster_hint = QLabel("聚类提示：当前使用普通标准误。")
        self.lbl_cluster_hint.setProperty("role", "section-note")
        row3.addWidget(self.lbl_cluster_hint, 2)

        self.lbl_cluster_1 = QLabel("聚类变量:")
        self.combo_cluster_1 = QComboBox()
        row3.addWidget(self.lbl_cluster_1)
        row3.addWidget(self.combo_cluster_1, 1)
        group_layout.addLayout(row3)

        fe_label = QLabel("固定效应")
        fe_label.setProperty("role", "page-subtitle")
        group_layout.addWidget(fe_label)

        fe_input_row = QHBoxLayout()
        fe_input_row.setSpacing(10)
        self.le_fe_input = QLineEdit()
        self.le_fe_input.setPlaceholderText("输入固定效应项，如 year 或 year#province")
        fe_input_row.addWidget(self.le_fe_input, 1)

        self.btn_add_fe = QPushButton("添加")
        self.btn_add_fe.setProperty("class", "action-btn")
        self.btn_add_fe.clicked.connect(self._add_fe_item)
        fe_input_row.addWidget(self.btn_add_fe)

        fe_hint = QLabel("支持单列名（如 year）或交乘形式（如 year#province）")
        fe_hint.setProperty("role", "section-note")
        fe_input_row.addWidget(fe_hint)
        group_layout.addLayout(fe_input_row)

        self.list_fe_items = QListWidget()
        self.list_fe_items.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_fe_items.setMaximumHeight(120)
        group_layout.addWidget(self.list_fe_items)

        fe_action_row = QHBoxLayout()
        self.btn_remove_fe = QPushButton("移除选中")
        self.btn_remove_fe.setProperty("class", "secondary-btn")
        self.btn_remove_fe.clicked.connect(self._remove_fe_items)
        fe_action_row.addWidget(self.btn_remove_fe)
        fe_action_row.addStretch()
        group_layout.addLayout(fe_action_row)

        self.lbl_controls = QLabel("当前 Controls：无")
        self.lbl_controls.setWordWrap(True)
        self.lbl_controls.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_controls)

        search_row = QHBoxLayout()
        search_row.setSpacing(12)
        search_row.addWidget(QLabel("控制变量搜寻上限:"))
        self.spin_max_controls = QSpinBox()
        self.spin_max_controls.setRange(1, 20)
        self.spin_max_controls.setValue(3)
        search_row.addWidget(self.spin_max_controls)

        self.btn_search_controls = QPushButton("搜寻最优 Controls")
        self.btn_search_controls.setProperty("class", "secondary-btn")
        self.btn_search_controls.clicked.connect(self.search_controls)
        search_row.addWidget(self.btn_search_controls)
        search_row.addStretch()
        group_layout.addLayout(search_row)

        self.lbl_search_hint = QLabel("说明：仅在当前已选 Controls 中做前向筛选，按 Adjusted R2 / R2 评估，不按显著性追星。")
        self.lbl_search_hint.setWordWrap(True)
        self.lbl_search_hint.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_search_hint)

        action_row = QHBoxLayout()
        action_row.addStretch()
        btn_run = QPushButton("执行基准回归")
        btn_run.setProperty("class", "action-btn")
        btn_run.clicked.connect(self.run_baseline)
        action_row.addWidget(btn_run)
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_result_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        summary_card = QFrame()
        summary_card.setObjectName("InlineStatusCard")
        summary_layout = QVBoxLayout(summary_card)
        summary_layout.setContentsMargins(14, 14, 14, 14)
        summary_layout.setSpacing(8)

        title = QLabel("结果速览")
        title.setProperty("role", "page-subtitle")
        summary_layout.addWidget(title)

        self.lbl_result_summary = QLabel("运行回归后，这里会先概括核心解释变量的系数方向、显著性和当前规格。")
        self.lbl_result_summary.setWordWrap(True)
        self.lbl_result_summary.setProperty("role", "section-note")
        summary_layout.addWidget(self.lbl_result_summary)
        layout.addWidget(summary_card)

        output_group = QGroupBox("完整回归输出")
        output_layout = QVBoxLayout()
        self.text_log = QTextEdit()
        self.text_log.setReadOnly(True)
        self.text_log.setFontFamily("Cascadia Mono")
        self.text_log.setLineWrapMode(QTextEdit.NoWrap)
        self.text_log.setMinimumHeight(520)
        output_layout.addWidget(self.text_log)

        btn_export = QPushButton("导出 Word 三线表与 Stata 指令")
        btn_export.setProperty("class", "action-btn")
        btn_export.clicked.connect(self.export_results)
        output_layout.addWidget(btn_export)
        output_group.setLayout(output_layout)
        layout.addWidget(output_group, 1)
        return page

    def _build_magic_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("显著性调整（教学演示）")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        note = QLabel("仅用于教学演示。该功能会直接修改当前样本，并把调整后的数据写回项目状态，因此应在基准回归完成后再决定是否执行。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        self.lbl_magic_context = QLabel("请先运行一次基准回归，然后再进入此步骤。")
        self.lbl_magic_context.setWordWrap(True)
        self.lbl_magic_context.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_magic_context)

        self.chk_enable_magic = QCheckBox("启用教学演示模式")
        group_layout.addWidget(self.chk_enable_magic)

        controls_row = QHBoxLayout()
        controls_row.setSpacing(12)

        controls_row.addWidget(QLabel("调整目标:"))
        self.combo_magic_target = QComboBox()
        self.combo_magic_target.addItems(["调整 Y", "调整 X"])
        controls_row.addWidget(self.combo_magic_target)

        controls_row.addWidget(QLabel("期望方向:"))
        self.combo_magic_dir = QComboBox()
        self.combo_magic_dir.addItems(["正向 (+)", "负向 (-)"])
        controls_row.addWidget(self.combo_magic_dir)

        controls_row.addWidget(QLabel("目标 p 值 <"))
        self.spin_p_val = QDoubleSpinBox()
        self.spin_p_val.setDecimals(3)
        self.spin_p_val.setSingleStep(0.01)
        self.spin_p_val.setValue(0.05)
        controls_row.addWidget(self.spin_p_val)

        controls_row.addWidget(QLabel("最大改动比例"))
        self.spin_ratio = QDoubleSpinBox()
        self.spin_ratio.setDecimals(2)
        self.spin_ratio.setSingleStep(0.01)
        self.spin_ratio.setValue(0.05)
        controls_row.addWidget(self.spin_ratio)

        self.btn_magic = QPushButton("执行教学演示")
        self.btn_magic.setProperty("class", "warn-btn")
        self.btn_magic.clicked.connect(self.run_magic)
        controls_row.addWidget(self.btn_magic)
        controls_row.addStretch()
        group_layout.addLayout(controls_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _set_step(self, index):
        if index == 2 and not self.step_buttons[2].isEnabled():
            return
        self.step_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.step_buttons):
            button.setChecked(button_index == index)

    def _toggle_magic_controls(self, checked):
        enabled = checked and self.step_buttons[2].isEnabled()
        self.combo_magic_target.setEnabled(enabled)
        self.combo_magic_dir.setEnabled(enabled)
        self.spin_p_val.setEnabled(enabled)
        self.spin_ratio.setEnabled(enabled)
        self.btn_magic.setEnabled(enabled)

    def _update_magic_availability(self):
        unlocked = self.current_res is not None and bool(self.last_regression_info)
        self.step_buttons[2].setEnabled(unlocked)
        self.chk_enable_magic.setEnabled(unlocked)
        if unlocked:
            y_var = self.last_regression_info.get("y_var", "Y")
            x_var = self.last_regression_info.get("x_var", "X")
            self.lbl_magic_context.setText(
                f"当前将基于最新的基准回归规格 {y_var} ~ {x_var} 做教学演示。执行后，后续稳健性/内生性/机制分析都会沿用调整后的数据。"
            )
        else:
            self.chk_enable_magic.setChecked(False)
            self.lbl_magic_context.setText("请先运行一次基准回归，然后再进入此步骤。")
        self._toggle_magic_controls(self.chk_enable_magic.isChecked())

    def _update_cluster_controls(self):
        mode = self.combo_se.currentIndex()
        show_custom = mode == 3
        self.lbl_cluster_1.setVisible(show_custom)
        self.combo_cluster_1.setVisible(show_custom)

        hint_map = {
            0: "聚类提示：当前使用普通标准误。",
            1: "聚类提示：当前使用 HC1 稳健标准误。",
            2: "聚类提示：按识别到的个体列聚类。",
            3: "聚类提示：请手动指定一个聚类变量。",
        }
        self.lbl_cluster_hint.setText(hint_map.get(mode, ""))

    def _add_fe_item(self):
        text = self.le_fe_input.text().strip()
        if not text:
            return
        # 检查重复
        existing = [self.list_fe_items.item(i).text() for i in range(self.list_fe_items.count())]
        if text in existing:
            QMessageBox.warning(self, "提示", f"固定效应 '{text}' 已存在。")
            return
        self.list_fe_items.addItem(text)
        self.le_fe_input.clear()

    def _remove_fe_items(self):
        for item in reversed(self.list_fe_items.selectedItems()):
            self.list_fe_items.takeItem(self.list_fe_items.row(item))

    def _parse_fe_items(self):
        """解析列表中的固定效应条目，返回 (other_fe_vars, interaction_fe_pairs, selected_fe_vars)。"""
        other_fe = []
        interactions = []
        all_selected = []
        for i in range(self.list_fe_items.count()):
            text = self.list_fe_items.item(i).text().strip()
            if not text:
                continue
            if "#" in text:
                parts = [p.strip() for p in text.split("#") if p.strip()]
                if len(parts) == 2:
                    interactions.append((parts[0], parts[1]))
                    all_selected.append(text)
            else:
                if text not in other_fe:
                    other_fe.append(text)
                    all_selected.append(text)
        return other_fe, interactions, all_selected

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            self._update_magic_availability()
            return

        y_vars = state.vars_config.get("Y", [])
        x_vars = state.vars_config.get("X", [])
        controls = state.vars_config.get("Controls", [])
        all_columns = state.df.columns.tolist() if state.df is not None else []
        entity_col, time_col = DataManager.infer_panel_columns(state.df) if state.df is not None else (None, None)

        current_y = self.combo_y.currentText()
        current_x = self.combo_x.currentText()
        current_cluster_1 = self.combo_cluster_1.currentText()

        self.combo_y.clear()
        self.combo_y.addItems(y_vars)
        self.combo_x.clear()
        self.combo_x.addItems(x_vars)

        self.combo_cluster_1.clear()
        self.combo_cluster_1.addItems(all_columns)

        if current_y in y_vars:
            self.combo_y.setCurrentText(current_y)
        if current_x in x_vars:
            self.combo_x.setCurrentText(current_x)
        if current_cluster_1 in all_columns:
            self.combo_cluster_1.setCurrentText(current_cluster_1)
        elif entity_col and entity_col in all_columns:
            self.combo_cluster_1.setCurrentText(entity_col)

        if controls:
            self.lbl_controls.setText(f"当前 Controls ({len(controls)}): {', '.join(controls)}")
        else:
            self.lbl_controls.setText("当前 Controls：无")

        max_controls = max(1, len(controls)) if controls else 1
        self.spin_max_controls.setMaximum(max_controls)
        if self.spin_max_controls.value() > max_controls:
            self.spin_max_controls.setValue(max_controls)
        self.lbl_search_hint.setText(
            f"说明：当前共有 {len(controls)} 个候选 Controls。搜寻时最多保留 {self.spin_max_controls.value()} 个，"
            "按 Adjusted R2 / R2 做前向筛选，不按显著性追星。"
        )

        self._update_cluster_controls()
        self._update_magic_availability()

    def _resolve_se_config(self, entity_col, show_messages):
        mode = self.combo_se.currentIndex()
        if mode == 0:
            return "unadjusted", [], "普通标准误"
        if mode == 1:
            return "robust", [], "稳健标准误 (HC1)"
        if mode == 2:
            if not entity_col:
                if show_messages:
                    QMessageBox.warning(self, "提示", "未识别到个体列，无法按个体聚类。")
                return None
            return "clustered", [entity_col], f"按个体聚类 ({entity_col})"

        cluster_1 = self.combo_cluster_1.currentText()
        if not cluster_1:
            if show_messages:
                QMessageBox.warning(self, "提示", "请选择自定义聚类变量。")
            return None
        return "clustered", [cluster_1], f"自定义聚类 ({cluster_1})"

    def get_model_config(self, show_messages=True):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            if show_messages:
                QMessageBox.warning(self, "提示", "当前没有可用于回归的数据。")
            return None

        y_var = self.combo_y.currentText()
        x_var = self.combo_x.currentText()
        if not y_var or not x_var:
            if show_messages:
                QMessageBox.warning(self, "提示", "请先选择 Y 和 X。")
            return None

        df = state.df
        entity_col, time_col = DataManager.infer_panel_columns(df)
        se_config = self._resolve_se_config(entity_col, show_messages=show_messages)
        if se_config is None:
            return None
        cov_type, cluster_cols, se_desc = se_config

        # 解析新的固定效应输入
        other_fe_vars, interaction_fe_pairs, all_fe_items = self._parse_fe_items()

        fe_entity = bool(entity_col and entity_col in other_fe_vars)
        fe_time = bool(time_col and time_col in other_fe_vars)
        pure_other_fe = [
            fe_var
            for fe_var in other_fe_vars
            if fe_var not in {entity_col, time_col}
        ]

        selected_fe_vars = list(other_fe_vars)  # 纯列名部分

        config = {
            "df": df,
            "y_var": y_var,
            "x_var": x_var,
            "controls": [
                var
                for var in state.vars_config.get("Controls", [])
                if var in df.columns and var not in [y_var, x_var]
            ],
            "entity_col": entity_col,
            "time_col": time_col,
            "fe_entity": fe_entity,
            "fe_time": fe_time,
            "selected_fe_vars": selected_fe_vars,
            "other_fe_vars": Econometrics._dedupe(pure_other_fe),
            "interaction_fe_pairs": interaction_fe_pairs,
            "cov_type": cov_type,
            "cluster_cols": cluster_cols,
            "cluster_col": cluster_cols[0] if len(cluster_cols) == 1 else None,
            "se_desc": se_desc,
            "replace_y_vars": state.vars_config.get("Replace_Y", []),
            "replace_x_vars": state.vars_config.get("Replace_X", []),
            "instrument_vars": state.vars_config.get("Instruments", []),
        }
        return config

    def _format_significance(self, p_value):
        if p_value is None or pd.isna(p_value):
            return "统计显著性无法判断"
        if p_value < 0.01:
            return "在 1% 水平显著"
        if p_value < 0.05:
            return "在 5% 水平显著"
        if p_value < 0.1:
            return "在 10% 水平边际显著"
        return "统计上不显著"

    def _collect_fe_labels(self, config):
        fe_parts = list(config.get("selected_fe_vars", []))
        fe_parts.extend([f"{left}×{right}" for left, right in config.get("interaction_fe_pairs", [])])
        return fe_parts

    def _render_result_table(self, title, model_columns):
        self.current_table_columns = model_columns
        self.current_export_sections = [
            {
                "type": "regression",
                "title": title,
                "model_columns": model_columns,
            }
        ]
        self.text_log.setHtml(self.exporter.render_regression_three_line_html(model_columns, title=title))

    def _build_result_summary(self, config, result):
        focus = Econometrics.focus_row(result, config["x_var"])
        coef = focus.get("coef")
        p_value = focus.get("p_value")
        if coef is None or pd.isna(coef):
            return "核心解释变量的系数未能稳定识别，请检查变量选择、固定效应和共线性。"

        direction = "正向" if coef > 0 else "负向" if coef < 0 else "接近零"
        fe_parts = self._collect_fe_labels(config)
        fe_text = "、".join(fe_parts) if fe_parts else "未控制固定效应"

        return (
            f"核心解释变量 {config['x_var']} 对 {config['y_var']} 的估计系数为 {coef:.4f}，"
            f"方向为{direction}，{self._format_significance(p_value)}。"
            f"当前规格包含 {len(config['controls'])} 个控制变量，固定效应为 {fe_text}，标准误采用“{config['se_desc']}”。"
        )

    def search_controls(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            QMessageBox.warning(self, "提示", "当前没有可用于搜寻的数据。")
            return

        config = self.get_model_config(show_messages=True)
        if not config:
            return

        candidate_controls = state.vars_config.get("Controls", [])
        if not candidate_controls:
            QMessageBox.warning(self, "提示", "请先在上传页配置至少 1 个控制变量。")
            return

        try:
            search_result = Econometrics.search_optimal_controls(
                config["df"],
                config["y_var"],
                config["x_var"],
                candidate_controls=candidate_controls,
                max_controls=self.spin_max_controls.value(),
                entity_col=config["entity_col"],
                time_col=config["time_col"],
                fe_entity=config["fe_entity"],
                fe_time=config["fe_time"],
                other_fe_vars=config["other_fe_vars"],
                interaction_fe_pairs=config["interaction_fe_pairs"],
                cov_type=config["cov_type"],
                cluster_cols=config["cluster_cols"],
            )

            selected_controls = search_result["selected_controls"]
            history_df = search_result["history"]

            new_vars_config = self.main_window._normalize_var_config(state.vars_config)
            new_vars_config["Controls"] = selected_controls
            description = (
                f"[控制变量搜寻] 在 {len(candidate_controls)} 个候选变量中，"
                f"按 {search_result['score_name']} 推荐保留 {len(selected_controls)} 个控制变量"
            )
            self.main_window.state_manager.push(
                ProjectState(df=state.df.copy(), vars_config=new_vars_config, description=description)
            )
            self.main_window.update_undo_redo_buttons()
            self.main_window._sync_state_to_ui()

            if not history_df.empty:
                self.lbl_search_hint.setText(
                    f"已完成搜寻：推荐 Controls 为 {', '.join(selected_controls)}；"
                    f"{search_result['score_name']} = {search_result['best_score']:.4f}。"
                )

            self.run_baseline()
            QMessageBox.information(
                self,
                "完成",
                f"控制变量搜寻已完成，已自动应用推荐组合：{', '.join(selected_controls)}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "失败", str(exc))

    def _run_single_regression(self, config, use_controls, use_fe):
        """执行单次回归，根据 use_controls / use_fe 决定是否带入控制变量和固定效应。"""
        ctrl = config["controls"] if use_controls else []
        fe_entity = config["fe_entity"] if use_fe else False
        fe_time = config["fe_time"] if use_fe else False
        other_fe = config["other_fe_vars"] if use_fe else []
        interact_pairs = config["interaction_fe_pairs"] if use_fe else []

        return Econometrics.run_regression(
            config["df"],
            config["y_var"],
            [config["x_var"]],
            entity_col=config["entity_col"],
            time_col=config["time_col"],
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe,
            interaction_fe_pairs=interact_pairs,
            cov_type=config["cov_type"],
            cluster_cols=config["cluster_cols"],
            control_vars=ctrl,
        )

    def run_baseline(self):
        config = self.get_model_config(show_messages=True)
        if not config:
            return

        # 渐进式四列回归规格
        specs = [
            {"label": "(1)", "controls": False, "fe": False},
            {"label": "(2)", "controls": True,  "fe": False},
            {"label": "(3)", "controls": False, "fe": True},
            {"label": "(4)", "controls": True,  "fe": True},
        ]

        model_columns = []
        last_result = None
        last_model_type = None

        try:
            for spec in specs:
                result, model_type = self._run_single_regression(
                    config, use_controls=spec["controls"], use_fe=spec["fe"]
                )
                last_result = result
                last_model_type = model_type

                has_ctrl = spec["controls"] and bool(config["controls"])
                has_fe = spec["fe"] and bool(
                    config["fe_entity"] or config["fe_time"]
                    or config["other_fe_vars"] or config["interaction_fe_pairs"]
                )
                indicator_rows = [
                    {"label": "控制变量", "value": "控制" if has_ctrl else "否"},
                    {"label": "固定效应", "value": "控制" if has_fe else "否"},
                    {"label": "常数项", "value": "保留" if self.exporter.has_constant(result) else "否"},
                ]
                from core.econometrics import Econometrics as Eco
                fit = Eco._fit_stats(result)
                stats_rows = [
                    {"label": "观测值", "value": f"{fit.get('nobs', float('nan')):.0f}" if pd.notna(fit.get('nobs')) else ""},
                    {"label": "Adj.R2", "value": f"{fit.get('adj_rsquared', float('nan')):.4f}" if pd.notna(fit.get('adj_rsquared')) else ""},
                ]

                col = self.exporter.build_model_column_from_result(
                    result,
                    dep_var_label=config["y_var"],
                    column_label=spec["label"],
                    indicator_rows=indicator_rows,
                    stats_rows=stats_rows,
                    label_map={"const": "常数项"},
                )
                model_columns.append(col)

            # 以第 (4) 列完整规格作为 current_res
            self.current_res = last_result
            self.last_regression_info = {**config, "model_type": last_model_type}

            # 写入 Specification Registry
            focus = Econometrics.focus_row(last_result, config["x_var"])
            self.main_window.state_manager.log_spec({
                "source": "baseline",
                "y_var": config["y_var"],
                "x_var": config["x_var"],
                "controls": config["controls"],
                "fe_vars": config["selected_fe_vars"],
                "interaction_fe": config["interaction_fe_pairs"],
                "se": config["se_desc"],
                "coef": focus.get("coef"),
                "p_value": focus.get("p_value"),
                "model_type": last_model_type,
            })

            self.lbl_result_summary.setText(self._build_result_summary(config, last_result))
            self._render_result_table("表：基准回归结果", model_columns)
            self._update_magic_availability()
            self._set_step(1)
            QMessageBox.information(self, "成功", "基准回归已完成，结果包含 4 列渐进式回归。")
        except Exception as exc:
            QMessageBox.critical(self, "回归失败", str(exc))

    def run_magic(self):
        state = self.main_window.state_manager.get_current_state()
        if not self.chk_enable_magic.isChecked():
            QMessageBox.warning(self, "提示", "请先勾选“启用教学演示模式”。")
            return
        if not state or state.df is None:
            QMessageBox.warning(self, "提示", "当前没有数据可调整。")
            return
        if not self.last_regression_info:
            QMessageBox.warning(self, "提示", "请先运行一次基准回归。")
            return

        y_var = self.last_regression_info["y_var"]
        x_var = self.last_regression_info["x_var"]
        is_y = self.combo_magic_target.currentIndex() == 0
        direction = "positive" if self.combo_magic_dir.currentIndex() == 0 else "negative"

        try:
            new_df, track = SignificanceAdjuster.adjust_significance(
                state.df.copy(),
                formula=f"{y_var} ~ {x_var}",
                target_var=y_var if is_y else x_var,
                is_y=is_y,
                direction=direction,
                target_p=self.spin_p_val.value(),
                max_sample_ratio=self.spin_ratio.value(),
            )

            final_p = track.get("Final_P")
            final_p_text = f"{final_p:.4f}" if final_p is not None and pd.notna(final_p) else "N/A"
            if track.get("Samples_Modified", 0) == 0 and track.get("Target_Achieved"):
                description = f"[教学演示] 当前简化回归已满足目标，未修改样本，最终 p={final_p_text}"
            else:
                achieved_text = "已达到目标" if track.get("Target_Achieved") else "未完全达到目标"
                description = (
                    f"[教学演示] 修改了 {track['Samples_Modified']} 个样本以调整 {track['Variable']} 的显著性，"
                    f"最终 p={final_p_text}，{achieved_text}"
                )

            self.main_window.state_manager.push(
                ProjectState(df=new_df, vars_config=state.vars_config, description=description)
            )
            self.main_window.update_undo_redo_buttons()
            self.main_window._sync_state_to_ui()
            self.run_baseline()
            QMessageBox.information(self, "完成", description)
        except Exception as exc:
            QMessageBox.critical(self, "失败", f"显著性调整失败：{exc}")

    def build_stata_commands(self, info=None):
        info = info or self.last_regression_info
        if not info:
            return []

        rhs_terms = [info["x_var"]] + info["controls"]
        cluster_cols = info.get("cluster_cols", [])
        options = []

        if info["cov_type"] == "robust":
            options.append("vce(robust)")
        elif info["cov_type"] == "clustered" and cluster_cols:
            options.append(f"vce(cluster {' '.join(cluster_cols)})")

        absorb_terms = list(info.get("selected_fe_vars", []))
        absorb_terms.extend([f"{left}#{right}" for left, right in info.get("interaction_fe_pairs", [])])

        if absorb_terms:
            options.insert(0, f"absorb({' '.join(absorb_terms)})")
            stata_cmd = f"reghdfe {info['y_var']} {' '.join(rhs_terms)}"
        else:
            stata_cmd = f"reg {info['y_var']} {' '.join(rhs_terms)}"
        if options:
            stata_cmd += ", " + " ".join(options)

        return [
            "* ===== Baseline Regression =====",
            stata_cmd,
        ]

    def export_results(self):
        if self.current_res is None or not self.last_regression_info or not self.current_export_sections:
            QMessageBox.warning(self, "提示", "请先运行一次基准回归。")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "导出为 Word",
            "Baseline_Regression.docx",
            "Word Documents (*.docx)",
        )
        if not file_path:
            return

        try:
            exporter = Exporter()
            for line in self.build_stata_commands():
                exporter.add_stata_command(line)
            exporter.export_stata_do_file(file_path.replace(".docx", "_stata.do"))
            exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(
                self,
                "成功",
                f"结果已导出，同时生成了 Stata 指令文件：{file_path.replace('.docx', '_stata.do')}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "导出失败", str(exc))
