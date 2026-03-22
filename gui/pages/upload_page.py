import os

import pandas as pd
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.data_manager import DataManager
from core.state_manager import ProjectState


class UploadPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.uploaded_files = []
        self.current_df = None
        self.var_config = self.main_window.empty_var_config()
        self.step_titles = [
            "1. 上传文件",
            "2. 合并规则",
            "3. 变量配置",
            "4. 数据预处理",
        ]

        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        intro = QLabel("将上传、合并、变量配置和预处理拆成步骤节点。点击上方节点可切换当前操作区。")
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
        self.step_stack.addWidget(self._build_upload_step())
        self.step_stack.addWidget(self._build_merge_step())
        self.step_stack.addWidget(self._build_variable_step())
        self.step_stack.addWidget(self._build_prep_step())
        layout.addWidget(self.step_stack)

        preview_group = QGroupBox("当前数据预览与保存")
        preview_layout = QVBoxLayout()
        preview_layout.setSpacing(10)

        self.lbl_preview_summary = QLabel("   ◎  尚未合并数据。请先完成步骤 1 和 2，此处将展示数据快照。")
        self.lbl_preview_summary.setWordWrap(True)
        self.lbl_preview_summary.setProperty("role", "section-note")
        preview_layout.addWidget(self.lbl_preview_summary)

        self.data_table = QTableWidget()
        self.data_table.setMinimumHeight(280)
        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        preview_layout.addWidget(self.data_table)

        save_layout = QHBoxLayout()
        self.lbl_save_hint = QLabel("保存后，其余分析页面会同步使用当前数据与变量配置。")
        self.lbl_save_hint.setProperty("role", "section-note")
        save_layout.addWidget(self.lbl_save_hint)
        save_layout.addStretch()

        self.btn_save_state = QPushButton("保存当前数据与配置")
        self.btn_save_state.setProperty("class", "action-btn")
        save_layout.addWidget(self.btn_save_state)
        preview_layout.addLayout(save_layout)

        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group, 1)

        self._connect_signals()
        self._set_step(0)
        self._update_file_summary()
        self._update_preview_summary()
        self._update_merge_hint()
        self._update_prep_hint()

    def _build_upload_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("数据文件上传")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        note = QLabel("支持最多 3 个 CSV / Excel 文件。若只有一个文件，也可以直接进入下一步。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        button_layout = QHBoxLayout()
        self.btn_add_file = QPushButton("+ 添加数据文件")
        self.btn_add_file.setProperty("class", "action-btn")
        self.btn_clear_files = QPushButton("清空文件列表")
        self.btn_clear_files.setProperty("class", "secondary-btn")
        button_layout.addWidget(self.btn_add_file)
        button_layout.addWidget(self.btn_clear_files)
        button_layout.addStretch()
        group_layout.addLayout(button_layout)

        self.lbl_file_summary = QLabel()
        self.lbl_file_summary.setProperty("role", "section-note")
        self.lbl_file_summary.setWordWrap(True)
        group_layout.addWidget(self.lbl_file_summary)

        self.file_list_widget = QListWidget()
        self.file_list_widget.setMinimumHeight(220)
        group_layout.addWidget(self.file_list_widget)

        action_row = QHBoxLayout()
        action_row.addStretch()
        btn_next = QPushButton("进入合并规则")
        btn_next.setProperty("class", "secondary-btn")
        btn_next.clicked.connect(lambda: self._set_step(1))
        action_row.addWidget(btn_next)
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_merge_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("数据合并规则")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        note = QLabel("如果有多张表，请先在这里确定键值。企业面板建议使用 id/year，城市面板建议使用 city/year。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        merge_row = QHBoxLayout()
        merge_row.addWidget(QLabel("合并方式:"))
        self.combo_merge_type = QComboBox()
        self.combo_merge_type.addItems(
            [
                "Enterprise (id/year)",
                "City (city/year)",
                "Custom (自定义列)",
            ]
        )
        merge_row.addWidget(self.combo_merge_type, 1)

        self.le_custom_cols = QLineEdit()
        self.le_custom_cols.setPlaceholderText("自定义合并列，例如：code,year")
        self.le_custom_cols.setEnabled(False)
        merge_row.addWidget(self.le_custom_cols, 1)

        self.btn_do_merge = QPushButton("执行合并")
        self.btn_do_merge.setProperty("class", "action-btn")
        merge_row.addWidget(self.btn_do_merge)
        group_layout.addLayout(merge_row)

        self.lbl_merge_hint = QLabel()
        self.lbl_merge_hint.setWordWrap(True)
        self.lbl_merge_hint.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_merge_hint)

        action_row = QHBoxLayout()
        btn_prev = QPushButton("返回文件上传")
        btn_prev.setProperty("class", "secondary-btn")
        btn_prev.clicked.connect(lambda: self._set_step(0))
        btn_next = QPushButton("进入变量配置")
        btn_next.setProperty("class", "secondary-btn")
        btn_next.clicked.connect(lambda: self._set_step(2))
        action_row.addWidget(btn_prev)
        action_row.addWidget(btn_next)
        action_row.addStretch()
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _build_variable_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("变量配置")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        note = QLabel("从左侧全部变量中选择，分配到 Y、X、Controls、Mediators、Instruments 等变量池。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        self.lbl_var_summary = QLabel("   ◎  当前尚未分配任何变量。")
        self.lbl_var_summary.setWordWrap(True)
        self.lbl_var_summary.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_var_summary)

        var_layout = QHBoxLayout()
        var_layout.setSpacing(12)

        left_layout = QVBoxLayout()
        left_layout.addWidget(QLabel("全部变量"))
        self.list_all_vars = QListWidget()
        self.list_all_vars.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_all_vars.setMinimumHeight(260)
        left_layout.addWidget(self.list_all_vars)

        mid_layout = QVBoxLayout()
        mid_layout.addStretch()
        self.btn_add_var = QPushButton("添加 ->")
        self.btn_add_var.setProperty("class", "secondary-btn")
        self.btn_remove_var = QPushButton("<- 移除")
        self.btn_remove_var.setProperty("class", "secondary-btn")
        mid_layout.addWidget(self.btn_add_var)
        mid_layout.addWidget(self.btn_remove_var)
        mid_layout.addStretch()

        right_layout = QVBoxLayout()
        right_layout.addWidget(QLabel("目标变量池"))
        self.combo_var_target = QComboBox()
        self.combo_var_target.addItems(
            [
                "被解释变量 (Y)",
                "核心解释变量 (X)",
                "控制变量 (Controls)",
                "调节变量 (Moderators)",
                "中介变量 (Mediators)",
                "替代被解释变量 (Replace Y)",
                "替代核心解释变量 (Replace X)",
                "异质性分组变量 (Group)",
                "工具变量 (Instruments)",
            ]
        )
        right_layout.addWidget(self.combo_var_target)

        self.list_target_vars = QListWidget()
        self.list_target_vars.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list_target_vars.setMinimumHeight(260)
        right_layout.addWidget(self.list_target_vars)

        var_layout.addLayout(left_layout, 1)
        var_layout.addLayout(mid_layout)
        var_layout.addLayout(right_layout, 1)
        group_layout.addLayout(var_layout)

        action_row = QHBoxLayout()
        btn_prev = QPushButton("返回合并规则")
        btn_prev.setProperty("class", "secondary-btn")
        btn_prev.clicked.connect(lambda: self._set_step(1))
        btn_next = QPushButton("进入数据预处理")
        btn_next.setProperty("class", "secondary-btn")
        btn_next.clicked.connect(lambda: self._set_step(3))
        action_row.addWidget(btn_prev)
        action_row.addWidget(btn_next)
        action_row.addStretch()
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        return page

    def _build_prep_step(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setSpacing(12)

        group = QGroupBox("数据预处理")
        group_layout = QVBoxLayout()
        group_layout.setSpacing(12)

        note = QLabel("这里提供基础清洗动作。建议先完成变量配置，再根据模型需要生成滞后项或超前项。")
        note.setWordWrap(True)
        note.setProperty("role", "section-note")
        group_layout.addWidget(note)

        self.lbl_prep_hint = QLabel()
        self.lbl_prep_hint.setWordWrap(True)
        self.lbl_prep_hint.setProperty("role", "section-note")
        group_layout.addWidget(self.lbl_prep_hint)

        row1 = QHBoxLayout()
        row1.setSpacing(10)
        self.btn_winsorize = QPushButton("连续变量 1% 缩尾")
        self.btn_winsorize.setProperty("class", "secondary-btn")
        self.btn_drop_na = QPushButton("删除缺失值")
        self.btn_drop_na.setProperty("class", "secondary-btn")
        row1.addWidget(self.btn_winsorize)
        row1.addWidget(self.btn_drop_na)
        row1.addStretch()
        group_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(10)
        self.btn_fill_na = QPushButton("数值变量线性插值")
        self.btn_fill_na.setProperty("class", "secondary-btn")
        self.btn_lag_lead = QPushButton("生成滞后 / 超前项")
        self.btn_lag_lead.setProperty("class", "action-btn")
        row2.addWidget(self.btn_fill_na)
        row2.addWidget(self.btn_lag_lead)
        row2.addStretch()
        group_layout.addLayout(row2)

        action_row = QHBoxLayout()
        btn_prev = QPushButton("返回变量配置")
        btn_prev.setProperty("class", "secondary-btn")
        btn_prev.clicked.connect(lambda: self._set_step(2))
        action_row.addWidget(btn_prev)
        action_row.addStretch()
        group_layout.addLayout(action_row)

        group.setLayout(group_layout)
        layout.addWidget(group)
        layout.addStretch(1)
        return page

    def _connect_signals(self):
        self.btn_add_file.clicked.connect(self.add_file)
        self.btn_clear_files.clicked.connect(self.clear_files)
        self.combo_merge_type.currentIndexChanged.connect(self.on_merge_type_changed)
        self.btn_do_merge.clicked.connect(self.do_merge)
        self.combo_var_target.currentIndexChanged.connect(self.refresh_target_list)
        self.btn_add_var.clicked.connect(self.add_variables)
        self.btn_remove_var.clicked.connect(self.remove_variables)
        self.btn_winsorize.clicked.connect(self.do_winsorize)
        self.btn_drop_na.clicked.connect(self.do_drop_na)
        self.btn_fill_na.clicked.connect(self.do_fill_na)
        self.btn_lag_lead.clicked.connect(self.do_lag_lead)
        self.btn_save_state.clicked.connect(self.save_project_state)

    def _set_step(self, index):
        self.step_stack.setCurrentIndex(index)
        for button_index, button in enumerate(self.step_buttons):
            button.setChecked(button_index == index)

    def _current_file_names(self):
        return [os.path.basename(path) for path in self.uploaded_files]

    def _update_file_summary(self):
        if not self.uploaded_files:
            self.lbl_file_summary.setText("   ◎  当前尚未添加数据文件。")
            return
        names = ", ".join(self._current_file_names())
        self.lbl_file_summary.setText(f"已添加 {len(self.uploaded_files)} 个文件：{names}")

    def _update_merge_hint(self):
        hints = {
            0: "Enterprise 模式会尝试按 id 和 year 合并，适合企业面板。",
            1: "City 模式会尝试按 city 和 year 合并，适合城市面板。",
            2: "Custom 模式请手动填写共同键值列，多个列用英文逗号分隔。",
        }
        self.lbl_merge_hint.setText(hints.get(self.combo_merge_type.currentIndex(), ""))

    def _update_var_summary(self):
        summary_parts = []
        for key in ["Y", "X", "Controls", "Mediators", "Moderators", "Instruments"]:
            count = len(self.var_config.get(key, []))
            if count:
                summary_parts.append(f"{key}={count}")
        if not summary_parts:
            self.lbl_var_summary.setText("   ◎  当前尚未分配任何变量。")
        else:
            self.lbl_var_summary.setText("当前变量池概况：" + "，".join(summary_parts))

    def _update_prep_hint(self):
        if self.current_df is None:
            self.lbl_prep_hint.setText("当前尚未生成可预处理的数据表。")
            return
        entity_col, time_col = DataManager.infer_panel_columns(self.current_df)
        if entity_col and time_col:
            self.lbl_prep_hint.setText(f"已识别面板列：个体列 = {entity_col}，时间列 = {time_col}。")
        else:
            self.lbl_prep_hint.setText("暂未完整识别面板列，生成滞后项前建议先检查个体列与时间列命名。")

    def _update_preview_summary(self):
        if self.current_df is None:
            self.lbl_preview_summary.setText("   ◎  尚未合并数据。请先完成步骤 1 和 2，此处将展示数据快照。")
            return
        rows, cols = self.current_df.shape
        entity_col, time_col = DataManager.infer_panel_columns(self.current_df)
        if entity_col and time_col:
            panel_text = f"；识别到个体列 {entity_col}、时间列 {time_col}"
            # 平衡面板检测
            try:
                group_sizes = self.current_df.groupby(entity_col)[time_col].nunique()
                if group_sizes.nunique() == 1:
                    panel_text += f"（平衡面板，每个体 {group_sizes.iloc[0]} 期）"
                else:
                    panel_text += f"（非平衡面板，期数范围 {group_sizes.min()}-{group_sizes.max()}）"
            except Exception:
                pass
        else:
            panel_text = "；尚未完整识别面板列"
        self.lbl_preview_summary.setText(
            f"当前数据共 {rows:,} 行、{cols} 列，预览显示前 50 行{panel_text}。"
        )

    def _refresh_upload_status(self):
        self._update_file_summary()
        self._update_var_summary()
        self._update_prep_hint()
        self._update_preview_summary()

    def add_file(self):
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "选择数据文件",
            "",
            "Data Files (*.csv *.xls *.xlsx)",
        )
        for file_path in files:
            if file_path in self.uploaded_files:
                continue
            if len(self.uploaded_files) >= 3:
                QMessageBox.warning(self, "提示", "最多只支持 3 个文件合并。")
                break
            self.uploaded_files.append(file_path)
            self.file_list_widget.addItem(os.path.basename(file_path))
        self._update_file_summary()

    def clear_files(self):
        self.uploaded_files.clear()
        self.file_list_widget.clear()
        self._update_file_summary()

    def on_merge_type_changed(self, index):
        self.le_custom_cols.setEnabled(index == 2)
        self._update_merge_hint()

    def do_merge(self):
        if not self.uploaded_files:
            QMessageBox.warning(self, "错误", "请先上传至少 1 个数据文件。")
            return

        dfs = []
        for file_path in self.uploaded_files:
            df = DataManager.load_file(file_path)
            if isinstance(df, str):
                QMessageBox.critical(self, "读取失败", f"{os.path.basename(file_path)} 读取失败：{df}")
                return
            dfs.append(df)

        try:
            merge_idx = self.combo_merge_type.currentIndex()
            if len(dfs) == 1:
                self.current_df = dfs[0]
            elif merge_idx == 0:
                self.current_df = DataManager.merge_datasets(dfs, "Enterprise")
            elif merge_idx == 1:
                self.current_df = DataManager.merge_datasets(dfs, "City")
            else:
                merge_cols = [col.strip() for col in self.le_custom_cols.text().split(",") if col.strip()]
                self.current_df = DataManager.merge_datasets(dfs, "Custom", merge_cols=merge_cols)

            self.var_config = self.main_window.empty_var_config()
            self.update_table_view()
            self.list_all_vars.clear()
            self.list_all_vars.addItems(self.current_df.columns.tolist())
            self.refresh_target_list()
            self._refresh_upload_status()
            self._set_step(2)

            QMessageBox.information(
                self,
                "合并成功",
                f"数据已合并完成，共 {len(self.current_df)} 行，{len(self.current_df.columns)} 列。",
            )
        except Exception as exc:
            QMessageBox.critical(self, "合并错误", str(exc))

    def update_table_view(self):
        self.data_table.clear()
        if self.current_df is None:
            self.data_table.setRowCount(0)
            self.data_table.setColumnCount(0)
            self._update_preview_summary()
            return

        view_df = self.current_df.head(50)
        self.data_table.setRowCount(view_df.shape[0])
        self.data_table.setColumnCount(view_df.shape[1])
        self.data_table.setHorizontalHeaderLabels([str(col) for col in view_df.columns])

        for i in range(view_df.shape[0]):
            for j in range(view_df.shape[1]):
                value = view_df.iat[i, j]
                if pd.isna(value):
                    text = ""
                elif isinstance(value, float):
                    text = f"{value:.4f}"
                else:
                    text = str(value)
                self.data_table.setItem(i, j, QTableWidgetItem(text))

        self.data_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self._update_preview_summary()
        self._update_prep_hint()

    def get_current_target_key(self):
        keys = [
            "Y",
            "X",
            "Controls",
            "Moderators",
            "Mediators",
            "Replace_Y",
            "Replace_X",
            "Group",
            "Instruments",
        ]
        return keys[self.combo_var_target.currentIndex()]

    def refresh_target_list(self):
        self.list_target_vars.clear()
        key = self.get_current_target_key()
        self.list_target_vars.addItems(self.var_config.get(key, []))
        self._update_var_summary()

    def add_variables(self):
        key = self.get_current_target_key()
        for item in self.list_all_vars.selectedItems():
            variable = item.text()
            if variable not in self.var_config[key]:
                self.var_config[key].append(variable)
        self.refresh_target_list()

    def remove_variables(self):
        key = self.get_current_target_key()
        for item in self.list_target_vars.selectedItems():
            variable = item.text()
            if variable in self.var_config[key]:
                self.var_config[key].remove(variable)
        self.refresh_target_list()

    def save_project_state(self):
        if self.current_df is None:
            QMessageBox.warning(self, "错误", "当前没有可保存的数据。")
            return

        new_state = ProjectState(
            df=self.current_df,
            vars_config=self.var_config,
            description="保存了当前上传数据与变量配置",
        )
        self.main_window.state_manager.push(new_state)
        self.main_window.update_undo_redo_buttons()
        self.main_window._refresh_pages()
        QMessageBox.information(self, "成功", "当前数据与变量配置已保存。")

    def _require_data(self):
        if self.current_df is None:
            QMessageBox.warning(self, "提示", "请先完成数据合并。")
            return False
        return True

    def do_winsorize(self):
        if not self._require_data():
            return

        numeric_cols = self.current_df.select_dtypes(include=["number"]).columns.tolist()
        if not numeric_cols:
            QMessageBox.warning(self, "提示", "当前数据中没有连续型数值变量。")
            return

        self.current_df = DataManager.apply_winsorize(self.current_df, numeric_cols, limits=(0.01, 0.01))
        self.update_table_view()
        self.main_window.state_manager.push(
            ProjectState(df=self.current_df, vars_config=self.var_config, description="执行了连续变量 1% 缩尾")
        )
        self.main_window.update_undo_redo_buttons()
        QMessageBox.information(self, "成功", "已完成连续变量 1% 缩尾。")

    def do_drop_na(self):
        if not self._require_data():
            return

        self.current_df = DataManager.handle_missing(self.current_df, method="drop")
        self.update_table_view()
        self.main_window.state_manager.push(
            ProjectState(df=self.current_df, vars_config=self.var_config, description="删除了缺失值样本")
        )
        self.main_window.update_undo_redo_buttons()
        QMessageBox.information(self, "成功", f"缺失值已删除，当前剩余 {len(self.current_df)} 行。")

    def do_fill_na(self):
        if not self._require_data():
            return

        self.current_df = DataManager.handle_missing(self.current_df, method="interpolate")
        self.update_table_view()
        self.main_window.state_manager.push(
            ProjectState(df=self.current_df, vars_config=self.var_config, description="对数值变量执行了线性插值")
        )
        self.main_window.update_undo_redo_buttons()
        QMessageBox.information(self, "成功", "已对数值变量执行线性插值。")

    def do_lag_lead(self):
        if not self._require_data():
            return

        group_col, time_col = DataManager.infer_panel_columns(self.current_df)
        if not group_col or not time_col:
            QMessageBox.warning(self, "提示", "未能识别个体列和时间列，无法生成滞后 / 超前项。")
            return

        vars_to_shift = []
        for key in ["X", "Controls", "Instruments"]:
            vars_to_shift.extend(self.var_config.get(key, []))
        vars_to_shift = [var for var in dict.fromkeys(vars_to_shift) if var in self.current_df.columns]

        if not vars_to_shift:
            QMessageBox.warning(self, "提示", "请先在变量配置中至少选择 1 个 X、Controls 或 Instruments。")
            return

        self.current_df = DataManager.create_lag_lead(self.current_df, group_col, time_col, vars_to_shift)
        self.update_table_view()
        self.list_all_vars.clear()
        self.list_all_vars.addItems(self.current_df.columns.tolist())
        self._refresh_upload_status()

        self.main_window.state_manager.push(
            ProjectState(
                df=self.current_df,
                vars_config=self.var_config,
                description=f"生成了 {len(vars_to_shift)} 个变量的滞后 / 超前项",
            )
        )
        self.main_window.update_undo_redo_buttons()
        QMessageBox.information(self, "成功", "已生成滞后项与超前项。")
