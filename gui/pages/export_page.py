from PyQt5.QtWidgets import (
    QFileDialog,
    QGroupBox,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.exporter import Exporter


class ExportPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(16)

        group = QGroupBox("高级一键导出中心")
        vlayout = QVBoxLayout()
        vlayout.setSpacing(10)

        self.btn_export_data_csv = QPushButton("1. 导出当前状态清洗后的面板数据（CSV）")
        self.btn_export_data_csv.setProperty("class", "action-btn")
        self.btn_export_data_csv.clicked.connect(self.export_csv)

        self.btn_export_data_excel = QPushButton("2. 导出当前状态清洗后的面板数据（Excel/xlsx）")
        self.btn_export_data_excel.setProperty("class", "action-btn")
        self.btn_export_data_excel.clicked.connect(self.export_excel)

        self.btn_export_stata = QPushButton("3. 导出复现用 Stata 代码")
        self.btn_export_stata.setProperty("class", "action-btn")
        self.btn_export_stata.clicked.connect(self.export_stata_code)

        self.btn_export_regressions = QPushButton("4. 导出所有回归结果三线表（Word）")
        self.btn_export_regressions.setProperty("class", "action-btn")
        self.btn_export_regressions.clicked.connect(self.export_all_regression_tables)

        self.btn_export_stats = QPushButton("5. 导出描述统计等三线表（Word）")
        self.btn_export_stats.setProperty("class", "action-btn")
        self.btn_export_stats.clicked.connect(self.export_stats_tables)

        self.btn_export_manifest = QPushButton("6. 导出表格清单 (Table Manifest)")
        self.btn_export_manifest.setProperty("class", "secondary-btn")
        self.btn_export_manifest.clicked.connect(self.export_table_manifest)
        
        self.btn_export_speclog = QPushButton("7. 导出规格日志 (Specification Log)")
        self.btn_export_speclog.setProperty("class", "secondary-btn")
        self.btn_export_speclog.clicked.connect(self.export_spec_log)

        vlayout.addWidget(self.btn_export_data_csv)
        vlayout.addWidget(self.btn_export_data_excel)
        vlayout.addWidget(self.btn_export_stata)
        vlayout.addWidget(self.btn_export_regressions)
        vlayout.addWidget(self.btn_export_stats)
        vlayout.addWidget(self.btn_export_manifest)
        vlayout.addWidget(self.btn_export_speclog)
        group.setLayout(vlayout)
        layout.addWidget(group)

        inst_group = QGroupBox("导出与分析记录 (History Log)")
        inst_layout = QVBoxLayout()
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        inst_layout.addWidget(self.txt_log)
        inst_group.setLayout(inst_layout)
        layout.addWidget(inst_group, 1)

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            return

        self.txt_log.clear()
        self.txt_log.append("==== 当前工程状态追溯 ====")
        for desc in self.main_window.state_manager.get_history_descriptions():
            self.txt_log.append(f"- {desc}")

    def export_csv(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            QMessageBox.warning(self, "提示", "当前没有可导出的面板数据。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出为 CSV", "Processed_Data.csv", "CSV Files (*.csv)")
        if path:
            state.df.to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "成功", f"数据已成功导出至 {path}")

    def export_excel(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            QMessageBox.warning(self, "提示", "当前没有可导出的面板数据。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出为 Excel", "Processed_Data.xlsx", "Excel Files (*.xlsx)")
        if path:
            state.df.to_excel(path, index=False)
            QMessageBox.information(self, "成功", f"数据已成功导出至 {path}")

    def export_stata_code(self):
        commands = self.main_window.regression_page.build_stata_commands()
        if not commands:
            QMessageBox.warning(self, "提示", "请先运行一次基准回归，再导出复现用 Stata 代码。")
            return

        path, _ = QFileDialog.getSaveFileName(self, "导出为 Stata do 文件", "Replication_Code.do", "Do Files (*.do)")
        if not path:
            return

        exporter = Exporter()
        for line in commands:
            exporter.add_stata_command(line)
        exporter.export_stata_do_file(path)
        QMessageBox.information(self, "成功", f"Stata 代码已导出至 {path}")

    def _collect_regression_sections(self):
        sections = []
        for page in [
            self.main_window.regression_page,
            getattr(self.main_window, "did_page", None),
            self.main_window.robustness_page,
            self.main_window.endogeneity_page,
            self.main_window.moderation_page,
            self.main_window.mediation_page,
            self.main_window.heterogeneity_page,
        ]:
            if page:
                sections.extend(getattr(page, "current_export_sections", []) or [])
        return sections

    def export_all_regression_tables(self):
        sections = self._collect_regression_sections()
        if not sections:
            QMessageBox.warning(self, "提示", "请先运行至少一个回归分析页面，再导出全部回归三线表。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出所有回归结果",
            "All_Regression_Tables.docx",
            "Word Documents (*.docx)",
        )
        if not path:
            return

        exporter = Exporter()
        exporter.export_three_line_bundle(sections, path)
        QMessageBox.information(self, "成功", f"所有回归结果已导出至 {path}")

    def export_stats_tables(self):
        sections = getattr(self.main_window.desc_stats_page, "current_export_sections", []) or []
        if not sections:
            QMessageBox.warning(self, "提示", "请先在描述统计页刷新结果，再导出统计三线表。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出描述统计三线表",
            "Descriptive_Stats_Tables.docx",
            "Word Documents (*.docx)",
        )
        if not path:
            return

        exporter = Exporter()
        exporter.export_three_line_bundle(sections, path)
        QMessageBox.information(self, "成功", f"描述统计三线表已导出至 {path}")

    def export_table_manifest(self):
        sections = self._collect_regression_sections()
        stats_sections = getattr(self.main_window.desc_stats_page, "current_export_sections", []) or []
        all_sections = stats_sections + sections
        
        if not all_sections:
            QMessageBox.warning(self, "提示", "当前没有任何可导出的表格。")
            return
            
        manifest_text = "==== 自动生成的表格清单 (Table Manifest) ====\n\n"
        for idx, sec in enumerate(all_sections):
            manifest_text += f"{idx+1}. {sec.get('title', 'Unknown Table')}\n"
            
        path, _ = QFileDialog.getSaveFileName(self, "导出表格清单", "Table_Manifest.txt", "Text Files (*.txt)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(manifest_text)
            QMessageBox.information(self, "成功", f"表格清单已导出至 {path}")

    def export_spec_log(self):
        spec_log = self.main_window.state_manager.get_spec_log()
        if not spec_log:
            QMessageBox.warning(self, "提示", "当前没有回归规格记录（须先执行一次基准回归）。")
            return
            
        df_log = pd.DataFrame(spec_log)
        path, _ = QFileDialog.getSaveFileName(self, "导出规格日志", "Specification_Registry.csv", "CSV Files (*.csv)")
        if path:
            df_log.to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "成功", f"规格日志 (Spec Log) 已导出至 {path}")
