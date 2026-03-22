import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QTableWidget, QTableWidgetItem, QGroupBox, QMessageBox, QFileDialog,
    QTabWidget, QHeaderView, QComboBox
)
from PyQt5.QtCore import Qt

from core.econometrics import Econometrics
from core.exporter import Exporter


class DescStatsPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.current_desc_df = None
        self.current_corr_df = None
        self.current_vif_df = None
        self.current_export_sections = []
        self.exporter = Exporter()
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        toolbar = QHBoxLayout()
        self.btn_refresh = QPushButton("刷新统计结果")
        self.btn_refresh.setProperty("class", "action-btn")
        self.btn_export_desc = QPushButton("导出为Word三线表")
        self.btn_export_desc.setProperty("class", "secondary-btn")

        toolbar.addWidget(self.btn_refresh)
        toolbar.addWidget(self.btn_export_desc)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        self.tabs = QTabWidget()

        # 1. Descriptive Stats Tab
        tab_desc = QWidget()
        layout_desc = QVBoxLayout(tab_desc)
        self.table_desc = QTableWidget()
        layout_desc.addWidget(self.table_desc)
        self.tabs.addTab(tab_desc, "  描述性统计  ")

        # 2. Correlation Matrix Tab
        tab_corr = QWidget()
        layout_corr = QVBoxLayout(tab_corr)
        self.table_corr = QTableWidget()
        layout_corr.addWidget(self.table_corr)
        self.tabs.addTab(tab_corr, "  相关性矩阵  ")

        # 3. VIF & Tests Tab
        tab_tests = QWidget()
        layout_tests = QVBoxLayout(tab_tests)
        self.table_vif = QTableWidget()
        layout_tests.addWidget(QLabel("多重共线性检验 (VIF):"))
        layout_tests.addWidget(self.table_vif)
        self.tabs.addTab(tab_tests, "  检验表 (VIF)  ")

        # 4. Exploratory Plots Tab
        tab_plots = QWidget()
        layout_plots = QVBoxLayout(tab_plots)
        plot_controls = QHBoxLayout()
        plot_controls.addWidget(QLabel("变量X:"))
        self.combo_plot_x = QComboBox()
        plot_controls.addWidget(self.combo_plot_x)
        plot_controls.addWidget(QLabel("变量Y (散点图使用):"))
        self.combo_plot_y = QComboBox()
        plot_controls.addWidget(self.combo_plot_y)

        self.btn_plot_kde = QPushButton("绘制变量X的核密度图(KDE)")
        self.btn_plot_scatter = QPushButton("绘制散点拟合图")
        plot_controls.addWidget(self.btn_plot_kde)
        plot_controls.addWidget(self.btn_plot_scatter)
        plot_controls.addStretch()

        self.figure = plt.figure(figsize=(7.0, 4.6), facecolor="#0f172a")
        self.canvas = FigureCanvas(self.figure)

        layout_plots.addLayout(plot_controls)
        layout_plots.addWidget(self.canvas)
        self.tabs.addTab(tab_plots, "  探索性可视化  ")

        layout.addWidget(self.tabs)
        self._connect_signals()

    def _connect_signals(self):
        self.btn_refresh.clicked.connect(self.calculate_stats)
        self.btn_export_desc.clicked.connect(self.export_stats)
        self.btn_plot_kde.clicked.connect(self.plot_kde)
        self.btn_plot_scatter.clicked.connect(self.plot_scatter)

    def calculate_stats(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            QMessageBox.warning(self, "警告", "请先在上传页面合并数据并保存配置。")
            return

        df = state.df
        conf = state.vars_config
        all_vars = conf["Y"] + conf["X"] + conf["Controls"] + conf["Moderators"] + conf["Mediators"]
        all_vars = list(dict.fromkeys(all_vars))

        if not all_vars:
            QMessageBox.warning(self, "警告", "没有选择任何操作变量。请在上传页面配置 Y/X 等变量。")
            return

        try:
            # 1. Descriptive Stats — AER/QJE 标准格式
            raw_desc = Econometrics.descriptive_statistics(df, all_vars)
            numeric_cols = df[all_vars].apply(pd.to_numeric, errors="coerce")
            extra = numeric_cols.agg(
                ["median", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]
            ).T
            extra.columns = ["Median", "P25", "P75"]
            self.current_desc_df = raw_desc.join(extra)
            self.current_desc_df.columns = ["N", "Mean", "Std.Dev", "Min", "Max", "Median", "P25", "P75"]
            self._fill_table(self.table_desc, self.current_desc_df, include_index=True)

            # 2. Correlation Matrix
            self.current_corr_df = Econometrics.correlation_matrix_with_stars(df, all_vars)
            self._fill_table(self.table_corr, self.current_corr_df, include_index=True)

            # 3. VIF
            vif_dict = Econometrics.calculate_vif(df, conf["X"] + conf["Controls"])
            self.current_vif_df = pd.DataFrame(list(vif_dict.items()), columns=["Variable", "VIF"]).set_index("Variable")
            self._fill_table(self.table_vif, self.current_vif_df, include_index=True)

            self.current_export_sections = [
                {
                    "type": "dataframe",
                    "title": "Table: Summary Statistics",
                    "df": self.current_desc_df,
                    "include_index": True,
                    "decimals": 3,
                },
                {
                    "type": "dataframe",
                    "title": "Table: Correlation Matrix",
                    "df": self.current_corr_df,
                    "include_index": True,
                    "decimals": 3,
                },
                {
                    "type": "dataframe",
                    "title": "Table: Variance Inflation Factors",
                    "df": self.current_vif_df,
                    "include_index": True,
                    "decimals": 3,
                },
            ]

            self.combo_plot_x.clear()
            self.combo_plot_y.clear()
            self.combo_plot_x.addItems(all_vars)
            self.combo_plot_y.addItems(all_vars)

            QMessageBox.information(self, "成功", "统计信息刷新成功！")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"计算统计量时发生错误: {str(e)}")

    def _fill_table(self, table: QTableWidget, df: pd.DataFrame, include_index=False):
        if df.empty:
            table.clear()
            return

        rows = df.shape[0]
        cols = df.shape[1] + (1 if include_index else 0)
        table.setRowCount(rows)
        table.setColumnCount(cols)

        headers = []
        if include_index:
            headers.append("Variable")
        headers.extend(df.columns)
        table.setHorizontalHeaderLabels(headers)

        for i in range(rows):
            if include_index:
                table.setItem(i, 0, QTableWidgetItem(str(df.index[i])))

            for j in range(df.shape[1]):
                col_idx = j + 1 if include_index else j
                val = df.iat[i, j]
                if isinstance(val, float):
                    text = f"{val:.3f}"
                else:
                    text = str(val)
                table.setItem(i, col_idx, QTableWidgetItem(text))

        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    def _style_plot_axis(self, ax):
        self.figure.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#111c2d")
        ax.grid(True, color="#274164", linestyle="--", linewidth=0.6, alpha=0.35)
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#cbd5e1")
        ax.title.set_color("#f8fafc")
        ax.xaxis.label.set_color("#cbd5e1")
        ax.yaxis.label.set_color("#cbd5e1")

    def export_stats(self):
        if not self.current_export_sections:
            QMessageBox.warning(self, "警告", "没有可导出的数据，请先刷新。")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "导出为Word", "Descriptive_Stats.docx", "Word Documents (*.docx)")
        if not file_path:
            return

        try:
            self.exporter.export_three_line_bundle(self.current_export_sections, file_path)
            QMessageBox.information(self, "成功", f"成功导出为 {file_path}")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"导出Word失败: {str(e)}")

    def plot_kde(self):
        var_x = self.combo_plot_x.currentText()
        state = self.main_window.state_manager.get_current_state()
        if not var_x or not state or state.df is None:
            return

        df = state.df.dropna(subset=[var_x])
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        try:
            import seaborn as sns
            sns.kdeplot(df[var_x], ax=ax, fill=True, color='teal')
        except ImportError:
            ax.hist(df[var_x], bins=30, density=True, color='teal', alpha=0.6)
        ax.set_title(f"Kernel Density Estimation: {var_x}")
        ax.set_xlabel(var_x)
        ax.set_ylabel("Density")
        self._style_plot_axis(ax)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def plot_scatter(self):
        var_x = self.combo_plot_x.currentText()
        var_y = self.combo_plot_y.currentText()
        state = self.main_window.state_manager.get_current_state()
        if not var_x or not var_y or not state or state.df is None:
            return

        df = state.df.dropna(subset=[var_x, var_y])
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        try:
            import seaborn as sns
            sns.regplot(x=df[var_x], y=df[var_y], ax=ax, scatter_kws={'alpha': 0.5, 's': 10}, line_kws={'color': 'red'})
        except ImportError:
            ax.scatter(df[var_x], df[var_y], alpha=0.5, s=10, color='teal')
            coeffs = np.polyfit(df[var_x], df[var_y], 1)
            x_sorted = np.sort(df[var_x].to_numpy())
            ax.plot(x_sorted, coeffs[0] * x_sorted + coeffs[1], color='red')
        ax.set_title(f"Scatter Plot & Linear Fit: {var_x} vs {var_y}")
        ax.set_xlabel(var_x)
        ax.set_ylabel(var_y)
        self._style_plot_axis(ax)
        self.figure.tight_layout()
        self.canvas.draw_idle()
