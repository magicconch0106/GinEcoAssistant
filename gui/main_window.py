from PyQt5.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QGraphicsDropShadowEffect,
)
from PyQt5.QtGui import QColor

from core.state_manager import StateManager
from gui.pages.desc_stats_page import DescStatsPage
from gui.pages.endogeneity_page import EndogeneityPage
from gui.pages.export_page import ExportPage
from gui.pages.heterogeneity_page import HeterogeneityPage
from gui.pages.mediation_page import MediationPage
from gui.pages.moderation_page import ModerationPage
from gui.pages.regression_page import RegressionPage
from gui.pages.did_page import DIDPage
from gui.pages.robustness_page import RobustnessPage
from gui.pages.upload_page import UploadPage


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setObjectName("RootWindow")
        self.setWindowTitle("GinEcoAssistant")
        self.resize(1480, 920)
        self.setMinimumSize(1240, 780)

        self.state_manager = StateManager()
        self.nav_titles = [
            "✦  数据上传",
            "⊞  描述统计",
            "❖  基准回归",
            "⊘  DID分析",
            "◧  稳健性",
            "◈  内生性",
            "◑  调节效应",
            "◒  中介效应",
            "◨  异质性",
            "⇲  导出中心",
        ]
        self.page_descriptions = [
            "合并数据、识别面板结构，并集中管理 Y / X / Controls / 工具变量。",
            "生成描述统计、相关矩阵、VIF 与探索图，先把样本画像看清楚。",
            "设定基准规格、固定效应与聚类标准误，作为全流程的主规格。",
            "支持平行趋势检验、PSM-DID 匹配评估以及政策时间和个体的组合安慰剂检验。",
            "围绕当前主规格批量执行替换变量、缩尾、子样本与安慰剂检验。",
            "独立完成工具变量、第一阶段诊断、Wu-Hausman 与 2SLS 结果输出。",
            "检验调节项和交互效应，帮助梳理边际影响是否存在条件差异。",
            "保留两步法和三步法，并支持 bootstrap 中介效应推断。",
            "基于分组变量做分组回归，观察不同样本切片下的估计差异。",
            "集中导出数据、报告和结果摘要，便于论文写作与复核。",
        ]
        self._init_ui()

    @staticmethod
    def empty_var_config():
        return {
            "Y": [],
            "X": [],
            "Controls": [],
            "Moderators": [],
            "Mediators": [],
            "Replace_Y": [],
            "Replace_X": [],
            "Group": [],
            "Instruments": [],
        }

    def _init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)

        main_layout = QHBoxLayout(main_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(248)

        shadow_sidebar = QGraphicsDropShadowEffect(self)
        shadow_sidebar.setBlurRadius(30)
        shadow_sidebar.setXOffset(5)
        shadow_sidebar.setYOffset(0)
        shadow_sidebar.setColor(QColor(0, 0, 0, 80))
        self.sidebar.setGraphicsEffect(shadow_sidebar)
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(0, 18, 0, 18)
        sidebar_layout.setSpacing(4)

        brand = QLabel("GinEcoAssistant")
        brand.setObjectName("SidebarBrand")
        sidebar_layout.addWidget(brand)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons = {}
        for index, text in enumerate(self.nav_titles):
            button = QPushButton(text)
            button.setCheckable(True)
            button.clicked.connect(self._on_nav_clicked)
            self.nav_group.addButton(button, index)
            self.nav_buttons[index] = button
            sidebar_layout.addWidget(button)

        sidebar_layout.addStretch()

        footer = QLabel("稳健标准误 / IV-2SLS / Bootstrap")
        footer.setObjectName("SidebarFooter")
        sidebar_layout.addWidget(footer)

        self.content_container = QWidget()
        content_layout = QVBoxLayout(self.content_container)
        content_layout.setContentsMargins(32, 28, 32, 32)
        content_layout.setSpacing(24)

        self.header = QFrame()
        self.header.setObjectName("Header")

        shadow_header = QGraphicsDropShadowEffect(self)
        shadow_header.setBlurRadius(20)
        shadow_header.setXOffset(0)
        shadow_header.setYOffset(8)
        shadow_header.setColor(QColor(0, 0, 0, 50))
        self.header.setGraphicsEffect(shadow_header)
        header_layout = QHBoxLayout(self.header)
        header_layout.setContentsMargins(26, 20, 26, 20)
        header_layout.setSpacing(20)

        header_text_layout = QVBoxLayout()
        header_text_layout.setSpacing(4)

        self.page_title = QLabel()
        self.page_title.setProperty("role", "page-title")
        header_text_layout.addWidget(self.page_title)

        self.page_subtitle = QLabel()
        self.page_subtitle.setProperty("role", "page-subtitle")
        self.page_subtitle.setWordWrap(True)
        header_text_layout.addWidget(self.page_subtitle)

        header_layout.addLayout(header_text_layout, 1)

        self.data_badge = QLabel()
        self.data_badge.setProperty("role", "badge-primary")
        header_layout.addWidget(self.data_badge)

        self.variable_badge = QLabel()
        self.variable_badge.setProperty("role", "badge-primary")
        header_layout.addWidget(self.variable_badge)

        self.state_badge = QLabel()
        self.state_badge.setProperty("role", "badge-secondary")
        header_layout.addWidget(self.state_badge)

        self.btn_undo = QPushButton("撤销")
        self.btn_redo = QPushButton("重做")
        self.btn_undo.setProperty("class", "secondary-btn")
        self.btn_redo.setProperty("class", "secondary-btn")
        header_layout.addWidget(self.btn_undo)
        header_layout.addWidget(self.btn_redo)

        content_layout.addWidget(self.header)

        self.stacked_widget = QStackedWidget()
        self.stacked_widget.setObjectName("ContentArea")

        self.upload_page = UploadPage(self)
        self.desc_stats_page = DescStatsPage(self)
        self.regression_page = RegressionPage(self)
        self.did_page = DIDPage(self)
        self.robustness_page = RobustnessPage(self)
        self.endogeneity_page = EndogeneityPage(self)
        self.moderation_page = ModerationPage(self)
        self.mediation_page = MediationPage(self)
        self.heterogeneity_page = HeterogeneityPage(self)
        self.export_page = ExportPage(self)

        self.pages = [
            self.upload_page,
            self.desc_stats_page,
            self.regression_page,
            self.did_page,
            self.robustness_page,
            self.endogeneity_page,
            self.moderation_page,
            self.mediation_page,
            self.heterogeneity_page,
            self.export_page,
        ]

        for page in self.pages:
            self.stacked_widget.addWidget(self._wrap_page(page))

        content_layout.addWidget(self.stacked_widget, 1)

        main_layout.addWidget(self.sidebar)
        main_layout.addWidget(self.content_container, 1)

        self.nav_buttons[0].setChecked(True)
        self.stacked_widget.setCurrentIndex(0)

        self.btn_undo.clicked.connect(self.action_undo)
        self.btn_redo.clicked.connect(self.action_redo)
        self.update_undo_redo_buttons()
        self._refresh_pages()
        self._update_header_context(0)

    def _wrap_page(self, page):
        container = QWidget()
        container_layout = QVBoxLayout(container)
        container_layout.setContentsMargins(0, 0, 0, 0)
        container_layout.setSpacing(0)
        container_layout.addWidget(page)
        container_layout.addStretch()

        scroll = QScrollArea()
        scroll.setObjectName("PageScrollArea")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setWidget(container)
        return scroll

    def _update_header_context(self, page_index=None):
        index = self.stacked_widget.currentIndex() if page_index is None else page_index
        self.page_title.setText(self.nav_titles[index])
        self.page_subtitle.setText(self.page_descriptions[index])

        state = self.state_manager.get_current_state()
        if state and state.df is not None:
            rows, cols = state.df.shape
            self.data_badge.setText(f"样本 {rows:,} 行")
            self.variable_badge.setText(f"变量 {cols} 列")
            description = (state.description or "已载入数据").strip()
            if len(description) > 24:
                description = f"{description[:24]}..."
            self.state_badge.setText(description)
        else:
            self.data_badge.setText("未载入数据")
            self.variable_badge.setText("变量 0 列")
            self.state_badge.setText("等待导入")

    def update_undo_redo_buttons(self):
        self.btn_undo.setEnabled(self.state_manager.can_undo())
        self.btn_redo.setEnabled(self.state_manager.can_redo())

        current_state = self.state_manager.get_current_state()
        description = current_state.description if current_state else "空状态"
        self.btn_undo.setToolTip(f"撤销到上一步状态：{description}")
        self.btn_redo.setToolTip("重做上一次被撤销的状态")
        self._update_header_context()

    def action_undo(self):
        if self.state_manager.undo():
            self.update_undo_redo_buttons()
            self._sync_state_to_ui()

    def action_redo(self):
        if self.state_manager.redo():
            self.update_undo_redo_buttons()
            self._sync_state_to_ui()

    def _normalize_var_config(self, vars_config):
        normalized = self.empty_var_config()
        for key, value in (vars_config or {}).items():
            if key in normalized:
                normalized[key] = list(value)
        return normalized

    def _refresh_pages(self):
        for page in [
            self.regression_page,
            self.did_page,
            self.robustness_page,
            self.endogeneity_page,
            self.moderation_page,
            self.mediation_page,
            self.heterogeneity_page,
            self.export_page,
        ]:
            if hasattr(page, "refresh_vars"):
                page.refresh_vars()
        self._update_header_context()

    def _sync_state_to_ui(self):
        state = self.state_manager.get_current_state()
        if state and state.df is not None:
            vars_config = self._normalize_var_config(state.vars_config)
            self.upload_page.current_df = state.df.copy()
            self.upload_page.var_config = vars_config
            self.upload_page.update_table_view()
            self.upload_page.list_all_vars.clear()
            self.upload_page.list_all_vars.addItems(self.upload_page.current_df.columns.tolist())
            self.upload_page.refresh_target_list()
        else:
            self.upload_page.current_df = None
            self.upload_page.data_table.clear()
            self.upload_page.list_all_vars.clear()
            self.upload_page.list_target_vars.clear()
            self.upload_page.var_config = self.empty_var_config()
            self.upload_page.refresh_target_list()

        self._refresh_pages()

    def _on_nav_clicked(self):
        button = self.sender()
        index = self.nav_group.id(button)
        self.stacked_widget.setCurrentIndex(index)
        self._refresh_pages()
        self._update_header_context(index)
