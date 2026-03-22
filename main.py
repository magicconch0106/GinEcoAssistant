import logging
import os
import sys
import warnings

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication


def configure_runtime():
    os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")

    warnings.filterwarnings(
        "ignore",
        message=r"Glyph .* missing from font\(s\).*",
        category=UserWarning,
    )
    warnings.filterwarnings(
        "ignore",
        message=r"invalid value encountered in sqrt",
        category=RuntimeWarning,
        module=r"linearmodels\.iv\.results",
    )
    warnings.filterwarnings(
        "ignore",
        message=r"invalid value encountered in sqrt",
        category=RuntimeWarning,
        module=r"linearmodels\.panel\.results",
    )

    logging.getLogger("matplotlib").setLevel(logging.ERROR)

    import matplotlib

    try:
        matplotlib.set_loglevel("error")
    except Exception:
        pass

    matplotlib.rcParams["font.family"] = ["Microsoft YaHei", "Segoe UI", "DejaVu Sans"]
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Segoe UI", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    configure_runtime()

    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("GinEcoAssistant")

    app.setFont(QFont("Microsoft YaHei", 10))

    style_path = os.path.join(os.path.dirname(__file__), "gui", "styles.qss")
    if os.path.exists(style_path):
        with open(style_path, "r", encoding="utf-8") as f:
            app.setStyleSheet(f.read())

    from gui.main_window import MainWindow

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
