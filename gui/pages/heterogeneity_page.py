from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, 
    QComboBox, QCheckBox, QGroupBox, QTextEdit, QMessageBox
)

import pandas as pd

from core.econometrics import Econometrics
from core.exporter import Exporter

class HeterogeneityPage(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.exporter = Exporter()
        self.current_export_sections = []
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)

        het_group = QGroupBox("异质性分析 (分组回归)")
        het_layout = QVBoxLayout()

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("选择异质性分组变量 (Group):"))
        self.combo_group = QComboBox()
        row1.addWidget(self.combo_group)
        row1.addStretch()
        het_layout.addLayout(row1)

        self.chk_mechanism = QCheckBox("将分组回归作为机制证据（自动生成学术解释文本）")
        self.chk_mechanism.setToolTip(
            "若处理效应在不同分组间系统性变化，可作为机制渠道的间接证据。"
        )
        het_layout.addWidget(self.chk_mechanism)

        btn_run = QPushButton("执行分组回归对照")
        btn_run.setProperty("class", "action-btn")
        btn_run.clicked.connect(self.run_heterogeneity)
        het_layout.addWidget(btn_run)

        het_group.setLayout(het_layout)
        layout.addWidget(het_group)

        self.txt_log = QTextEdit()
        self.txt_log.setPlaceholderText("这里将输出所有子样本分组的回放对照结果...")
        layout.addWidget(self.txt_log, 1)

    def refresh_vars(self):
        state = self.main_window.state_manager.get_current_state()
        if not state:
            return
        self.combo_group.clear()
        self.combo_group.addItems(state.vars_config.get("Group", []))

    def _build_mechanism_text(self, group_var, result_df, x_var):
        """构建标准化的机制证据学术解释文本。"""
        valid = result_df.copy()
        try:
            valid["_coef"] = pd.to_numeric(valid["系数"], errors="coerce")
            valid["_pval"] = pd.to_numeric(valid["P值"], errors="coerce")
            valid = valid.dropna(subset=["_coef"])
            if valid.empty:
                return ""
            sig_groups = valid[valid["_pval"] < 0.1]
            if sig_groups.empty:
                return (
                    f"<div style='margin-top:16px;padding:12px;border-left:3px solid #f59e0b;'>"
                    f"<b>机制证据解读：</b>按 {group_var} 分组后，各组核心解释变量 {x_var} "
                    f"均不显著，未发现异质性作为机制证据的支持。</div>"
                )
            sig_labels = "、".join(sig_groups["组别"].astype(str).tolist())
            return (
                f"<div style='margin-top:16px;padding:12px;border-left:3px solid #22c55e;'>"
                f"<b>机制证据解读：</b>按 {group_var} 分组后，{x_var} 在 [{sig_labels}] 组显著，"
                f"而在其余组不显著或系数更小。该异质性模式表明，主效应可能通过与 {group_var} "
                f"相关的渠道传导——{group_var} 特征差异越大的子样本，效应越明显。"
                f"<br><i>（注：此为间接证据，非正式因果中介识别。）</i></div>"
            )
        except Exception:
            return ""

    def run_heterogeneity(self):
        state = self.main_window.state_manager.get_current_state()
        if not state or state.df is None:
            return

        group_var = self.combo_group.currentText()
        x_vars = state.vars_config.get("X", [])
        y_vars = state.vars_config.get("Y", [])

        if not group_var or not x_vars or not y_vars:
            QMessageBox.warning(self, "警告", "请确保在上传页面配置了目标Y，核心解释X，以及至少一个分组变量(Group)。")
            return

        y = y_vars[0]
        x = x_vars[0]
        df = state.df.copy()
        controls = [var for var in state.vars_config.get("Controls", []) if var in df.columns and var not in [y, x, group_var]]

        try:
            unique_groups = df[group_var].dropna().unique()
            group_var_used = group_var
            
            if len(unique_groups) > 10:
                if pd.api.types.is_numeric_dtype(df[group_var]):
                    p25 = df[group_var].quantile(0.25)
                    p75 = df[group_var].quantile(0.75)
                    
                    def assign_group(val):
                        if pd.isna(val): return pd.NA
                        if val <= p25: return "1_Low(<=25%)"
                        elif val >= p75: return "3_High(>=75%)"
                        else: return "2_Medium(25%-75%)"
                        
                    group_var_used = group_var + "_auto_group"
                    df[group_var_used] = df[group_var].apply(assign_group)
                    # For continuous, we artificially define the 3 unique groups
                    unique_groups = ["1_Low(<=25%)", "2_Medium(25%-75%)", "3_High(>=75%)"]
                else:
                    QMessageBox.warning(self, "警告", f"非数值型分组变量 {group_var} 拥有超过10个种类，不适合进行分组回归。")
                    return

            base_config = self.main_window.regression_page.get_model_config(show_messages=False)
            if base_config:
                entity_col = base_config["entity_col"]
                time_col = base_config["time_col"]
                fe_entity = base_config["fe_entity"]
                fe_time = base_config["fe_time"]
                other_fe_vars = base_config.get("other_fe_vars", [])
                interaction_fe_pairs = base_config.get("interaction_fe_pairs", [])
                cov_type = base_config["cov_type"]
                cluster_cols = base_config["cluster_cols"]
            else:
                entity_col = None
                time_col = None
                fe_entity = False
                fe_time = False
                other_fe_vars = []
                interaction_fe_pairs = []
                cov_type = "robust"
                cluster_cols = []

            rows = []

            for group_val in sorted(unique_groups):
                sub_df = df[df[group_var_used] == group_val]

                try:
                    res, _ = Econometrics.run_regression(
                        sub_df,
                        y,
                        [x],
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
                    focus = Econometrics.focus_row(res, x)
                    rows.append(
                        {
                            "组别": str(group_val),
                            "样本量": int(Econometrics._fit_stats(res).get("nobs", 0)),
                            "系数": focus.get("coef", pd.NA),
                            "标准误": focus.get("std_err", pd.NA),
                            "P值": focus.get("p_value", pd.NA),
                            "显著性": focus.get("stars", ""),
                        }
                    )
                except Exception as ex:
                    rows.append(
                        {
                            "组别": str(group_val),
                            "样本量": len(sub_df),
                            "系数": pd.NA,
                            "标准误": pd.NA,
                            "P值": pd.NA,
                            "显著性": f"失败: {str(ex)}",
                        }
                    )

            result_df = pd.DataFrame(rows)
            self.current_export_sections = [
                {
                    "type": "dataframe",
                    "title": f"表：异质性分组回归结果（按 {group_var}）",
                    "df": result_df,
                    "include_index": False,
                }
            ]
            html = self.exporter.render_dataframe_three_line_html(
                result_df,
                title=f"表：异质性分组回归结果（按 {group_var}）",
            )
            # 机制证据文本
            if self.chk_mechanism.isChecked():
                html += self._build_mechanism_text(group_var, result_df, x)

            self.txt_log.setHtml(html)

        except Exception as e:
            self.current_export_sections = []
            self.txt_log.setPlainText(f"执行失败: {str(e)}")
