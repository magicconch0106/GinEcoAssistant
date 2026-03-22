import html

import pandas as pd
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

class Exporter:
    def __init__(self):
        self.stata_code = []

    def set_cell_border(self, cell, **kwargs):
        """Set border for a Word document cell."""
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        
        tcBorders = OxmlElement('w:tcBorders')
        for border_name in ['top', 'left', 'bottom', 'right']:
            if border_name in kwargs:
                border = OxmlElement(f'w:{border_name}')
                for key, value in kwargs[border_name].items():
                    border.set(qn(f'w:{key}'), str(value))
                tcBorders.append(border)
        tcPr.append(tcBorders)

    def export_table_to_word(self, df: pd.DataFrame, file_path: str, title: str = "Table", include_index=True):
        doc = Document()
        
        # Add Title
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(title)
        run.bold = True
        run.font.size = Pt(12)
        
        # Determine cols
        cols = [''] + df.columns.tolist() if include_index else df.columns.tolist()
        num_cols = len(cols)
        num_rows = len(df) + 1 # +1 for header
        
        table = doc.add_table(rows=num_rows, cols=num_cols)
        table.style = 'Table Grid'
        
        # Set Header
        for j, col_name in enumerate(cols):
            cell = table.cell(0, j)
            cell.text = str(col_name)
            self._set_three_line_borders(cell, is_header=True)
            
        # Set Data
        for i in range(len(df)):
            row_idx = i + 1
            if include_index:
                cell = table.cell(row_idx, 0)
                cell.text = str(df.index[i])
                self._set_three_line_borders(cell, is_last_row=(i == len(df)-1))
            
            for j in range(len(df.columns)):
                col_idx = j + 1 if include_index else j
                cell = table.cell(row_idx, col_idx)
                val = df.iat[i, j]
                # Try formatting numbers to 4 decimals
                try:
                    text_val = f"{float(val):.4f}" if isinstance(val, (int, float)) else str(val)
                except:
                    text_val = str(val)
                cell.text = text_val
                self._set_three_line_borders(cell, is_last_row=(i == len(df)-1))
                
        doc.save(file_path)

    def _set_three_line_borders(self, cell, is_header=False, is_last_row=False):
        # 3-line table: Top line thick, bottom header line thin, bottom table line thick
        kwargs = {
            'left': {'val': 'nil'},
            'right': {'val': 'nil'}
        }
        
        if is_header:
            kwargs['top'] = {'val': 'single', 'sz': '12', 'space': '0'}
            kwargs['bottom'] = {'val': 'single', 'sz': '6', 'space': '0'}
        elif is_last_row:
            kwargs['top'] = {'val': 'nil'}
            kwargs['bottom'] = {'val': 'single', 'sz': '12', 'space': '0'}
        else:
            kwargs['top'] = {'val': 'nil'}
            kwargs['bottom'] = {'val': 'nil'}
            
        self.set_cell_border(cell, **kwargs)

    def add_stata_command(self, cmd: str):
        self.stata_code.append(cmd)

    def export_stata_do_file(self, file_path: str):
        with open(file_path, 'w', encoding='utf-8') as f:
            for cmd in self.stata_code:
                f.write(cmd + "\n")

    def _write_cell_text(self, cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER, font_size=12):
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = align
        run = paragraph.add_run(str(text))
        run.bold = bold
        run.font.size = Pt(font_size)

    def _collect_section_labels(self, model_columns, section_key):
        labels = []
        for model in model_columns:
            for row in model.get(section_key, []):
                label = row.get("label", "")
                if label and label not in labels:
                    labels.append(label)
        return labels

    def _find_model_row(self, model, section_key, label):
        for row in model.get(section_key, []):
            if row.get("label") == label:
                return row
        return None

    def _add_title(self, doc, title, font_size=13):
        if not title:
            return
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        title_run = title_p.add_run(title)
        title_run.bold = True
        title_run.font.size = Pt(font_size)

    def _add_regression_three_line_table(self, doc, model_columns, title=""):
        if not model_columns:
            raise ValueError("回归三线表至少需要 1 列模型结果。")

        coef_labels = self._collect_section_labels(model_columns, "coef_rows")
        indicator_labels = self._collect_section_labels(model_columns, "indicator_rows")
        stat_labels = self._collect_section_labels(model_columns, "stats_rows")

        row_count = 2 + len(coef_labels) * 2 + len(indicator_labels) + len(stat_labels)
        col_count = len(model_columns) + 1

        self._add_title(doc, title, font_size=13)
        table = doc.add_table(rows=row_count, cols=col_count)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        self._write_cell_text(table.cell(0, 0), "", bold=True)
        self._write_cell_text(table.cell(1, 0), "", bold=False)
        for col_idx, model in enumerate(model_columns, start=1):
            self._write_cell_text(table.cell(0, col_idx), model.get("column_label", f"({col_idx})"), bold=True)
            self._write_cell_text(table.cell(1, col_idx), model.get("dep_var_label", ""), bold=False)

        cursor = 2
        for label in coef_labels:
            self._write_cell_text(table.cell(cursor, 0), label, align=WD_ALIGN_PARAGRAPH.CENTER)
            self._write_cell_text(table.cell(cursor + 1, 0), "", align=WD_ALIGN_PARAGRAPH.CENTER)
            for col_idx, model in enumerate(model_columns, start=1):
                row = self._find_model_row(model, "coef_rows", label)
                coef_text = row.get("coef", "") if row else ""
                se_text = row.get("se", "") if row else ""
                self._write_cell_text(table.cell(cursor, col_idx), coef_text)
                self._write_cell_text(table.cell(cursor + 1, col_idx), se_text)
            cursor += 2

        for label in indicator_labels:
            self._write_cell_text(table.cell(cursor, 0), label, align=WD_ALIGN_PARAGRAPH.CENTER)
            for col_idx, model in enumerate(model_columns, start=1):
                row = self._find_model_row(model, "indicator_rows", label)
                value = row.get("value", "") if row else ""
                self._write_cell_text(table.cell(cursor, col_idx), value)
            cursor += 1

        for label in stat_labels:
            self._write_cell_text(table.cell(cursor, 0), label, align=WD_ALIGN_PARAGRAPH.CENTER)
            for col_idx, model in enumerate(model_columns, start=1):
                row = self._find_model_row(model, "stats_rows", label)
                value = row.get("value", "") if row else ""
                self._write_cell_text(table.cell(cursor, col_idx), value)
            cursor += 1

        for row_idx in range(row_count):
            for col_idx in range(col_count):
                cell = table.cell(row_idx, col_idx)
                border_kwargs = {
                    "left": {"val": "nil"},
                    "right": {"val": "nil"},
                    "top": {"val": "nil"},
                    "bottom": {"val": "nil"},
                }
                if row_idx == 0:
                    border_kwargs["top"] = {"val": "single", "sz": "12", "space": "0"}
                if row_idx == 1:
                    border_kwargs["bottom"] = {"val": "single", "sz": "6", "space": "0"}
                if row_idx == row_count - 1:
                    border_kwargs["bottom"] = {"val": "single", "sz": "12", "space": "0"}
                self.set_cell_border(cell, **border_kwargs)

    def _add_dataframe_three_line_table(self, doc, df, title="", include_index=False, decimals=4):
        if df is None or df.empty:
            raise ValueError("三线表导出需要非空数据。")

        work_df = df.copy()
        if include_index:
            work_df.insert(0, work_df.index.name or "项目", work_df.index.astype(str))

        self._add_title(doc, title, font_size=13)
        table = doc.add_table(rows=len(work_df) + 1, cols=len(work_df.columns))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        for col_idx, col_name in enumerate(work_df.columns):
            cell = table.cell(0, col_idx)
            self._write_cell_text(cell, col_name, bold=True)
            self._set_three_line_borders(cell, is_header=True)

        for row_idx in range(len(work_df)):
            for col_idx in range(len(work_df.columns)):
                cell = table.cell(row_idx + 1, col_idx)
                value = work_df.iat[row_idx, col_idx]
                self._write_cell_text(cell, self._format_value(value, decimals=decimals))
                self._set_three_line_borders(cell, is_last_row=(row_idx == len(work_df) - 1))

    def export_three_line_bundle(self, sections, file_path):
        if not sections:
            raise ValueError("至少需要 1 个导出板块。")

        doc = Document()
        for index, section in enumerate(sections):
            section_type = section.get("type")
            title = section.get("title", "")
            if section_type == "regression":
                self._add_regression_three_line_table(doc, section.get("model_columns", []), title=title)
            elif section_type == "dataframe":
                self._add_dataframe_three_line_table(
                    doc,
                    section.get("df"),
                    title=title,
                    include_index=section.get("include_index", False),
                    decimals=section.get("decimals", 4),
                )
            else:
                raise ValueError(f"不支持的导出板块类型: {section_type}")

            if index != len(sections) - 1:
                doc.add_paragraph()

        doc.save(file_path)

    def _format_value(self, value, decimals=4):
        try:
            if pd.isna(value):
                return ""
        except Exception:
            pass
        if isinstance(value, (int, float)):
            return f"{float(value):.{decimals}f}"
        return str(value)

    def has_constant(self, result):
        params = pd.Series(getattr(result, "params", pd.Series(dtype=float)))
        return any(str(label) == "const" for label in params.index)

    def build_standard_notes(self, config, result):
        from core.econometrics import Econometrics

        has_fe = bool(
            config.get("fe_entity")
            or config.get("fe_time")
            or config.get("other_fe_vars")
            or config.get("interaction_fe_pairs")
        )
        fit_stats = Econometrics._fit_stats(result)
        indicator_rows = [
            {"label": "控制变量", "value": "控制" if config.get("controls") else "否"},
            {"label": "固定效应", "value": "控制" if has_fe else "否"},
            {"label": "常数项", "value": "保留" if self.has_constant(result) else "否"},
        ]
        stats_rows = [
            {
                "label": "观测值",
                "value": f"{fit_stats.get('nobs', float('nan')):.0f}" if pd.notna(fit_stats.get("nobs")) else "",
            },
            {
                "label": "Adj.R2",
                "value": f"{fit_stats.get('adj_rsquared', float('nan')):.4f}"
                if pd.notna(fit_stats.get("adj_rsquared"))
                else "",
            },
        ]
        return indicator_rows, stats_rows

    def build_model_column_from_result(
        self,
        result,
        dep_var_label,
        column_label="(1)",
        indicator_rows=None,
        stats_rows=None,
        label_map=None,
        include_const=True,
    ):
        from core.econometrics import Econometrics

        table_df = Econometrics.result_to_dataframe(result)
        coef_rows = []
        seen_labels = set()
        for row_label in table_df.index:
            if not include_const and str(row_label) == "const":
                continue
            if str(row_label) in seen_labels:
                continue
            seen_labels.add(str(row_label))
            row = table_df.loc[row_label]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            display_label = (label_map or {}).get(str(row_label), str(row_label))
            coef_text = ""
            if pd.notna(row.get("coef", pd.NA)):
                coef_text = f"{float(row['coef']):.4f}{row.get('stars', '')}"
            se_text = ""
            if pd.notna(row.get("std_err", pd.NA)):
                se_text = f"({float(row['std_err']):.4f})"
            coef_rows.append({"label": display_label, "coef": coef_text, "se": se_text})

        return {
            "column_label": column_label,
            "dep_var_label": dep_var_label,
            "coef_rows": coef_rows,
            "indicator_rows": indicator_rows or [],
            "stats_rows": stats_rows or [],
        }

    def render_regression_three_line_html(self, model_columns, title=""):
        if not model_columns:
            return "<p>暂无结果。</p>"

        def collect_labels(section_key):
            labels = []
            for model in model_columns:
                for row in model.get(section_key, []):
                    label = row.get("label", "")
                    if label and label not in labels:
                        labels.append(label)
            return labels

        def find_row(section_key, label, model):
            for row in model.get(section_key, []):
                if row.get("label") == label:
                    return row
            return None

        coef_labels = collect_labels("coef_rows")
        indicator_labels = collect_labels("indicator_rows")
        stat_labels = collect_labels("stats_rows")

        rows = []
        rows.append("<tr>" + "".join(
            [self._html_cell("", header=True)]
            + [self._html_cell(model.get("column_label", ""), header=True) for model in model_columns]
        ) + "</tr>")
        rows.append("<tr>" + "".join(
            [self._html_cell("")]
            + [self._html_cell(model.get("dep_var_label", "")) for model in model_columns]
        ) + "</tr>")

        for label in coef_labels:
            coef_cells = [self._html_cell(label, align="left")]
            se_cells = [self._html_cell("")]
            for model in model_columns:
                row = find_row("coef_rows", label, model)
                coef_cells.append(self._html_cell(row.get("coef", "") if row else ""))
                se_cells.append(self._html_cell(row.get("se", "") if row else ""))
            rows.append("<tr>" + "".join(coef_cells) + "</tr>")
            rows.append("<tr>" + "".join(se_cells) + "</tr>")

        for label in indicator_labels:
            row_cells = [self._html_cell(label, align="left")]
            for model in model_columns:
                row = find_row("indicator_rows", label, model)
                row_cells.append(self._html_cell(row.get("value", "") if row else ""))
            rows.append("<tr>" + "".join(row_cells) + "</tr>")

        for label in stat_labels:
            row_cells = [self._html_cell(label, align="left")]
            for model in model_columns:
                row = find_row("stats_rows", label, model)
                row_cells.append(self._html_cell(row.get("value", "") if row else ""))
            rows.append("<tr>" + "".join(row_cells) + "</tr>")

        title_html = f"<div style='text-align:center;font-weight:600;margin-bottom:10px;'>{html.escape(str(title))}</div>" if title else ""
        return (
            title_html
            + "<table align='center' style='margin: 0 auto; border-collapse:collapse;font-family:\"Microsoft YaHei UI\";"
            "font-size:13px;border-top:2px solid #1f2937;border-bottom:2px solid #1f2937;'>"
            + "".join(rows[:1])
            + "<tbody style='border-top:none;border-bottom:none;'>"
            + "".join(rows[1:])
            + "</tbody></table>"
        )

    def render_dataframe_three_line_html(self, df, title="", include_index=False, decimals=4):
        if df is None or df.empty:
            return "<p>暂无结果。</p>"

        work_df = df.copy()
        if include_index:
            work_df.insert(0, work_df.index.name or "项目", work_df.index.astype(str))

        header_html = "".join(self._html_cell(col, header=True) for col in work_df.columns)
        body_rows = []
        for _, row in work_df.iterrows():
            body_rows.append(
                "<tr>"
                + "".join(
                    self._html_cell(self._format_value(value, decimals=decimals), align="left" if idx == 0 else "center")
                    for idx, value in enumerate(row.tolist())
                )
                + "</tr>"
            )

        title_html = f"<div style='text-align:center;font-weight:600;margin-bottom:10px;'>{html.escape(str(title))}</div>" if title else ""
        return (
            title_html
            + "<table align='center' style='margin: 0 auto; border-collapse:collapse;font-family:\"Microsoft YaHei UI\";"
            "font-size:13px;border-top:2px solid #1f2937;border-bottom:2px solid #1f2937;'>"
            + f"<thead><tr>{header_html}</tr></thead>"
            + f"<tbody style='border-top:1px solid #1f2937'>{''.join(body_rows)}</tbody></table>"
        )

    def _html_cell(self, text, header=False, align="center"):
        font_weight = "600" if header else "400"
        border = "border-bottom:1px solid #1f2937;" if header else ""
        tag = "th" if header else "td"
        return (
            f"<{tag} style='padding:6px 10px;text-align:{align};font-weight:{font_weight};{border}'>"
            f"{html.escape(str(text))}</{tag}>"
        )

    def export_regression_three_line_table(self, model_columns, file_path: str, title: str = "表：基准回归结果"):
        doc = Document()
        self._add_regression_three_line_table(doc, model_columns, title=title)
        doc.save(file_path)
