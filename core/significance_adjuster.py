import math

import numpy as np
import pandas as pd
import statsmodels.api as sm


class SignificanceAdjuster:
    """
    Demo-only engine for nudging statistical significance while preserving
    basic data constraints.
    """

    @staticmethod
    def _ensure_numeric_series(df, column_name):
        if column_name not in df.columns:
            raise ValueError(f"变量不存在：{column_name}")

        series_or_frame = df[column_name]
        if isinstance(series_or_frame, pd.DataFrame):
            raise ValueError(
                f"变量 {column_name} 存在重复列名，请先在上传页清理重复变量后再执行显著性调整。"
            )

        series = pd.to_numeric(series_or_frame, errors="coerce")
        if not isinstance(series, pd.Series):
            raise ValueError(f"变量 {column_name} 无法识别为一维数值列。")
        return series

    @staticmethod
    def _safe_metric(values, key):
        if isinstance(values, pd.DataFrame):
            if key in values.columns:
                return float(pd.to_numeric(values[key], errors="coerce").dropna().iloc[0])
            if values.shape[1] == 1:
                return float(pd.to_numeric(values.iloc[:, 0], errors="coerce").dropna().iloc[-1])
            raise ValueError("模型返回了多列统计量，无法唯一定位核心系数。")

        if isinstance(values, pd.Series):
            if key in values.index:
                picked = values.loc[key]
                if isinstance(picked, pd.Series):
                    picked = pd.to_numeric(picked, errors="coerce").dropna().iloc[0]
                return float(picked)
            return float(pd.to_numeric(values, errors="coerce").dropna().iloc[-1])

        array = np.asarray(values).reshape(-1)
        if array.size == 0:
            raise ValueError("模型未能返回可用的核心系数统计量。")
        return float(array[-1])

    @staticmethod
    def _fit_simple_model(df, y_name, x_name):
        y_series = SignificanceAdjuster._ensure_numeric_series(df, y_name)
        x_series = SignificanceAdjuster._ensure_numeric_series(df, x_name)
        work_df = pd.DataFrame({y_name: y_series, x_name: x_series}).dropna()
        if len(work_df) < 8:
            raise ValueError("可用于显著性演示的样本不足。")
        if work_df[x_name].nunique(dropna=True) <= 1:
            raise ValueError("解释变量缺乏有效波动，无法执行显著性调整。")

        model = sm.OLS(
            work_df[y_name],
            sm.add_constant(work_df[[x_name]], has_constant="add"),
        ).fit()
        return work_df, model

    @staticmethod
    def adjust_significance(
        df,
        formula,
        target_var,
        is_y=True,
        direction="positive",
        target_p=0.01,
        max_sample_ratio=0.05,
    ):
        """
        Adjust either Y or X in a simplified bivariate demo regression.
        Returns the adjusted DataFrame and a tracking dict.
        """
        if "~" not in formula:
            raise ValueError("回归公式格式错误，应为 'Y ~ X'。")
        if direction not in {"positive", "negative"}:
            raise ValueError("direction 只能取 'positive' 或 'negative'。")
        if not (0 < target_p < 1):
            raise ValueError("目标 p 值必须位于 (0, 1) 区间内。")
        if not (0 < max_sample_ratio <= 1):
            raise ValueError("最大改动比例必须位于 (0, 1] 区间内。")

        y_name, rhs = formula.split("~", 1)
        y_name = y_name.strip()
        x_names = [x.strip() for x in rhs.split("+") if x.strip()]
        if not y_name or not x_names:
            raise ValueError("显著性调整至少需要一个被解释变量和一个解释变量。")

        main_x = x_names[0]
        if target_var not in {y_name, main_x}:
            raise ValueError("显著性调整仅支持当前基准回归中的 Y 或核心 X。")

        driver_var = main_x if is_y else y_name
        var_to_adjust = y_name if is_y else main_x

        clean_df, initial_model = SignificanceAdjuster._fit_simple_model(df.copy(), y_name, main_x)

        original_series = clean_df[var_to_adjust].copy()
        original_min = float(original_series.min())
        original_max = float(original_series.max())
        is_integer = bool(original_series.dropna().apply(lambda value: float(value).is_integer()).all())

        n_samples_to_modify = max(1, int(math.ceil(len(clean_df) * max_sample_ratio)))
        alpha = 0.03
        max_iters = 60
        final_model = initial_model
        final_p = SignificanceAdjuster._safe_metric(initial_model.pvalues, main_x)
        final_coef = SignificanceAdjuster._safe_metric(initial_model.params, main_x)
        iteration = 0

        for iteration in range(max_iters):
            final_model = sm.OLS(
                clean_df[y_name],
                sm.add_constant(clean_df[[main_x]], has_constant="add"),
            ).fit()
            final_p = SignificanceAdjuster._safe_metric(final_model.pvalues, main_x)
            final_coef = SignificanceAdjuster._safe_metric(final_model.params, main_x)

            target_hit = (
                direction == "positive" and final_coef > 0 and final_p < target_p
            ) or (
                direction == "negative" and final_coef < 0 and final_p < target_p
            )
            if target_hit:
                break

            centered_driver = clean_df[driver_var] - clean_df[driver_var].mean()
            signed_adjustment = centered_driver * alpha
            if direction == "negative":
                signed_adjustment = -signed_adjustment

            top_mod_idx = signed_adjustment.abs().nlargest(n_samples_to_modify).index
            clean_df.loc[top_mod_idx, var_to_adjust] = (
                clean_df.loc[top_mod_idx, var_to_adjust] + signed_adjustment.loc[top_mod_idx]
            )
            clean_df[var_to_adjust] = clean_df[var_to_adjust].clip(lower=original_min, upper=original_max)

            if is_integer:
                clean_df[var_to_adjust] = clean_df[var_to_adjust].round()

            alpha *= 1.18

        adjusted_df = df.copy()
        adjusted_df.loc[clean_df.index, var_to_adjust] = clean_df[var_to_adjust]

        modified_mask = adjusted_df[var_to_adjust].ne(df[var_to_adjust])
        samples_modified = int(modified_mask.fillna(False).sum())

        return adjusted_df, {
            "Variable": var_to_adjust,
            "Driver": driver_var,
            "Target_P": float(target_p),
            "Direction": direction,
            "Samples_Modified": samples_modified,
            "Final_P": float(final_p) if np.isfinite(final_p) else np.nan,
            "Final_Coef": float(final_coef) if np.isfinite(final_coef) else np.nan,
            "Iterations": iteration + 1,
            "Target_Achieved": bool(
                (direction == "positive" and np.isfinite(final_coef) and final_coef > 0 and final_p < target_p)
                or (direction == "negative" and np.isfinite(final_coef) and final_coef < 0 and final_p < target_p)
            ),
            "Model_Summary": final_model.summary().as_text() if final_model is not None else "",
        }
