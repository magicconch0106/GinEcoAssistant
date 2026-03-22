import re

import numpy as np
import pandas as pd


class DataManager:
    @staticmethod
    def load_file(file_path):
        """Loads a file into a DataFrame."""
        try:
            if file_path.endswith(".csv"):
                return pd.read_csv(file_path)
            if file_path.endswith((".xls", ".xlsx")):
                return pd.read_excel(file_path)
            raise ValueError("Unsupported file format. Please use CSV or Excel.")
        except Exception as exc:
            return str(exc)

    @staticmethod
    def merge_datasets(df_list, merge_type="Enterprise", merge_cols=None):
        """
        Merges 2-3 dataframes.
        merge_type: "Enterprise" (id, year), "City" (city, year), or "Custom"
        merge_cols: List of column names if Custom.
        """
        if not df_list:
            return None

        dfs = [df.copy() for df in df_list]

        if merge_type == "Enterprise":
            return DataManager._merge_enterprise(dfs)
        if merge_type == "City":
            return DataManager._merge_city(dfs)
        return DataManager._merge_custom(dfs, merge_cols)

    @staticmethod
    def infer_panel_columns(df):
        entity_col = None
        time_col = None
        for col in df.columns:
            col_lower = str(col).lower()
            if entity_col is None and (
                col_lower == "id"
                or col_lower.endswith("_id")
                or "__match_city__" in col_lower
                or "city" in col_lower
            ):
                entity_col = col
            if time_col is None and (
                col_lower == "year"
                or "year" in col_lower
                or "time" in col_lower
                or "date" in col_lower
            ):
                time_col = col
        return entity_col, time_col

    @staticmethod
    def _merge_enterprise(dfs):
        for df in dfs:
            if "id" in df.columns:
                df["id"] = df["id"].astype(str).str.replace(r"\.0$", "", regex=True)
                df["id"] = df["id"].str.zfill(6)
            else:
                raise ValueError("One dataset is missing the 'id' column required for Enterprise merge.")
            if "year" not in df.columns:
                raise ValueError("One dataset is missing the 'year' column.")

        merged_df = dfs[0]
        for df in dfs[1:]:
            merged_df = pd.merge(merged_df, df, on=["id", "year"], how="outer")
        return merged_df

    @staticmethod
    def _merge_city(dfs):
        def normalize_city(city_name):
            if pd.isna(city_name):
                return ""
            text = str(city_name).strip()
            text = re.sub(r"(市|地区|盟|自治州|特别行政区)$", "", text)
            if text.startswith("张家"):
                return text[:3]
            return text[:2]

        for df in dfs:
            if "city" in df.columns:
                df["__match_city__"] = df["city"].apply(normalize_city)
            else:
                raise ValueError("One dataset is missing the 'city' column required for City merge.")
            if "year" not in df.columns:
                raise ValueError("One dataset is missing the 'year' column.")

        merged_df = dfs[0]
        for df in dfs[1:]:
            merged_df = pd.merge(
                merged_df,
                df,
                on=["__match_city__", "year"],
                how="outer",
                suffixes=("", "_drop"),
            )

        drop_cols = [col for col in merged_df.columns if col.endswith("_drop") or col == "__match_city__"]
        merged_df.drop(columns=drop_cols, inplace=True, errors="ignore")
        return merged_df

    @staticmethod
    def _merge_custom(dfs, merge_cols):
        if not merge_cols:
            raise ValueError("Custom merge requires at least one column to merge on.")

        merged_df = dfs[0]
        for df in dfs[1:]:
            for col in merge_cols:
                if col not in merged_df.columns or col not in df.columns:
                    raise ValueError(f"Column '{col}' not found in all datasets.")
            merged_df = pd.merge(merged_df, df, on=merge_cols, how="outer")
        return merged_df

    @staticmethod
    def create_lag_lead(df, group_col, time_col, var_cols):
        df_sorted = df.sort_values(by=[group_col, time_col]).copy()
        for var in var_cols:
            df_sorted[f"L.{var}"] = df_sorted.groupby(group_col)[var].shift(1)
            df_sorted[f"F.{var}"] = df_sorted.groupby(group_col)[var].shift(-1)
        return df_sorted

    @staticmethod
    def create_shifted_variable(df, group_col, time_col, var_name, periods=1, new_name=None):
        if not group_col or not time_col:
            raise ValueError("生成滞后或超前变量时必须指定个体列和时间列。")
        if var_name not in df.columns:
            raise ValueError(f"变量 {var_name} 不存在，无法生成移位项。")

        df_sorted = df.sort_values(by=[group_col, time_col]).copy()
        if new_name is None:
            prefix = "L" if periods > 0 else "F"
            new_name = f"{prefix}{abs(periods)}_{var_name}"
        df_sorted[new_name] = df_sorted.groupby(group_col)[var_name].shift(periods)
        return df_sorted

    @staticmethod
    def apply_winsorize(df, columns, limits=(0.01, 0.01)):
        from scipy.stats.mstats import winsorize

        df_clean = df.copy()
        for col in columns:
            if col not in df_clean.columns:
                continue
            series = pd.to_numeric(df_clean[col], errors="coerce")
            if series.notna().sum() < 5:
                continue
            if series.nunique(dropna=True) <= 5:
                continue
            df_clean[col] = np.asarray(winsorize(series, limits=limits, nan_policy="omit"))
        return df_clean

    @staticmethod
    def handle_missing(df, method="drop", cols=None):
        if method == "drop":
            if cols:
                return df.dropna(subset=cols)
            return df.dropna()
        if method == "interpolate":
            result = df.copy()
            target_cols = cols or result.select_dtypes(include=["number"]).columns.tolist()
            if target_cols:
                result[target_cols] = result[target_cols].interpolate(
                    method="linear",
                    limit_direction="both",
                )
            return result
        return df
