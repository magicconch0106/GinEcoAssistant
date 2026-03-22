import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

from core.data_manager import DataManager


class Econometrics:
    @staticmethod
    def _dedupe(items):
        seen = []
        for item in items or []:
            if item and item not in seen:
                seen.append(item)
        return seen

    @staticmethod
    def _normalize_cluster_cols(cluster_col=None, cluster_cols=None):
        if cluster_cols is None:
            cluster_cols = []
        if cluster_col:
            cluster_cols = list(cluster_cols) + [cluster_col]
        return Econometrics._dedupe(cluster_cols)

    @staticmethod
    def _valid_numeric_vars(df, variables):
        valid = []
        for var in Econometrics._dedupe(variables):
            if var not in df.columns:
                continue
            series = pd.to_numeric(df[var], errors="coerce")
            if series.notna().sum() > 0:
                valid.append(var)
        return valid

    @staticmethod
    def _prepare_numeric_frame(df, numeric_vars, extra_drop_vars=None):
        work_df = df.copy()
        for var in numeric_vars:
            work_df[var] = pd.to_numeric(work_df[var], errors="coerce")

        drop_vars = Econometrics._dedupe(list(numeric_vars) + list(extra_drop_vars or []))
        work_df = work_df.dropna(subset=drop_vars)
        if work_df.empty:
            raise ValueError("可用于估计的样本为空，请检查变量类型与缺失值情况。")
        return work_df

    @staticmethod
    def _normalize_interaction_fe_pairs(interaction_fe_pairs=None):
        pairs = []
        for pair in interaction_fe_pairs or []:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            left, right = pair
            if not left or not right or left == right:
                continue
            normalized_pair = (left, right)
            reverse_pair = (right, left)
            if normalized_pair not in pairs and reverse_pair not in pairs:
                pairs.append(normalized_pair)
        return pairs

    @staticmethod
    def _build_absorb_frame(
        df,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
    ):
        absorb_data = {}
        effect_labels = []

        if fe_entity and entity_col:
            absorb_data[entity_col] = pd.Categorical(df[entity_col].astype(str))
            effect_labels.append(entity_col)
        if fe_time and time_col:
            absorb_data[time_col] = pd.Categorical(df[time_col].astype(str))
            effect_labels.append(time_col)

        for fe_var in Econometrics._dedupe(other_fe_vars or []):
            if fe_var in absorb_data or fe_var not in df.columns:
                continue
            absorb_data[fe_var] = pd.Categorical(df[fe_var].astype(str))
            effect_labels.append(fe_var)

        for left, right in Econometrics._normalize_interaction_fe_pairs(interaction_fe_pairs):
            if left not in df.columns or right not in df.columns:
                continue
            effect_name = f"{left}×{right}"
            absorb_key = f"__fe__{left}__X__{right}"
            absorb_data[absorb_key] = pd.Categorical(df[left].astype(str) + "__X__" + df[right].astype(str))
            effect_labels.append(effect_name)

        if not absorb_data:
            return pd.DataFrame(index=df.index), []
        return pd.DataFrame(absorb_data, index=df.index), effect_labels

    @staticmethod
    def _collect_fe_source_vars(
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
    ):
        source_vars = []
        if fe_entity and entity_col:
            source_vars.append(entity_col)
        if fe_time and time_col:
            source_vars.append(time_col)
        source_vars.extend(Econometrics._dedupe(other_fe_vars or []))
        for left, right in Econometrics._normalize_interaction_fe_pairs(interaction_fe_pairs):
            source_vars.extend([left, right])
        return Econometrics._dedupe(source_vars)

    @staticmethod
    def _residualize_with_absorb(df, y_var, exog_vars, absorb_df):
        from linearmodels.iv.absorbing import AbsorbingLS

        exog_frame = df[exog_vars].copy() if exog_vars else pd.DataFrame(index=df.index)
        absorb_model = AbsorbingLS(
            df[y_var],
            exog_frame if not exog_frame.empty else None,
            absorb=absorb_df,
            drop_absorbed=True,
        )
        absorb_model.fit(cov_type="unadjusted")
        absorbed_y = absorb_model.absorbed_dependent.iloc[:, 0]
        absorbed_exog = absorb_model.absorbed_exog.copy()
        if absorbed_exog.empty:
            absorbed_exog = pd.DataFrame(index=df.index)
        return absorbed_y, absorbed_exog

    @staticmethod
    def _fit_stats(result):
        stats_dict = {
            "nobs": float(getattr(result, "nobs", np.nan)),
            "rsquared": np.nan,
            "adj_rsquared": np.nan,
        }

        rsquared = getattr(result, "rsquared", np.nan)
        try:
            stats_dict["rsquared"] = float(rsquared)
        except (TypeError, ValueError):
            stats_dict["rsquared"] = np.nan

        adj_rsquared = getattr(result, "rsquared_adj", np.nan)
        try:
            stats_dict["adj_rsquared"] = float(adj_rsquared)
        except (TypeError, ValueError):
            stats_dict["adj_rsquared"] = np.nan

        return stats_dict

    @staticmethod
    def _emit_progress(progress_callback, progress, message):
        if progress_callback is None:
            return
        try:
            progress_callback(int(progress), str(message))
        except Exception:
            pass

    @staticmethod
    def _control_search_score(result):
        fit_stats = Econometrics._fit_stats(result)
        adj_r2 = fit_stats.get("adj_rsquared", np.nan)
        r2 = fit_stats.get("rsquared", np.nan)
        if pd.notna(adj_r2) and np.isfinite(adj_r2):
            return float(adj_r2), "Adjusted R2"
        if pd.notna(r2) and np.isfinite(r2):
            return float(r2), "R2"
        return float("-inf"), "R2"

    @staticmethod
    def pvalue_to_stars(p_value):
        if pd.isna(p_value):
            return ""
        if p_value < 0.01:
            return "***"
        if p_value < 0.05:
            return "**"
        if p_value < 0.1:
            return "*"
        return ""

    @staticmethod
    def result_to_dataframe(result):
        params = pd.Series(getattr(result, "params", pd.Series(dtype=float)))
        if params.empty:
            return pd.DataFrame()

        std_errors = getattr(result, "std_errors", getattr(result, "bse", None))
        t_stats = getattr(result, "tstats", getattr(result, "tvalues", None))
        p_values = getattr(result, "pvalues", None)
        conf_int = result.conf_int() if hasattr(result, "conf_int") else None

        table = pd.DataFrame({"coef": params})
        if std_errors is not None:
            table["std_err"] = pd.Series(std_errors)
        if t_stats is not None:
            table["t_stat"] = pd.Series(t_stats)
        if p_values is not None:
            table["p_value"] = pd.Series(p_values)
        if conf_int is not None and not conf_int.empty:
            table["ci_low"] = conf_int.iloc[:, 0]
            table["ci_high"] = conf_int.iloc[:, 1]
        if "p_value" in table.columns:
            table["stars"] = table["p_value"].apply(Econometrics.pvalue_to_stars)
        return table

    @staticmethod
    def focus_row(result, var_name):
        table = Econometrics.result_to_dataframe(result)
        if table.empty or var_name not in table.index:
            return {}
        row = table.loc[var_name].to_dict()
        row["variable"] = var_name
        return row

    @staticmethod
    def descriptive_statistics(df, variables):
        valid_vars = Econometrics._valid_numeric_vars(df, variables)
        if not valid_vars:
            return pd.DataFrame()

        desc = df[valid_vars].apply(pd.to_numeric, errors="coerce").describe().T
        return desc[["count", "mean", "std", "min", "max"]]

    @staticmethod
    def correlation_matrix_with_stars(df, variables):
        valid_vars = Econometrics._valid_numeric_vars(df, variables)
        if not valid_vars:
            return pd.DataFrame()

        numeric_df = df[valid_vars].apply(pd.to_numeric, errors="coerce")
        result = pd.DataFrame(index=valid_vars, columns=valid_vars, dtype=str)

        for i, var_i in enumerate(valid_vars):
            for j, var_j in enumerate(valid_vars):
                if i == j:
                    result.iat[i, j] = "1.000"
                    continue

                col1 = numeric_df[var_i].dropna()
                col2 = numeric_df[var_j].dropna()
                common_idx = col1.index.intersection(col2.index)
                if len(common_idx) < 3:
                    value = "N/A"
                else:
                    corr, p_value = stats.pearsonr(col1[common_idx], col2[common_idx])
                    value = f"{corr:.3f}{Econometrics.pvalue_to_stars(p_value)}"
                result.iat[i, j] = value

        return result

    @staticmethod
    def calculate_vif(df, variables):
        valid_vars = Econometrics._valid_numeric_vars(df, variables)
        if len(valid_vars) < 2:
            return {"Error": "计算 VIF 至少需要 2 个数值型变量。"}

        numeric_df = df[valid_vars].apply(pd.to_numeric, errors="coerce").dropna()
        if numeric_df.empty or len(numeric_df) <= len(valid_vars):
            return {"Error": "样本量不足，无法稳定计算 VIF。"}

        x_data = add_constant(numeric_df, has_constant="add")
        vif_data = {}
        for i in range(1, len(x_data.columns)):
            col_name = x_data.columns[i]
            try:
                vif_data[col_name] = float(variance_inflation_factor(x_data.values, i))
            except Exception:
                vif_data[col_name] = float("inf")
        return vif_data

    @staticmethod
    def hausman_test(b_re, b_fe, cov_re, cov_fe):
        b_diff = b_fe - b_re
        cov_diff = cov_fe - cov_re

        try:
            inv_cov_diff = np.linalg.inv(cov_diff)
        except np.linalg.LinAlgError:
            inv_cov_diff = np.linalg.pinv(cov_diff)

        h_stat = b_diff.T @ inv_cov_diff @ b_diff
        df_deg = b_fe.shape[0]
        p_value = stats.chi2.sf(h_stat, df_deg)
        return h_stat, p_value

    @staticmethod
    def dummy_heckman_message():
        return "Heckman 两步法需要同时配置选择方程与结果方程，建议后续单独实现。"

    @staticmethod
    def _prepare_cluster_groups(df, cluster_cols):
        if not cluster_cols:
            raise ValueError("聚类稳健标准误需要至少 1 个聚类维度。")
        if len(cluster_cols) > 2:
            raise ValueError("当前最多支持二维聚类。")
        missing = [col for col in cluster_cols if col not in df.columns]
        if missing:
            raise ValueError(f"聚类变量不存在: {', '.join(missing)}")

        cluster_frame = df[cluster_cols].copy()
        for col in cluster_frame.columns:
            series = cluster_frame[col]
            if pd.api.types.is_numeric_dtype(series):
                continue
            # IV clustered covariance requires numeric cluster identifiers.
            cluster_frame[col] = pd.factorize(series.astype(str), sort=False)[0]
        if len(cluster_cols) == 1:
            return cluster_frame.iloc[:, 0]
        return cluster_frame

    @staticmethod
    def _panel_fit_with_clusters(model, sorted_df, panel_index, entity_col, time_col, cluster_cols):
        cluster_cols = Econometrics._dedupe(cluster_cols)
        if cluster_cols == [entity_col]:
            return model.fit(cov_type="clustered", cluster_entity=True)
        if cluster_cols == [time_col]:
            return model.fit(cov_type="clustered", cluster_time=True)
        if set(cluster_cols) == {entity_col, time_col}:
            return model.fit(cov_type="clustered", cluster_entity=True, cluster_time=True)

        clusters = sorted_df[cluster_cols].copy()
        clusters.index = panel_index
        return model.fit(cov_type="clustered", clusters=clusters)

    @staticmethod
    def run_regression(
        df,
        y_var,
        x_vars,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="unadjusted",
        cluster_col=None,
        cluster_cols=None,
        control_vars=None,
    ):
        import statsmodels.api as sm
        from linearmodels.iv.absorbing import AbsorbingLS

        x_vars = Econometrics._dedupe(x_vars)
        control_vars = Econometrics._dedupe(control_vars or [])
        regressors = Econometrics._dedupe(x_vars + control_vars)
        cluster_cols = Econometrics._normalize_cluster_cols(cluster_col=cluster_col, cluster_cols=cluster_cols)
        other_fe_vars = Econometrics._dedupe(other_fe_vars or [])
        interaction_fe_pairs = Econometrics._normalize_interaction_fe_pairs(interaction_fe_pairs)

        if not y_var or not x_vars:
            raise ValueError("请至少指定 1 个因变量和 1 个核心解释变量。")
        if not regressors:
            raise ValueError("当前没有可用于回归的解释变量。")

        numeric_vars = [y_var] + regressors
        extra_drop_vars = list(cluster_cols)
        if fe_entity and not entity_col:
            raise ValueError("启用个体固定效应前需要识别个体列。")
        if fe_time and not time_col:
            raise ValueError("启用时间固定效应前需要识别时间列。")
        extra_drop_vars.extend(
            Econometrics._collect_fe_source_vars(
                entity_col=entity_col,
                time_col=time_col,
                fe_entity=fe_entity,
                fe_time=fe_time,
                other_fe_vars=other_fe_vars,
                interaction_fe_pairs=interaction_fe_pairs,
            )
        )

        clean_df = Econometrics._prepare_numeric_frame(df, numeric_vars, extra_drop_vars=extra_drop_vars)

        absorb_df, _ = Econometrics._build_absorb_frame(
            clean_df,
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
        )

        if not absorb_df.empty:
            x_data = add_constant(clean_df[regressors], has_constant="add")
            model = AbsorbingLS(
                clean_df[y_var],
                x_data,
                absorb=absorb_df,
                drop_absorbed=True,
            )

            if cov_type == "robust":
                result = model.fit(cov_type="robust")
            elif cov_type == "clustered":
                groups = Econometrics._prepare_cluster_groups(clean_df, cluster_cols)
                result = model.fit(cov_type="clustered", clusters=groups)
            else:
                result = model.fit(cov_type="unadjusted")
            return result, "AbsorbingLS"

        y_data = clean_df[y_var]
        x_data = add_constant(clean_df[regressors], has_constant="add")
        model = sm.OLS(y_data, x_data)

        if cov_type == "robust":
            result = model.fit(cov_type="HC1")
        elif cov_type == "clustered":
            groups = Econometrics._prepare_cluster_groups(clean_df, cluster_cols)
            result = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
        else:
            result = model.fit()

        return result, "OLS"

    @staticmethod
    def search_optimal_controls(
        df,
        y_var,
        x_var,
        candidate_controls,
        max_controls,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="robust",
        cluster_cols=None,
    ):
        candidate_controls = [
            control
            for control in Econometrics._dedupe(candidate_controls or [])
            if control in df.columns and control not in [y_var, x_var]
        ]
        if not candidate_controls:
            raise ValueError("当前没有可用于搜寻的控制变量。")

        max_controls = max(1, min(int(max_controls), len(candidate_controls)))
        selected_controls = []
        best_overall_controls = []
        best_overall_score = float("-inf")
        score_name = "R2"
        history_rows = []

        for step in range(1, max_controls + 1):
            best_step = None
            remaining_controls = [control for control in candidate_controls if control not in selected_controls]
            for control in remaining_controls:
                trial_controls = selected_controls + [control]
                try:
                    result, model_type = Econometrics.run_regression(
                        df,
                        y_var,
                        [x_var],
                        entity_col=entity_col,
                        time_col=time_col,
                        fe_entity=fe_entity,
                        fe_time=fe_time,
                        other_fe_vars=other_fe_vars,
                        interaction_fe_pairs=interaction_fe_pairs,
                        cov_type=cov_type,
                        cluster_cols=cluster_cols,
                        control_vars=trial_controls,
                    )
                    score, current_score_name = Econometrics._control_search_score(result)
                    focus = Econometrics.focus_row(result, x_var)
                    candidate = {
                        "step": step,
                        "added_control": control,
                        "controls": trial_controls,
                        "score": score,
                        "score_name": current_score_name,
                        "coef": focus.get("coef", np.nan),
                        "p_value": focus.get("p_value", np.nan),
                        "nobs": Econometrics._fit_stats(result).get("nobs", np.nan),
                        "model_type": model_type,
                    }
                except Exception:
                    continue

                if best_step is None or candidate["score"] > best_step["score"]:
                    best_step = candidate

            if best_step is None:
                break

            selected_controls = best_step["controls"]
            score_name = best_step["score_name"]
            history_rows.append(
                {
                    "Step": best_step["step"],
                    "AddedControl": best_step["added_control"],
                    "SelectedControls": ", ".join(best_step["controls"]),
                    "Score": best_step["score"],
                    "Coef_X": best_step["coef"],
                    "PValue_X": best_step["p_value"],
                    "N": best_step["nobs"],
                    "Model": best_step["model_type"],
                }
            )

            if best_step["score"] > best_overall_score:
                best_overall_score = best_step["score"]
                best_overall_controls = list(best_step["controls"])

        if not best_overall_controls:
            raise ValueError("控制变量搜寻未能找到可估计的候选规格。")

        return {
            "selected_controls": best_overall_controls,
            "history": pd.DataFrame(history_rows),
            "best_score": best_overall_score,
            "score_name": score_name,
        }

    @staticmethod
    def run_iv_regression(
        df,
        y_var,
        endog_vars,
        instrument_vars,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="robust",
        cluster_col=None,
        cluster_cols=None,
        control_vars=None,
    ):
        from linearmodels.iv import IV2SLS

        endog_vars = Econometrics._dedupe(endog_vars)
        instrument_vars = Econometrics._dedupe(instrument_vars)
        control_vars = Econometrics._dedupe(control_vars or [])
        cluster_cols = Econometrics._normalize_cluster_cols(cluster_col=cluster_col, cluster_cols=cluster_cols)
        other_fe_vars = Econometrics._dedupe(other_fe_vars or [])
        interaction_fe_pairs = Econometrics._normalize_interaction_fe_pairs(interaction_fe_pairs)

        if not endog_vars:
            raise ValueError("IV-2SLS 至少需要 1 个内生解释变量。")
        if len(instrument_vars) < len(endog_vars):
            raise ValueError("工具变量数量不足，无法识别 2SLS 模型。")
        if len(cluster_cols) > 2:
            raise ValueError("当前最多支持二维聚类。")

        numeric_vars = [y_var] + endog_vars + control_vars + instrument_vars
        extra_drop_vars = list(cluster_cols)
        extra_drop_vars.extend(
            Econometrics._collect_fe_source_vars(
                entity_col=entity_col,
                time_col=time_col,
                fe_entity=fe_entity,
                fe_time=fe_time,
                other_fe_vars=other_fe_vars,
                interaction_fe_pairs=interaction_fe_pairs,
            )
        )

        clean_df = Econometrics._prepare_numeric_frame(df, numeric_vars, extra_drop_vars=extra_drop_vars)
        absorb_df, _ = Econometrics._build_absorb_frame(
            clean_df,
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
        )

        if not absorb_df.empty:
            residualized_y, residualized_vars = Econometrics._residualize_with_absorb(
                clean_df,
                y_var,
                Econometrics._dedupe(control_vars + endog_vars + instrument_vars),
                absorb_df,
            )
            exog = residualized_vars[control_vars] if control_vars else None
            endog = residualized_vars[endog_vars]
            instruments = residualized_vars[instrument_vars]
        else:
            exog_parts = [pd.DataFrame({"const": 1.0}, index=clean_df.index)]
            if control_vars:
                exog_parts.append(clean_df[control_vars])
            exog = pd.concat(exog_parts, axis=1)
            residualized_y = clean_df[y_var]
            endog = clean_df[endog_vars]
            instruments = clean_df[instrument_vars]

        model = IV2SLS(
            residualized_y,
            exog,
            endog,
            instruments,
        )

        if cov_type == "clustered":
            clusters = Econometrics._prepare_cluster_groups(clean_df, cluster_cols)
            result = model.fit(cov_type="clustered", clusters=clusters)
        elif cov_type == "unadjusted":
            result = model.fit(cov_type="unadjusted")
        else:
            result = model.fit(cov_type="robust")

        return result, "IV-2SLS"

    @staticmethod
    def _test_to_dict(test_result):
        stat = getattr(test_result, "stat", np.nan)
        pval = getattr(test_result, "pval", np.nan)
        valid = pd.notna(stat) and np.isfinite(stat)
        return {
            "valid": bool(valid),
            "stat": float(stat) if valid else np.nan,
            "p_value": float(pval) if pd.notna(pval) and np.isfinite(pval) else np.nan,
            "df": getattr(test_result, "df", None),
            "df_denom": getattr(test_result, "df_denom", None),
            "null": getattr(test_result, "null", ""),
            "summary": str(test_result),
        }

    @staticmethod
    def run_endogeneity_analysis(
        df,
        y_var,
        x_var,
        control_vars=None,
        instrument_vars=None,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="robust",
        cluster_col=None,
        cluster_cols=None,
    ):
        working_df = df.copy()
        control_vars = Econometrics._dedupe(control_vars or [])
        cluster_cols = Econometrics._normalize_cluster_cols(cluster_col=cluster_col, cluster_cols=cluster_cols)
        chosen_instruments = [
            var for var in Econometrics._dedupe(instrument_vars or []) if var in working_df.columns and var != x_var
        ]
        generated_instrument = None

        if not chosen_instruments:
            if not entity_col or not time_col:
                raise ValueError("未指定工具变量时，需要面板个体列和时间列以生成 X 的一期滞后项。")
            generated_instrument = f"L1_{x_var}"
            working_df = DataManager.create_shifted_variable(
                working_df,
                entity_col,
                time_col,
                x_var,
                periods=1,
                new_name=generated_instrument,
            )
            chosen_instruments = [generated_instrument]

        baseline_result, baseline_model_type = Econometrics.run_regression(
            working_df,
            y_var,
            [x_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type=cov_type,
            cluster_cols=cluster_cols,
            control_vars=control_vars,
        )

        iv_result, iv_model_type = Econometrics.run_iv_regression(
            working_df,
            y_var,
            [x_var],
            chosen_instruments,
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type=cov_type,
            cluster_cols=cluster_cols,
            control_vars=control_vars,
        )

        diagnostics = {
            "wu_hausman": Econometrics._test_to_dict(iv_result.wu_hausman()),
            "durbin": Econometrics._test_to_dict(iv_result.durbin()),
            "sargan": Econometrics._test_to_dict(iv_result.sargan),
            "basmann": Econometrics._test_to_dict(iv_result.basmann),
            "first_stage": iv_result.first_stage.diagnostics.copy(),
        }

        return {
            "data": working_df,
            "baseline_result": baseline_result,
            "baseline_model_type": baseline_model_type,
            "iv_result": iv_result,
            "iv_model_type": iv_model_type,
            "instruments": chosen_instruments,
            "generated_instrument": generated_instrument,
            "baseline_focus": Econometrics.focus_row(baseline_result, x_var),
            "iv_focus": Econometrics.focus_row(iv_result, x_var),
            "baseline_stats": Econometrics._fit_stats(baseline_result),
            "iv_stats": Econometrics._fit_stats(iv_result),
            "diagnostics": diagnostics,
        }

    @staticmethod
    def run_robustness_suite(
        df,
        y_var,
        x_var,
        control_vars=None,
        replace_y_vars=None,
        replace_x_vars=None,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="robust",
        cluster_col=None,
        cluster_cols=None,
    ):
        control_vars = Econometrics._dedupe(control_vars or [])
        replace_y_vars = Econometrics._dedupe(replace_y_vars or [])
        replace_x_vars = Econometrics._dedupe(replace_x_vars or [])
        cluster_cols = Econometrics._normalize_cluster_cols(cluster_col=cluster_col, cluster_cols=cluster_cols)

        rows = []
        logs = []

        def estimate_spec(label, spec_df, dep_var, core_var, note):
            try:
                result, model_type = Econometrics.run_regression(
                    spec_df,
                    dep_var,
                    [core_var],
                    entity_col=entity_col,
                    time_col=time_col,
                    fe_entity=fe_entity,
                    fe_time=fe_time,
                    other_fe_vars=other_fe_vars,
                    interaction_fe_pairs=interaction_fe_pairs,
                    cov_type=cov_type,
                    cluster_cols=cluster_cols,
                    control_vars=control_vars,
                )
                focus = Econometrics.focus_row(result, core_var)
                fit_stats = Econometrics._fit_stats(result)
                rows.append(
                    {
                        "Specification": label,
                        "Dependent": dep_var,
                        "Core_X": core_var,
                        "Coef": focus.get("coef", np.nan),
                        "StdErr": focus.get("std_err", np.nan),
                        "PValue": focus.get("p_value", np.nan),
                        "Stars": focus.get("stars", ""),
                        "N": fit_stats.get("nobs", np.nan),
                        "R2": fit_stats.get("rsquared", np.nan),
                        "Model": model_type,
                        "Status": "ok",
                        "Notes": note,
                    }
                )
                logs.append(
                    f"[{label}] coef={focus.get('coef', np.nan):.4f}, "
                    f"p={focus.get('p_value', np.nan):.4f}, "
                    f"N={fit_stats.get('nobs', np.nan):.0f}, note={note}"
                )
            except Exception as exc:
                rows.append(
                    {
                        "Specification": label,
                        "Dependent": dep_var,
                        "Core_X": core_var,
                        "Coef": np.nan,
                        "StdErr": np.nan,
                        "PValue": np.nan,
                        "Stars": "",
                        "N": np.nan,
                        "R2": np.nan,
                        "Model": "",
                        "Status": "failed",
                        "Notes": str(exc),
                    }
                )
                logs.append(f"[{label}] failed: {exc}")

        estimate_spec("Baseline", df, y_var, x_var, "基准规格")

        winsor_cols = Econometrics._dedupe([y_var, x_var] + control_vars)
        winsor_df = DataManager.apply_winsorize(df, winsor_cols, limits=(0.02, 0.02))
        estimate_spec("Winsorized 2%", winsor_df, y_var, x_var, "对 Y/X/Controls 的连续变量做上下 2% 缩尾")

        if time_col and time_col in df.columns:
            time_series = df[time_col]
            numeric_years = pd.to_numeric(time_series, errors="coerce")
            if numeric_years.notna().any():
                exclude_mask = numeric_years.isin([2020, 2021, 2022])
            else:
                exclude_mask = time_series.astype(str).str[:4].isin(["2020", "2021", "2022"])
            trimmed_df = df[~exclude_mask].copy()
            if len(trimmed_df) >= max(10, int(len(df) * 0.3)):
                estimate_spec("Exclude 2020-2022", trimmed_df, y_var, x_var, "剔除 2020-2022 年样本")

        if entity_col and entity_col in df.columns and df[entity_col].nunique(dropna=True) >= 5:
            sampled_entities = df[entity_col].dropna().drop_duplicates().sample(frac=0.8, random_state=42)
            subsample_df = df[df[entity_col].isin(sampled_entities)].copy()
            note = "按个体抽取 80% 子样本"
        else:
            subsample_df = df.sample(frac=0.8, random_state=42).copy()
            note = "随机抽取 80% 观测值"
        estimate_spec("80% Subsample", subsample_df, y_var, x_var, note)

        alt_y = next((var for var in replace_y_vars if var in df.columns and var != y_var), None)
        if alt_y:
            estimate_spec("Alternative Y", df, alt_y, x_var, f"替换被解释变量为 {alt_y}")

        alt_x = next((var for var in replace_x_vars if var in df.columns and var != x_var), None)
        if alt_x:
            estimate_spec("Alternative X", df, y_var, alt_x, f"替换核心解释变量为 {alt_x}")

        if entity_col and time_col:
            lagged_df = DataManager.create_shifted_variable(
                df,
                entity_col,
                time_col,
                x_var,
                periods=1,
                new_name=f"L1_{x_var}",
            )
            estimate_spec("Lagged X", lagged_df, y_var, f"L1_{x_var}", f"使用 {x_var} 的一期滞后项")

            lead_df = DataManager.create_shifted_variable(
                df,
                entity_col,
                time_col,
                x_var,
                periods=-1,
                new_name=f"F1_{x_var}",
            )
            estimate_spec("Lead X Placebo", lead_df, y_var, f"F1_{x_var}", f"使用 {x_var} 的一期超前项做安慰剂检验")

        return pd.DataFrame(rows), "\n".join(logs)

    @staticmethod
    def _draw_bootstrap_sample(df, cluster_col=None, rng=None):
        rng = rng or np.random.default_rng()
        if cluster_col and cluster_col in df.columns:
            clusters = pd.Index(df[cluster_col].dropna().unique())
            if clusters.empty:
                raise ValueError("聚类 bootstrap 未找到有效的聚类单元。")
            sampled_clusters = rng.choice(clusters.to_numpy(), size=len(clusters), replace=True)
            sampled_parts = []
            for draw_id, cluster_value in enumerate(sampled_clusters):
                part = df[df[cluster_col] == cluster_value].copy()
                part[cluster_col] = f"boot_{draw_id}_{cluster_value}"
                sampled_parts.append(part)
            return pd.concat(sampled_parts, ignore_index=True)

        sample_idx = rng.choice(df.index.to_numpy(), size=len(df), replace=True)
        return df.loc[sample_idx].reset_index(drop=True)

    @staticmethod
    def bootstrap_mediation_effect(
        df,
        y_var,
        x_var,
        mediator_var,
        control_vars=None,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        bootstrap_reps=1000,
        ci_level=0.95,
        bootstrap_cluster_col=None,
        random_state=42,
        progress_callback=None,
    ):
        control_vars = Econometrics._dedupe(control_vars or [])
        working_df = df.copy()
        rng = np.random.default_rng(random_state)
        indirect_effects = []
        failures = 0
        max_attempts = max(bootstrap_reps * 3, 200)
        report_every = max(1, bootstrap_reps // 50)

        base_a_result, _ = Econometrics.run_regression(
            working_df,
            mediator_var,
            [x_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type="unadjusted",
            control_vars=control_vars,
        )
        base_b_result, _ = Econometrics.run_regression(
            working_df,
            y_var,
            [x_var, mediator_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type="unadjusted",
            control_vars=control_vars,
        )
        observed_indirect = float(base_a_result.params.get(x_var, np.nan) * base_b_result.params.get(mediator_var, np.nan))

        attempts = 0
        while len(indirect_effects) < bootstrap_reps and attempts < max_attempts:
            attempts += 1
            sample_df = Econometrics._draw_bootstrap_sample(
                working_df,
                cluster_col=bootstrap_cluster_col,
                rng=rng,
            )
            try:
                a_result, _ = Econometrics.run_regression(
                    sample_df,
                    mediator_var,
                    [x_var],
                    entity_col=entity_col,
                    time_col=time_col,
                    fe_entity=fe_entity,
                    fe_time=fe_time,
                    other_fe_vars=other_fe_vars,
                    interaction_fe_pairs=interaction_fe_pairs,
                    cov_type="unadjusted",
                    control_vars=control_vars,
                )
                b_result, _ = Econometrics.run_regression(
                    sample_df,
                    y_var,
                    [x_var, mediator_var],
                    entity_col=entity_col,
                    time_col=time_col,
                    fe_entity=fe_entity,
                    fe_time=fe_time,
                    other_fe_vars=other_fe_vars,
                    interaction_fe_pairs=interaction_fe_pairs,
                    cov_type="unadjusted",
                    control_vars=control_vars,
                )
                indirect_value = float(a_result.params.get(x_var, np.nan) * b_result.params.get(mediator_var, np.nan))
                if np.isfinite(indirect_value):
                    indirect_effects.append(indirect_value)
                else:
                    failures += 1
            except Exception:
                failures += 1

            should_report = (
                attempts == 1
                or len(indirect_effects) == bootstrap_reps
                or attempts == max_attempts
                or attempts % report_every == 0
            )
            if should_report:
                progress = int(min(100, round(len(indirect_effects) / max(bootstrap_reps, 1) * 100)))
                message = (
                    f"Bootstrap 抽样中：成功 {len(indirect_effects)}/{bootstrap_reps}，"
                    f"尝试 {attempts}/{max_attempts}，失败 {failures}"
                )
                Econometrics._emit_progress(progress_callback, progress, message)

        if len(indirect_effects) < max(50, int(bootstrap_reps * 0.5)):
            raise ValueError("Bootstrap 成功抽样次数不足，无法稳定估计中介效应。")

        effects = np.asarray(indirect_effects, dtype=float)
        alpha = 1 - ci_level
        ci_low, ci_high = np.quantile(effects, [alpha / 2, 1 - alpha / 2])
        p_lower = np.mean(effects <= 0)
        p_upper = np.mean(effects >= 0)
        p_value = float(min(1.0, 2 * min(p_lower, p_upper)))

        return {
            "observed_indirect": observed_indirect,
            "bootstrap_mean": float(np.mean(effects)),
            "bootstrap_std": float(np.std(effects, ddof=1)) if len(effects) > 1 else 0.0,
            "ci_low": float(ci_low),
            "ci_high": float(ci_high),
            "ci_level": float(ci_level),
            "p_value": p_value,
            "reps_requested": int(bootstrap_reps),
            "reps_used": int(len(effects)),
            "failures": int(failures),
            "bootstrap_cluster_col": bootstrap_cluster_col,
            "indirect_significant": bool(ci_low > 0 or ci_high < 0),
        }

    @staticmethod
    def run_mediation_analysis(
        df,
        y_var,
        x_var,
        mediator_var,
        control_vars=None,
        entity_col=None,
        time_col=None,
        fe_entity=False,
        fe_time=False,
        other_fe_vars=None,
        interaction_fe_pairs=None,
        cov_type="robust",
        cluster_col=None,
        cluster_cols=None,
        method="three_step",
        bootstrap=False,
        bootstrap_reps=1000,
        ci_level=0.95,
        random_state=42,
        progress_callback=None,
    ):
        control_vars = Econometrics._dedupe(control_vars or [])
        cluster_cols = Econometrics._normalize_cluster_cols(cluster_col=cluster_col, cluster_cols=cluster_cols)

        Econometrics._emit_progress(progress_callback, 5, "正在估计总效应模型...")

        total_result, total_model_type = Econometrics.run_regression(
            df,
            y_var,
            [x_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type=cov_type,
            cluster_cols=cluster_cols,
            control_vars=control_vars,
        )
        Econometrics._emit_progress(progress_callback, 20, "正在估计中介路径...")
        mediator_result, mediator_model_type = Econometrics.run_regression(
            df,
            mediator_var,
            [x_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type=cov_type,
            cluster_cols=cluster_cols,
            control_vars=control_vars,
        )
        Econometrics._emit_progress(progress_callback, 35, "正在估计联合方程...")
        joint_result, joint_model_type = Econometrics.run_regression(
            df,
            y_var,
            [x_var, mediator_var],
            entity_col=entity_col,
            time_col=time_col,
            fe_entity=fe_entity,
            fe_time=fe_time,
            other_fe_vars=other_fe_vars,
            interaction_fe_pairs=interaction_fe_pairs,
            cov_type=cov_type,
            cluster_cols=cluster_cols,
            control_vars=control_vars,
        )

        a_coef = float(mediator_result.params.get(x_var, np.nan))
        b_coef = float(joint_result.params.get(mediator_var, np.nan))
        direct_coef = float(joint_result.params.get(x_var, np.nan))
        total_coef = float(total_result.params.get(x_var, np.nan))
        indirect_coef = float(a_coef * b_coef)

        bootstrap_result = None
        if bootstrap:
            bootstrap_cluster_col = entity_col if entity_col else (cluster_cols[0] if cluster_cols else None)
            Econometrics._emit_progress(progress_callback, 45, "正在准备 bootstrap 抽样...")

            def _bootstrap_progress(progress, message):
                scaled_progress = 45 + int(progress * 0.5)
                Econometrics._emit_progress(progress_callback, min(scaled_progress, 95), message)

            bootstrap_result = Econometrics.bootstrap_mediation_effect(
                df,
                y_var,
                x_var,
                mediator_var,
                control_vars=control_vars,
                entity_col=entity_col,
                time_col=time_col,
                fe_entity=fe_entity,
                fe_time=fe_time,
                other_fe_vars=other_fe_vars,
                interaction_fe_pairs=interaction_fe_pairs,
                bootstrap_reps=bootstrap_reps,
                ci_level=ci_level,
                bootstrap_cluster_col=bootstrap_cluster_col,
                random_state=random_state,
                progress_callback=_bootstrap_progress,
            )

        Econometrics._emit_progress(progress_callback, 100, "中介效应检验完成。")

        return {
            "method": method,
            "total_result": total_result,
            "total_model_type": total_model_type,
            "mediator_result": mediator_result,
            "mediator_model_type": mediator_model_type,
            "joint_result": joint_result,
            "joint_model_type": joint_model_type,
            "effects": {
                "a_path": a_coef,
                "b_path": b_coef,
                "direct_effect": direct_coef,
                "total_effect": total_coef,
                "indirect_effect": indirect_coef,
            },
            "bootstrap": bootstrap_result,
        }
