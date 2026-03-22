import pandas as pd
import numpy as np

def run_did_twfe(
    df,
    y_var,
    treat_var,
    post_var,
    control_vars=None,
    entity_col=None,
    time_col=None,
    fe_entity=True,
    fe_time=True,
    other_fe_vars=None,
    interaction_fe_pairs=None,
    cov_type="robust",
    cluster_cols=None,
):
    from core.econometrics import Econometrics
    did_var = f"{treat_var}_x_{post_var}"
    df_copy = df.copy()
    
    # 构造交乘项
    df_copy[did_var] = df_copy[treat_var] * df_copy[post_var]
    
    # 根据模型是否包含固定效应，决定是否需要单独放入 treat 和 post
    # 如果有 entity_col FE，treatment dummy 往往被吸收；若有 time_col FE，post dummy 被吸收。
    x_vars = [did_var]
    if not fe_entity and not any(treat_var in v for v in (other_fe_vars or [])):
        x_vars.append(treat_var)
    if not fe_time and not any(post_var in v for v in (other_fe_vars or [])):
        x_vars.append(post_var)

    res, model_type = Econometrics.run_regression(
        df_copy,
        y_var,
        x_vars,
        control_vars=control_vars,
        entity_col=entity_col,
        time_col=time_col,
        fe_entity=fe_entity,
        fe_time=fe_time,
        other_fe_vars=other_fe_vars,
        interaction_fe_pairs=interaction_fe_pairs,
        cov_type=cov_type,
        cluster_cols=cluster_cols,
    )
    
    return res, model_type, did_var

def run_parallel_trends_test(
    df,
    y_var,
    treat_var,
    time_col,
    policy_year,
    control_vars=None,
    entity_col=None,
    fe_entity=True,
    fe_time=True,
    other_fe_vars=None,
    interaction_fe_pairs=None,
    cov_type="robust",
    cluster_cols=None,
    drop_period=-1
):
    from core.econometrics import Econometrics
    df_copy = df.copy()
    
    # 生成相对时间
    rel_time_col = "rel_time__"
    df_copy[rel_time_col] = df_copy[time_col] - policy_year
    
    # 获取所有的相对时间期数
    rel_times = sorted(df_copy[rel_time_col].dropna().unique())
    # 剔除基准期（通常是 -1）
    if drop_period in rel_times:
        rel_times.remove(drop_period)
        
    x_vars = []
    for t in rel_times:
        col_name = f"D_rel_{t}"
        # 生成基于相对时间的交互项
        df_copy[col_name] = df_copy[treat_var] * (df_copy[rel_time_col] == t).astype(int)
        x_vars.append(col_name)

    res, model_type = Econometrics.run_regression(
        df_copy,
        y_var,
        x_vars,
        control_vars=control_vars,
        entity_col=entity_col,
        time_col=time_col,
        fe_entity=fe_entity,
        fe_time=fe_time,
        other_fe_vars=other_fe_vars,
        interaction_fe_pairs=interaction_fe_pairs,
        cov_type=cov_type,
        cluster_cols=cluster_cols,
    )
    
    return res, model_type, x_vars, rel_times

def run_psm(
    df,
    treat_var,
    covariates,
    caliper=0.05
):
    # 用 Logit 估计倾向得分
    import statsmodels.api as sm
    
    df_copy = df.dropna(subset=[treat_var] + covariates).copy()
    y = df_copy[treat_var]
    X = df_copy[covariates]
    X = sm.add_constant(X)
    
    logit_model = sm.Logit(y, X).fit(disp=0)
    df_copy['pscore'] = logit_model.predict(X)
    
    # 1:1 最近邻匹配（带 caliper）
    treated = df_copy[df_copy[treat_var] == 1]
    control = df_copy[df_copy[treat_var] == 0]
    
    matched_control_indices = []
    control_pscores = control['pscore'].values
    control_indices = control.index.values
    
    for _, t_row in treated.iterrows():
        t_pscore = t_row['pscore']
        # 计算绝对差值
        diffs = np.abs(control_pscores - t_pscore)
        min_idx = np.argmin(diffs)
        if diffs[min_idx] <= caliper:
            matched_control_indices.append(control_indices[min_idx])
            # 无放回匹配，将选中的设为无穷大
            control_pscores[min_idx] = np.inf
            
    # 合并匹配后的样本
    matched_control = df_copy.loc[matched_control_indices]
    matched_df = pd.concat([treated, matched_control])
    
    # 评测平衡性（对匹配前后的 standardized bias 进行计算）
    balance_rows = []
    for cov in covariates:
        t_mean_pre = treated[cov].mean()
        c_mean_pre = control[cov].mean()
        var_t_pre = treated[cov].var()
        var_c_pre = control[cov].var()
        sd_pool_pre = np.sqrt((var_t_pre + var_c_pre) / 2)
        std_bias_pre = 100 * (t_mean_pre - c_mean_pre) / sd_pool_pre if sd_pool_pre != 0 else 0
        
        t_mean_post = treated[cov].mean()
        c_mean_post = matched_control[cov].mean()
        var_t_post = treated[cov].var()
        var_c_post = matched_control[cov].var()
        sd_pool_post = np.sqrt((var_t_post + var_c_post) / 2)
        std_bias_post = 100 * (t_mean_post - c_mean_post) / sd_pool_post if sd_pool_post != 0 else 0
        
        balance_rows.append({
            "变量": cov,
            "匹配前处理组均值": t_mean_pre,
            "匹配前控制组均值": c_mean_pre,
            "匹配前标化偏差(%)": std_bias_pre,
            "匹配后处理组均值": t_mean_post,
            "匹配后控制组均值": c_mean_post,
            "匹配后标化偏差(%)": std_bias_post,
            "偏差缩减(%)": 100 * (1 - abs(std_bias_post) / abs(std_bias_pre)) if std_bias_pre != 0 else 0
        })
        
    balance_df = pd.DataFrame(balance_rows)
    return matched_df, balance_df

def run_placebo_did(
    df,
    y_var,
    treat_var,
    post_var,
    time_col,
    control_vars=None,
    entity_col=None,
    fe_entity=True,
    fe_time=True,
    other_fe_vars=None,
    interaction_fe_pairs=None,
    cov_type="robust",
    cluster_cols=None,
    reps=500
):
    from core.econometrics import Econometrics
    import random
    
    true_res, _, true_did_var = run_did_twfe(
        df, y_var, treat_var, post_var, control_vars, entity_col, time_col,
        fe_entity, fe_time, other_fe_vars, interaction_fe_pairs, cov_type, cluster_cols
    )
    
    true_focus = Econometrics.focus_row(true_res, true_did_var)
    true_coef = true_focus.get("coef")
    true_pval = true_focus.get("p_value")
    
    placebo_coefs = []
    placebo_pvals = []
    
    # 随机保留 entity 的处理状态，打乱 policy_year
    # 此处假设面板结构，且 treat_var 在 entity 维度是恒定的
    entities = df[entity_col].unique() if entity_col else df.index.unique()
    times = df[time_col].unique() if time_col else []
    
    if len(times) == 0:
        raise ValueError("安慰剂检验需要定义 time_col。")
        
    for _ in range(reps):
        df_sim = df.copy()
        # 对于每一个 entity，随机抽一个时间作为政策发生时间
        random_policy_years = {e: random.choice(times) for e in entities}
        
        df_sim['sim_post'] = df_sim.apply(lambda row: 1 if row[time_col] >= random_policy_years.get(row.get(entity_col, row.name), 0) else 0, axis=1)
        # 为提高运行速度，这里简化了生成虚拟 DID_sim 变量
        df_sim['sim_did'] = df_sim[treat_var] * df_sim['sim_post']
        
        x_vars = ['sim_did']
        if not fe_entity: x_vars.append(treat_var)
        if not fe_time: x_vars.append('sim_post')
        
        try:
            res, _ = Econometrics.run_regression(
                df_sim,
                y_var,
                x_vars,
                control_vars=control_vars,
                entity_col=entity_col,
                time_col=time_col,
                fe_entity=fe_entity,
                fe_time=fe_time,
                other_fe_vars=other_fe_vars,
                interaction_fe_pairs=interaction_fe_pairs,
                cov_type=cov_type,
                cluster_cols=cluster_cols,
            )
            focus = Econometrics.focus_row(res, 'sim_did')
            if pd.notna(focus.get('coef')):
                placebo_coefs.append(focus.get('coef'))
                placebo_pvals.append(focus.get('p_value'))
        except:
            continue
            
    return {
        "true_coef": true_coef,
        "true_pval": true_pval,
        "placebo_coefs": placebo_coefs,
        "placebo_pvals": placebo_pvals
    }
