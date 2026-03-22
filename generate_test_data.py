import pandas as pd
import numpy as np

np.random.seed(42)

# --- 1. 面板数据 (Panel Data) ---
# 用于测试：基准回归、稳健性、描述统计、调节效应、中介效应等
n_firms = 100
n_years = 10
years = np.arange(2010, 2010 + n_years)

firm_ids = np.repeat(np.arange(1, n_firms + 1), n_years)
year_ids = np.tile(years, n_firms)

# firm fixed effect
firm_fe = np.repeat(np.random.normal(0, 1, n_firms), n_years)
# year fixed effect
year_fe = np.tile(np.random.normal(0, 1, n_years), n_firms)

# Variables
X = np.random.normal(5, 2, n_firms * n_years)
# Moderator
Moderator = np.random.normal(0, 1, n_firms * n_years)
# Mediator
Mediator = 0.5 * X + np.random.normal(0, 1, n_firms * n_years)
# Controls
Control1 = np.random.uniform(10, 20, n_firms * n_years)
Control2 = np.random.poisson(5, n_firms * n_years)
# Instrument (for X)
Instrument = X * 0.4 + np.random.normal(0, 1, n_firms * n_years)

# Error
error = np.random.normal(0, 1, n_firms * n_years)

# Y = FE + 0.3*X - 0.2*Moderator + 0.15*X*Moderator + 0.4*Mediator + 0.1*Control1 + 0.05*Control2 + error
# (Wait, actually making Mediator partially drive Y and X drive Mediator is better for that test)
Y = firm_fe + year_fe + 0.3 * X - 0.2 * Moderator + 0.15 * X * Moderator + 0.4 * Mediator + 0.1 * Control1 + 0.05 * Control2 + error

panel_df = pd.DataFrame({
    'firm_id': firm_ids,
    'year': year_ids,
    'Y': Y,
    'X': X,
    'Moderator': Moderator,
    'Mediator': Mediator,
    'Control1': Control1,
    'Control2': Control2,
    'Instrument': Instrument
})

# Missing value to test drop_na
panel_df.loc[10:15, 'Control1'] = np.nan
panel_df.to_csv("test_data_panel.csv", index=False)


# --- 2. DID 数据 (DID Data) ---
# 用于测试：DID 相关的 基准 TWFE，平行趋势，PSM，以及安慰剂检验
n_cities = 50
n_periods = 12
periods = np.arange(2010, 2010 + n_periods)

city_ids = np.repeat(np.arange(1, n_cities + 1), n_periods)
period_ids = np.tile(periods, n_cities)

# 假设政策在 2016 年实施 (policy_year = 2016)
policy_year = 2016

# 处理组：id % 2 == 0 视为处理组 (Treat = 1)
is_treat = (city_ids % 2 == 0).astype(int)
# 期后：year >= policy_year 视为 post=1
is_post = (period_ids >= policy_year).astype(int)

# covariates (用于 PSM 匹配以及控制变量)
cov_1 = np.random.normal(10, 2, n_cities * n_periods)
cov_2 = np.random.normal(5, 1, n_cities * n_periods)

# 为了让处理组与控制组能在 PSM 里体现差异，让 covariates 在组别上有分化
# 让 Treat=1 的那部分，cov_1 均值稍大
cov_1[is_treat == 1] += 2

# 真正的 DID 效应假设为在政策实施后产生持续效应，且平行趋势满足
# baseline trend for all
baseline_trend = period_ids * 0.1
# city fe
city_fe_dict = {i: np.random.normal(0, 0.5) for i in range(1, n_cities + 1)}
city_fe = np.array([city_fe_dict[c] for c in city_ids])
# period fe
period_fe_dict = {p: np.random.normal(0, 0.5) for p in periods}
period_fe = np.array([period_fe_dict[p] for p in period_ids])

true_did_effect = 1.5 * is_treat * is_post

# 让处理之前 (post=0) 不存在差异 (平行趋势成立)
Y_did = city_fe + period_fe + baseline_trend + 0.2*cov_1 - 0.1*cov_2 + true_did_effect + np.random.normal(0, 0.5, n_cities * n_periods)

did_df = pd.DataFrame({
    'city_id': city_ids,
    'year': period_ids,
    'Treat': is_treat,
    'Post': is_post,
    'Y_did': Y_did,
    'cov_1': cov_1,
    'cov_2': cov_2,
    # 给异质性准备个分类变量
    'Region': ['East' if c % 3 == 0 else ('Mid' if c % 3 == 1 else 'West') for c in city_ids]
})

did_df.to_csv("test_data_did.csv", index=False)
print("Generated test_data_panel.csv and test_data_did.csv successfully.")
