import sys
import os
import pandas as pd
from PyQt5.QtWidgets import QApplication

# 确保能导入 core 和 gui
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from gui.main_window import MainWindow
from core.state_manager import ProjectState

def run_tests():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
        
    print("=== 开始测试 GinEcoAssistant 全部功能流 ===")
    window = MainWindow()
    
    # --- 1. 面板数据测试 ---
    print("\n>>> 加载 test_data_panel.csv")
    df_panel = pd.read_csv("test_data_panel.csv")
    
    # 模拟在上传页面完成配置
    var_config_panel = {
        "Y": ["Y"],
        "X": ["X"],
        "Controls": ["Control1", "Control2"],
        "Group": ["firm_id"],
        "Instruments": ["Instrument"],
        "Moderators": ["Moderator"],
        "Mediators": ["Mediator"]
    }
    
    # 压入初始状态
    state_panel = ProjectState(df=df_panel, vars_config=var_config_panel, description="Test Panel Load")
    window.state_manager.push(state_panel)
    window._refresh_pages()
    
    # 配置回归页面参数 (新版 UI：直接填入 FE)
    window.regression_page.le_fe_input.setText("firm_id")
    window.regression_page._add_fe_item()
    window.regression_page.le_fe_input.setText("year")
    window.regression_page._add_fe_item()
    
    print("-> 执行基准回归...")
    try:
        window.regression_page.run_baseline()
        print("  [Pass] 基准回归与日志写入")
    except Exception as e:
        print(f"  [Fail] 基准回归: {e}")

    print("-> 执行描述统计...")
    try:
        window.desc_stats_page.calculate_stats()
        print("  [Pass] 描述统计、相关矩阵与 VIF")
    except Exception as e:
        print(f"  [Fail] 描述统计: {e}")

    print("-> 执行异质性回归...")
    try:
        window.heterogeneity_page.chk_mechanism.setChecked(True)
        window.heterogeneity_page.combo_group.setCurrentText("firm_id")
        window.heterogeneity_page.run_heterogeneity()
        print("  [Pass] 异质性分组与机制证据生成")
    except Exception as e:
        print(f"  [Fail] 异质性回归: {e}")

    print("-> 执行中介效应 (两步法与 bootstrap)...")
    try:
        window.mediation_page.combo_mediator.setCurrentText("Mediator")
        window.mediation_page.chk_bootstrap.setChecked(True)
        window.mediation_page.spin_bootstrap_reps.setValue(50)  # fast
        window.mediation_page.run_analysis()
        print("  [Pass] 中介效应 (两步法 + bootstrap)")
    except Exception as e:
        print(f"  [Fail] 中介效应: {e}")

    print("-> 执行稳健性组合检验...")
    try:
        # Mock confirmation dialog
        window.robustness_page.run_suite()
        print("  [Pass] 稳健性检验运行 (Threat Mapping)")
    except Exception as e:
        print(f"  [Fail] 稳健性检验: {e}")


    # --- 2. DID 数据测试 ---
    print("\n>>> 加载 test_data_did.csv")
    df_did = pd.read_csv("test_data_did.csv")
    
    # 模拟在上传页面完成配置
    var_config_did = {
        "Y": ["Y_did"],
        "X": ["Treat"],
        "Controls": ["cov_1", "cov_2"],
        "Group": ["Region"],
        "Instruments": [],
        "Moderators": [],
        "Mediators": []
    }
    
    state_did = ProjectState(df=df_did, vars_config=var_config_did, description="Test DID Load")
    window.state_manager.push(state_did)
    window._refresh_pages()
    
    # 获取主规格，配置基准回归 FE
    window._refresh_pages()
    window.regression_page.le_fe_input.setText("city_id")
    window.regression_page._add_fe_item()
    window.regression_page.le_fe_input.setText("year")
    window.regression_page._add_fe_item()
    
    print("-> 初始化 DID 页面参数...")
    window.did_page.combo_treat.setCurrentText("Treat")
    window.did_page.combo_post.setCurrentText("Post")
    window.did_page.combo_time.setCurrentText("year")
    window.did_page.combo_policy_year.setCurrentText("2016")

    print("-> 执行基准 TWFE DID...")
    try:
        window.did_page.run_basic_did()
        print("  [Pass] TWFE DID 回归")
    except Exception as e:
        print(f"  [Fail] TWFE DID: {e}")
        
    print("-> 执行 DID 平行趋势检验...")
    try:
        window.did_page.run_parallel_trends()
        print("  [Pass] 平行趋势检验绘图渲染")
    except Exception as e:
        print(f"  [Fail] 平行趋势检验: {e}")

    print("-> 执行 PSM 倾向得分匹配...")
    try:
        window.did_page.run_psm_matching()
        print("  [Pass] PSM 逻辑运算及平衡性面板打印")
    except Exception as e:
        print(f"  [Fail] PSM匹配: {e}")
        
    print("-> 执行 安慰剂检验 (50次快速版)...")
    try:
        from core.econometrics_did import run_placebo_did
        # Mock 运行以节省时间，实际 run_placebo 是 500 次
        res = run_placebo_did(
            df_did, "Y_did", "Treat", "Post", "year",
            control_vars=["cov_1"], entity_col="city_id",
            fe_entity=True, fe_time=True, reps=50
        )
        print(f"  [Pass] 安慰剂检验完成，真实系数: {res['true_coef']:.4f}")
    except Exception as e:
        print(f"  [Fail] 安慰剂检验: {e}")

    # --- 3. 导出中心测试 ---
    print("\n-> 测试导出中心...")
    try:
        # 这个依赖 file dialog，我们可以直接测试获取逻辑而不实际落盘
        sections = window.export_page._collect_regression_sections()
        manifest_text = "==== 自动生成的表格清单 ====\n\n"
        for idx, sec in enumerate(sections):
            manifest_text += f"{idx+1}. {sec.get('title', 'Unknown Table')}\n"
        if len(sections) > 0:
            print("  [Pass] 成功集结导出表格块 (Table Manifest)")
        
        spec_log = window.state_manager.get_spec_log()
        if len(spec_log) > 0:
            print("  [Pass] 成功获取规格追踪日志 (Spec Log)")
    except Exception as e:
        print(f"  [Fail] 导出测试与规格截取: {e}")

    print("\n=== 全部自动化流测试结束 ===")

if __name__ == "__main__":
    run_tests()
