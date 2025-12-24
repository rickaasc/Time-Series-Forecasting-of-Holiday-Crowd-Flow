import pandas as pd
import os
from datetime import datetime

def log_experiment(model_name, params, metrics_dict, note=""):
    """
    记录实验结果到 CSV 文件 (终极防爆版：自动清洗空行和幽灵列)
    """
    
    file_name = 'experiment_log.csv'
    
    # 1. 准备新的一行数据
    log_data = {
        'Time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'Model': model_name,
        'Indicator (越低越好)': round(metrics_dict['score'], 4),
        'Hourly_MAPE (70%)': round(metrics_dict['mape_hourly'], 4),
        'Peak_MAPE (20%)': round(metrics_dict['mape_peak'], 4),
        'Holiday_MAPE (10%)': round(metrics_dict['mape_holiday'], 4),
        'Parameters': str(params),
        'Note': note
    }
    new_df = pd.DataFrame([log_data])
    
    # 2. 读取旧文件并合并 (如果存在)
    if os.path.exists(file_name):
        try:
            # 读取旧数据
            old_df = pd.read_csv(file_name)
            
            # 【关键修复 1】自动删除所有以 "Unnamed" 开头的列 (Excel 产生的幽灵列)
            old_df = old_df.loc[:, ~old_df.columns.str.contains('^Unnamed')]
            
            # 【关键修复 2】删除全为空的行
            old_df = old_df.dropna(how='all')
            
            # 合并，sort=False 防止列顺序被打乱
            final_df = pd.concat([old_df, new_df], ignore_index=True, sort=False)
            
        except Exception as e:
            print(f"⚠️ 读取旧日志出错 ({e})，正在创建新文件...")
            final_df = new_df
    else:
        final_df = new_df
    
    # 3. 覆盖写入
    try:
        final_df.to_csv(file_name, index=False, encoding='utf-8-sig')
        print(f"✅ 实验结果已记录到 {file_name}")
    except PermissionError:
        print("\n" + "!" * 50)
        print(f"❌ 写入失败！请立即关闭 {file_name} 文件并按回车重试！")
        print("!" * 50 + "\n")