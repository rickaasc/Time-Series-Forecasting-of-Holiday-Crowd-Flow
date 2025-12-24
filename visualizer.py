import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np
from datetime import datetime

def generate_diagnostic_plots(model, val_df, full_df, feature_cols, params, score):
    """
    生成三组诊断图表：全景图、节假日特写、历史春节回测
    
    参数:
    model: 训练好的模型 (用于回测春节)
    val_df: 验证集 (必须包含 '时间', '流量', '预测流量')
    full_df: 完整数据集 (用于提取2018春节数据)
    feature_cols: 模型使用的特征列名列表
    params: 参数字典 (包含 XP_PEAK_MULTIPLIER, XP_HOLIDAY_DISCOUNT 等)
    score: 当前模型分数
    """
    
    # 1. 创建目录
    plot_dir = 'experiment_plots'
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\n>>> 正在调用 visualizer 生成 3 组诊断图...")

    # 获取后处理参数
    peak_mul = params.get('peak_mul', 1.0)
    holiday_disc = params.get('holiday_disc', 1.0)

    # --- 内部通用绘图函数 ---
    def _save_single_plot(data_slice, title_suffix, filename_suffix):
        if len(data_slice) == 0:
            return

        plt.figure(figsize=(18, 6))
        plt.plot(data_slice['时间'], data_slice['流量'], label='True Flow', color='blue', alpha=0.5, linewidth=2)
        plt.plot(data_slice['时间'], data_slice['预测流量'], label='Pred Flow', color='red', alpha=0.8, linewidth=2)

        # 标记节假日
        if 'is_holiday' in data_slice.columns:
            holidays = data_slice[data_slice['is_holiday'] == 1]
            if not holidays.empty:
                plt.scatter(holidays['时间'], holidays['流量'], color='orange', label='Holiday', zorder=5, s=20)

        plt.title(f"Model Diagnosis: {title_suffix} | Score: {score:.4f} | Peak*{peak_mul}, Holiday*{holiday_disc}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 保存
        fname = f"xgb_{timestamp}_{filename_suffix}.png"
        path = os.path.join(plot_dir, fname)
        plt.savefig(path)
        plt.close()
        print(f"   [图表] 已保存: {fname}")

    # ==========================================
    # 图 1: 验证集全景图
    # ==========================================
    _save_single_plot(val_df, "Validation Overview", "1_overview")

    # ==========================================
    # 图 2: 节假日特写 (验证集内)
    # ==========================================
    if 'is_holiday' in val_df.columns:
        holiday_slice = val_df[val_df['is_holiday'] == 1]
        if not holiday_slice.empty:
            start_date = holiday_slice['时间'].min() - pd.Timedelta(hours=48)
            end_date = holiday_slice['时间'].max() + pd.Timedelta(hours=48)
            view_slice = val_df[(val_df['时间'] >= start_date) & (val_df['时间'] <= end_date)]
            _save_single_plot(view_slice, "Holiday Zoom (Validation)", "2_holiday_zoom")

    # ==========================================
    # 图 3: 2018 春节回测 (Sanity Check)
    # ==========================================
    # 自动预测 2018-02-10 到 2018-02-25 的数据
    spring_start = '2018-02-10'
    spring_end = '2018-02-25'
    check_slice = full_df[(full_df['时间'] >= spring_start) & (full_df['时间'] <= spring_end)].copy()

    if not check_slice.empty:
        # 这里需要重新做一次预测和后处理
        # 注意：这假设模型是 XGBoost (接收 2D 数据)。如果是 LSTM 需要另外处理。
        try:
            # 1. 预测
            pred_norm = model.predict(check_slice[feature_cols])
            
            # 2. 反归一化
            d_min = full_df['流量'].min()
            d_max = full_df['流量'].max()
            check_slice['预测流量'] = pred_norm * (d_max - d_min) + d_min
            
            # 3. 应用同样的后处理 (为了验证参数是否有效)
            check_slice['final_pred'] = check_slice['预测流量']
            threshold = check_slice['final_pred'].mean()
            check_slice['final_pred'] = check_slice['final_pred'].apply(lambda x: x * peak_mul if x > threshold else x)
            
            春节_code = 2
            if 春节_code in check_slice['holiday_type'].unique():
                check_slice.loc[check_slice['holiday_type'] == 春节_code, 'final_pred'] *= holiday_disc
            
            check_slice['预测流量'] = check_slice['final_pred']
            
            # 4. 绘图
            _save_single_plot(check_slice, "2018 Spring Festival Check", "3_sanity_check")
            
        except Exception as e:
            print(f"⚠️ 无法生成春节回测图 (可能是模型输入格式不匹配): {e}")