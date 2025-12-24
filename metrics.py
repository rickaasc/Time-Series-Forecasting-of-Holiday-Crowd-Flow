import pandas as pd
import numpy as np

def calculate_competition_metrics(val_df, pred_col='预测流量', true_col='流量'):
    """
    完全依照任务书要求的评价指标计算函数
    """
    
    # 1. 基础 MAPE 计算函数 (内部辅助函数)
    def calc_mape_safe(y_true, y_pred):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        mask = y_true != 0
        if np.sum(mask) == 0:
            return 0.0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

    # ==========================================
    # 指标 1: 小时粒度 MAPE (权重 0.7)
    # ==========================================
    mape_hourly = calc_mape_safe(val_df[true_col], val_df[pred_col])
    
    # ==========================================
    # 指标 2: 每日流量峰值 MAPE (权重 0.2)
    # ==========================================
    # 确保有 temp_date 列，如果没有就临时生成，计算完删除，不污染原数据
    df_temp = val_df.copy()
    if 'temp_date' not in df_temp.columns:
        df_temp['temp_date'] = pd.to_datetime(df_temp['时间']).dt.date
    
    daily_peak_true = df_temp.groupby(['地市', 'temp_date'])[true_col].max()
    daily_peak_pred = df_temp.groupby(['地市', 'temp_date'])[pred_col].max()
    
    mape_peak = calc_mape_safe(daily_peak_true, daily_peak_pred)
    
    # ==========================================
    # 指标 3: 特定节假日 MAPE (权重 0.1)
    # ==========================================
    # 假设 holiday_type: 1=元旦, 2=春节, 3=五一
    target_holidays = [1, 2, 3]
    holiday_mask = df_temp['holiday_type'].isin(target_holidays)
    
    if holiday_mask.sum() > 0:
        mape_holiday = calc_mape_safe(df_temp.loc[holiday_mask, true_col], 
                                      df_temp.loc[holiday_mask, pred_col])
    else:
        # 保持安静，不要每次打印警告，或者只打印一次
        mape_holiday = 0.0

    # ==========================================
    # 最终 Indicator
    # ==========================================
    indicator = (0.7 * mape_hourly + 0.2 * mape_peak + 0.1 * mape_holiday)
    
    print("-" * 30)
    print("【评测结果报告】")
    print(f"1. 小时粒度 MAPE (70%): {mape_hourly:.4f}%")
    print(f"2. 每日峰值 MAPE (20%): {mape_peak:.4f}%")
    print(f"3. 重点节假日 MAPE (10%): {mape_holiday:.4f}%")
    print("-" * 30)
    print(f"4. 最终 Indicator: {indicator:.4f}")
    print("-" * 30)
    
    return {
        "score": indicator,
        "mape_hourly": mape_hourly,
        "mape_peak": mape_peak,
        "mape_holiday": mape_holiday
    }