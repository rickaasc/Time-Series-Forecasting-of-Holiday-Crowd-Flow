import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import os
from datetime import datetime
from metrics import calculate_competition_metrics
from logger import log_experiment
from visualizer import generate_diagnostic_plots

# ==========================================
# 1. 超参数配置区 (Control Panel)
# ==========================================
# --- 模型训练参数 ---
XP_N_ESTIMATORS = 8000      # 树的数量 (建议 2000-8000)
XP_LEARNING_RATE = 0.005     # 学习率 (建议 0.005-0.05)
XP_MAX_DEPTH = 7            # 树深 (建议 5-9)
XP_MIN_CHILD_WEIGHT = 5     # 抗噪系数 (建议 1-5)
XP_OBJECTIVE = 'reg:absoluteerror' # 损失函数 (保持不动)

# --- 后处理参数 ---
XP_PEAK_MULTIPLIER = 1.02   # 峰值放大系数 (建议 1.03 - 1.10)
XP_HOLIDAY_DISCOUNT = 0.95  # 春节打折系数 (建议 0.80 - 0.90)

# ==========================================
# 2. 数据加载与准备 (黄金验证版)
# ==========================================
print("正在加载数据...")
df = pd.read_csv('feature_data.csv')
df['时间'] = pd.to_datetime(df['时间'])

# 地市编码处理
city_map = {'A': 0, 'B': 1, 'C': 2}
df['地市_code'] = df['地市'].map(lambda x: city_map.get(x.replace('city', ''), 0) if isinstance(x, str) else x)
if df['地市_code'].dtype == 'object': 
    df['地市_code'] = df['地市'].astype('category').cat.codes

# 特征筛选
exclude_cols = ['序号', '时间', '流量', '流量_归一化', 'target', '流量_log', '地市', '预测流量', 'date', 'final_pred']
feature_cols = [c for c in df.columns if c not in exclude_cols]
target_col = '流量_归一化'

# -------------------------------------------------------
# 【关键修改】验证集策略：模拟真实的预测场景
# 训练集：使用 2017年 全年的数据 (学习规律)
# 验证集：使用 2018年 1月-2月 的数据 (包含元旦和春节，用来模拟2019年1-2月)
# -------------------------------------------------------
print("\n正在执行【黄金验证分割】策略...")
print("训练集: 2017全年 | 验证集: 2018年1-2月 (含春节)")

# 训练集：截止到 2017-12-31 23:00:00
train = df[df['时间'] < '2018-01-01'].copy()

# 验证集：2018-01-01 00:00:00 到 2018-02-28 23:00:00
val = df[(df['时间'] >= '2018-01-01') & (df['时间'] <= '2018-02-28 23:00:00')].copy()

# 检查一下数据量，防止切分出错
print(f"训练集样本数: {len(train)} (应约为 3城市 * 365天 * 24小时 = 26280)")
print(f"验证集样本数: {len(val)} (应约为 3城市 * 59天 * 24小时 = 4248)")

# 安全检查
if len(train) == 0 or len(val) == 0:
    raise ValueError("❌ 数据切分异常！请检查 feature_data.csv 是否包含 2017-2018 完整两年数据。")

X_train = train[feature_cols]
y_train = train[target_col]
X_val = val[feature_cols]
y_val = val[target_col]

# ==========================================
# 3. 模型训练
# ==========================================
print(f"正在训练 XGBoost... (LR={XP_LEARNING_RATE}, Est={XP_N_ESTIMATORS})")

model = xgb.XGBRegressor(
    n_estimators=XP_N_ESTIMATORS,
    learning_rate=XP_LEARNING_RATE,
    max_depth=XP_MAX_DEPTH,
    min_child_weight=XP_MIN_CHILD_WEIGHT,
    subsample=0.8,
    colsample_bytree=0.8,
    objective=XP_OBJECTIVE,
    n_jobs=-1,
    early_stopping_rounds=100
)

model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    verbose=500
)

# ==========================================
# 4. 预测与后处理 
# ==========================================
print("\n正在应用后处理规则...")

# 基础预测
pred_norm = model.predict(X_val)

# 反归一化
data_min = df['流量'].min()
data_max = df['流量'].max()
val['预测流量'] = pred_norm * (data_max - data_min) + data_min

# 创建临时列应用规则
val['final_pred'] = val['预测流量']

# --- 规则 A: 峰值放大 ---
threshold = val['final_pred'].mean()
val['final_pred'] = val['final_pred'].apply(lambda x: x * XP_PEAK_MULTIPLIER if x > threshold else x)

# --- 规则 B: 节假日打压 ---
春节_code = 2 
if 春节_code in val['holiday_type'].unique():
    val.loc[val['holiday_type'] == 春节_code, 'final_pred'] *= XP_HOLIDAY_DISCOUNT

# --- 规则 C: 兜底非负 ---
val['final_pred'] = val['final_pred'].apply(lambda x: max(x, 0))

# 覆盖回预测列
val['预测流量'] = val['final_pred']

# ==========================================
# 5. 计算指标
# ==========================================
metrics_result = calculate_competition_metrics(val)
current_score = metrics_result['score']



# ==========================================
# 6. 记录实验日志
# ==========================================
# 自动收集参数
auto_params = {
    'lr': XP_LEARNING_RATE,
    'est': XP_N_ESTIMATORS,
    'depth': XP_MAX_DEPTH,
    'min_child': XP_MIN_CHILD_WEIGHT,
    'peak_mul': XP_PEAK_MULTIPLIER,
    'holiday_disc': XP_HOLIDAY_DISCOUNT
}

log_experiment(
    model_name="XGB_PostProc",
    params=auto_params,
    metrics_dict=metrics_result,
    note=f"Score {current_score:.2f}"
)

# ==========================================
# 7. 绘图归档 (自动保存到文件夹)
# ==========================================
generate_diagnostic_plots(
    model=model,
    val_df=val,
    full_df=df,  # 传入原始大表以便提取2018年数据
    feature_cols=feature_cols,
    params=auto_params,
    score=metrics_result['score']
)