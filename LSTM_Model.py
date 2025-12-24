import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from metrics import calculate_competition_metrics
from logger import log_experiment
from visualizer import generate_diagnostic_plots

# ==========================================
# 1. 超参数配置区 (Control Panel)
# ==========================================
# --- 模型训练参数 ---
XP_TIME_STEPS = 24          # 时间步长 (往回看多少小时)
XP_BATCH_SIZE = 32          # 批次大小
XP_EPOCHS = 100             # 训练轮数
XP_LEARNING_RATE = 0.001    # 学习率
XP_LOSS = 'huber'           # 损失函数 (建议 'huber' 或 'mape')

# --- 魔法后处理参数 ---
XP_PEAK_MULTIPLIER = 1.00   # 峰值放大系数 (建议 1.03 - 1.10)
XP_HOLIDAY_DISCOUNT = 0.85  # 春节打折系数 (建议 0.80 - 0.90)

# ==========================================
# 2. 数据加载与预处理 (LSTM 专用)
# ==========================================
print("正在加载数据...")
df = pd.read_csv('feature_data.csv')
df['时间'] = pd.to_datetime(df['时间'])

# 地市编码处理
city_map = {'A': 0, 'B': 1, 'C': 2}
df['地市_code'] = df['地市'].map(lambda x: city_map.get(x.replace('city', ''), 0) if isinstance(x, str) else x)
if df['地市_code'].dtype == 'object': 
    df['地市_code'] = df['地市'].astype('category').cat.codes

# --- 优化策略: Log 变换 + 归一化 ---
# 对流量取 Log，平滑尖峰
df['流量_log'] = np.log1p(df['流量'])

# Log 后再归一化
scaler = MinMaxScaler(feature_range=(0, 1))
df['target'] = scaler.fit_transform(df[['流量_log']])

# 构造 lag_24_log 特征
df['lag_24_log'] = df.groupby('地市')['target'].shift(24)
df = df.dropna().reset_index(drop=True)

# 定义 LSTM 输入特征
feature_cols = ['target', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend', 'holiday_type', '地市_code', 'lag_24_log']
target_col = 'target'

print(f"使用特征: {feature_cols}")

# --- 3D 数据集构建器 ---
def create_dataset(data, time_steps=24):
    Xs, ys, indices = [], [], []
    for city, group in data.groupby('地市'):
        group = group.sort_values('时间')
        features = group[feature_cols].values
        target = group[target_col].values
        original_indices = group.index.values
        
        for i in range(len(group) - time_steps):
            Xs.append(features[i:(i + time_steps)])
            ys.append(target[i + time_steps])
            indices.append(original_indices[i + time_steps])
    return np.array(Xs), np.array(ys), np.array(indices)

# 划分数据集
val_start_date = '2018-11-01'
train_df = df[df['时间'] < val_start_date].copy()
val_df_raw = df[df['时间'] >= val_start_date].copy()

print("正在构建序列数据...")
X_train, y_train, _ = create_dataset(train_df, XP_TIME_STEPS)
X_val, y_val, val_indices = create_dataset(val_df_raw, XP_TIME_STEPS)

# ==========================================
# 3. 模型构建与训练
# ==========================================
print(f"正在训练 LSTM... (LR={XP_LEARNING_RATE}, Batch={XP_BATCH_SIZE})")

model = Sequential([
    Bidirectional(LSTM(64, return_sequences=True), input_shape=(X_train.shape[1], X_train.shape[2])),
    Dropout(0.3),
    LSTM(32, return_sequences=False),
    Dropout(0.3),
    Dense(1)
])

model.compile(optimizer=Adam(learning_rate=XP_LEARNING_RATE), loss=XP_LOSS)

history = model.fit(
    X_train, y_train,
    epochs=XP_EPOCHS,
    batch_size=XP_BATCH_SIZE,
    validation_data=(X_val, y_val),
    callbacks=[
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
    ],
    verbose=1
)

# ==========================================
# 4. 预测与魔法后处理 (Magic Post-Processing)
# ==========================================
print("\n正在应用魔法后处理规则...")

# 基础预测
pred_norm = model.predict(X_val)

# 反变换: Norm -> Log -> Real
pred_log = scaler.inverse_transform(pred_norm)
pred_real = np.expm1(pred_log).flatten()

# 填回 DataFrame (使用 indices 对齐)
result_df = df.loc[val_indices].copy()
result_df['预测流量'] = pred_real

# 创建临时列应用规则
result_df['final_pred'] = result_df['预测流量']

# --- 规则 A: 峰值放大 ---
threshold = result_df['final_pred'].mean()
result_df['final_pred'] = result_df['final_pred'].apply(lambda x: x * XP_PEAK_MULTIPLIER if x > threshold else x)

# --- 规则 B: 节假日打压 ---
春节_code = 2
if 春节_code in result_df['holiday_type'].unique():
    result_df.loc[result_df['holiday_type'] == 春节_code, 'final_pred'] *= XP_HOLIDAY_DISCOUNT

# --- 规则 C: 兜底非负 ---
result_df['final_pred'] = result_df['final_pred'].apply(lambda x: max(x, 0))

# 覆盖回预测列
result_df['预测流量'] = result_df['final_pred']

# ==========================================
# 5. 计算指标
# ==========================================
metrics_result = calculate_competition_metrics(result_df)
current_score = metrics_result['score']

# ==========================================
# 6. 记录实验日志
# ==========================================
auto_params = {
    'time_steps': XP_TIME_STEPS,
    'batch': XP_BATCH_SIZE,
    'lr': XP_LEARNING_RATE,
    'loss': XP_LOSS,
    'peak_mul': XP_PEAK_MULTIPLIER,
    'holiday_disc': XP_HOLIDAY_DISCOUNT
}

log_experiment(
    model_name="LSTM_PostProc",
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