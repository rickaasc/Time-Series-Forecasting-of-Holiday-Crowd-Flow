import pandas as pd
import numpy as np

# 1. 读取清洗后的数据
print("正在读取预处理后的数据...")
df = pd.read_csv('processed_data.csv')
df['时间'] = pd.to_datetime(df['时间'])

# ==========================================
# 2. 基础时间特征提取
# ==========================================
print("正在提取基础时间特征...")
df['hour'] = df['时间'].dt.hour
df['day_of_week'] = df['时间'].dt.dayofweek  # 0=周一, 6=周日
df['month'] = df['时间'].dt.month

# 判断是否是周末 (新特征)
df['is_weekend'] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# ==========================================
# 3. 周期性特征 (Sin/Cos 编码)
# ==========================================
print("正在进行周期性编码...")
# 对小时进行编码 (周期为24)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

# 对星期进行编码 (周期为7)
df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)

# ==========================================
# 4. 滞后特征 (Lag Features) - 核心
# ==========================================
print("正在生成滞后特征 (这可能需要一点时间)...")

# 注意：必须按城市分组操作，否则CityA的数据会滑到CityB去
# 我们提取：
# lag_1: 上1个小时的流量
# lag_2: 上2个小时的流量
# lag_3: 上3个小时的流量
# lag_24: 昨天同一时刻的流量 (非常重要)
# lag_48: 前天同一时刻的流量

lags = [1, 2, 3, 24, 48]

for lag in lags:
    col_name = f'flow_lag_{lag}'
    # groupby确保只在同一个城市内部平移
    df[col_name] = df.groupby('地市')['流量_归一化'].shift(lag)

# ==========================================
# 5. 滑动窗口统计特征 (Rolling Stats)
# ==========================================
print("正在生成滑动窗口统计特征...")
# 过去24小时的流量均值、最大值
# shift(1) 是为了防止数据泄露（预测当前时刻不能包含当前时刻的值）
df['rolling_mean_24h'] = df.groupby('地市')['流量_归一化'].shift(1).rolling(window=24).mean()
df['rolling_max_24h'] = df.groupby('地市')['流量_归一化'].shift(1).rolling(window=24).max()

# ==========================================
# 6. 清洗与保存
# ==========================================
# 因为使用了 lag 和 rolling，前48行会有 NaN，必须删掉，否则模型会报错
print(f"删除前的形状: {df.shape}")
df = df.dropna().reset_index(drop=True)
print(f"删除后的形状: {df.shape}")

output_file = 'feature_data.csv'
print(f"正在保存特征数据到 {output_file} ...")
df.to_csv(output_file, index=False, encoding='utf-8-sig')

print("特征提取完成！这是咱们喂给模型的最终数据。")
print(df.head())