import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# ==========================================
# 1. 读取数据 (Read Data)
# ==========================================
file_path = 'train_data.csv'
holiday_file = 'holiday_dates.csv'

# 定义一个读取函数，尝试多种编码
def read_with_fallback(path):
    encodings = ['utf-8', 'gbk', 'gb18030']
    for enc in encodings:
        try:
            # 读取时直接把第一行当成普通数据读，或者读完再改列名
            df = pd.read_csv(path, encoding=enc)
            print(f"成功使用 {enc} 编码读取 {path}")
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError(f"无法读取文件 {path}，请检查文件格式")

print("正在读取数据...")
df = read_with_fallback(file_path)
holiday_raw = read_with_fallback(holiday_file)
df.columns = ['序号', '时间', '地市', '流量']
holiday_raw.columns = ['节日名称', '开始时间_2017', '结束时间_2017', '开始时间_2018', '结束时间_2018', '开始时间_2019', '结束时间_2019']
# ==========================================
# 2. 数据清洗 (Data Cleaning)
# ==========================================
print("正在清洗数据...")
df = df[['时间', '地市', '流量']].copy()

# 转换时间列为标准的 datetime 格式
df['时间'] = pd.to_datetime(df['时间'])

# 按照 地市 和 时间 排序，防止数据顺序错乱
df = df.sort_values(['地市', '时间']).reset_index(drop=True)

# ==========================================
# 3. 缺失值填充 (Imputation)
# ==========================================
print("正在填充缺失值...")
# 对每个城市的流量进行线性插值，填补中间的 NaN
df['流量'] = df.groupby('地市')['流量'].transform(
    lambda x: x.interpolate(method='linear', limit_direction='both')
)

# ==========================================
# 4. 节假日特征处理 (Holiday Processing)
# ==========================================
print("正在处理节假日特征...")
# 初始化新特征列
df['is_holiday'] = 0      # 0=工作日, 1=节假日
df['holiday_type'] = 0    # 具体的节日编码

# 建立映射字典：{'元旦': 1, '春节': 2, ...}
holiday_map = {name: i+1 for i, name in enumerate(holiday_raw['节日名称'].unique())}
print(f"生成的节日代码映射: {holiday_map}")

for _, row in holiday_raw.iterrows():
    h_name = row['节日名称']
    h_code = holiday_map[h_name]
    
    # 遍历三年 
    for year in ['2017', '2018', '2019']:
        start_col = f'开始时间_{year}'
        end_col = f'结束时间_{year}'
        
        # 获取开始和结束时间
        start_time = pd.to_datetime(row[start_col])
        end_time = pd.to_datetime(row[end_col])
        
        # 找到这期间的所有行
        mask = (df['时间'] >= start_time) & (df['时间'] <= end_time)
        
        # 赋值
        df.loc[mask, 'is_holiday'] = 1
        df.loc[mask, 'holiday_type'] = h_code

# ==========================================
# 5. 归一化 (Normalization)
# ==========================================
print("正在归一化流量数据...")
scaler = MinMaxScaler(feature_range=(0, 1))

# 将流量缩放到 0~1 之间，生成新列 '流量_归一化'
df['流量_归一化'] = scaler.fit_transform(df[['流量']])

# ==========================================
# 6. 保存结果 (Save Result)
# ==========================================
output_file = 'processed_data.csv'
print(f"正在保存结果到 {output_file} ...")
df.to_csv(output_file, index=False, encoding='utf-8-sig')

print("处理完毕！所有步骤执行成功。")
print("前5行数据预览：")
print(df.head())