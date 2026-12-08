import pandas as pd
import matplotlib.pyplot as plt

# Provided data
data = {
    '日期': ['2022-12', '2023-1', '2023-2', '2023-3', '2023-4', '2023-5', '2023-6', '2023-7', '2023-8', '2023-9', '2023-10', '2023-11'],
    '北京': [101.8, 102, 101.6, 101.3, 101, 100.9, 100.7, 100.7, 100.6, 100.6, 100.5, 100.5],
    '上海': [102.5, 102.6, 101.9, 101.6, 100.9, 100.4, 100.4, 100.4, 100.4, 100.5, 100.4, 100.4],
    '广州': [102.4, 103.2, 102.3, 102, 101.7, 101.5, 101.2, 101.1, 101, 101, 101, 101],
    '深圳': [102.3, 102.3, 101.6, 101.5, 101.3, 101.2, 101, 100.9, 100.9, 100.9, 100.9, 100.8],
    '西安': [102.2, 100.8, 100.7, 100.5, 100.4, 100.3, 100.3, 100.2, 100.2, 100.1, 100.1, 100.1]
}

# Creating a DataFrame
df = pd.DataFrame(data)
df['日期'] = pd.to_datetime(df['日期'])  # Convert the '日期' column to datetime format

plt.rcParams['font.sans-serif'] = ['SimHei']  # SimHei is a font commonly used for Chinese characters
# Plotting the data
plt.figure(figsize=(12, 6))
for city in df.columns[1:]:
    plt.plot(df['日期'], df[city], label=city)

plt.title('月份-居民价格指数')
plt.xlabel('日期')
plt.ylabel('指数')
plt.legend()
plt.show()
