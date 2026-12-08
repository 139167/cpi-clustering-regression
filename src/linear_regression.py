"""五城居民消费价格指数（CPI）的月度线性回归。

数据为同比指数（上年同月 = 100），共 12 个月 × 5 城。
对每座城市单独拟合 y = k·month + b，输出斜率、截距和 R²，并把报告写入 regression_report.txt。
"""

import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# 同比指数：上年同月 = 100，所以 < 100 表示该月价格低于上年同月
DATA = {
    '日期': ['2023年1月', '2023年2月', '2023年3月', '2023年4月', '2023年5月', '2023年6月',
             '2023年7月', '2023年8月', '2023年9月', '2023年10月', '2023年11月', '2023年12月'],
    '北京': [101.8, 102.0, 101.6, 101.3, 101.0, 100.9, 100.7, 100.7, 100.6, 100.6, 100.5, 100.5],
    '上海': [102.5, 102.6, 101.9, 101.6, 100.9, 100.4, 100.4, 100.4, 100.4, 100.5, 100.4, 100.4],
    '广州': [102.4, 103.2, 102.3, 102.0, 101.7, 101.5, 101.2, 101.1, 101.0, 101.0, 101.0, 101.0],
    '深圳': [102.3, 102.3, 101.6, 101.5, 101.3, 101.2, 101.0, 100.9, 100.9, 100.9, 100.9, 100.8],
    '西安': [102.2, 100.8, 100.7, 100.5, 100.4, 100.3, 100.3, 100.2, 100.2, 100.1, 100.1, 100.1],
}

COLORS = ['red', 'green', 'blue', 'orange', 'purple']


def main():
    df = pd.DataFrame(DATA)
    df['日期'] = pd.to_datetime(df['日期'], format='%Y年%m月')
    df = df.sort_values(by='日期')

    months = df['日期'].dt.month.to_numpy().reshape(-1, 1)
    cities = [c for c in df.columns if c != '日期']

    plt.rcParams['font.sans-serif'] = ['SimHei']   # 中文字体
    plt.rcParams['axes.unicode_minus'] = False     # 负号正常显示

    reports = []
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()

    for i, city in enumerate(cities):
        y = df[city].to_numpy()

        model = LinearRegression().fit(months, y)
        pred = model.predict(months)

        slope = model.coef_[0]
        intercept = model.intercept_
        r2 = model.score(months, y)
        reports.append((city, slope, intercept, r2))

        ax = axes[i]
        ax.plot(months, y, marker='x', linestyle='', label='实际数据', color=COLORS[i])
        ax.plot(months, pred, label='回归线', color=COLORS[i])
        ax.set_title(f'{city}  CPI 走势（斜率 {slope:.4f}）')
        ax.set_xlabel('月份')
        ax.set_ylabel('同比指数')
        ax.legend()

    axes[-1].axis('off')   # 2x3 只用了 5 格
    fig.tight_layout()
    plt.show()

    with open('regression_report.txt', 'w', encoding='utf-8') as f:
        for city, slope, intercept, r2 in reports:
            f.write(f'Regression Report for {city}:\n')
            f.write(f'  Coefficient (slope): {slope}\n')
            f.write(f'  Intercept: {intercept}\n')
            f.write(f'  R-squared: {r2}\n\n')


if __name__ == '__main__':
    main()
