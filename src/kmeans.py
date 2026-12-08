import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

# Creating a DataFrame with the provided data
data = {
    '地区': ['北京', '呼和浩特', '上海', '宁波', '合肥', '福州', '厦门', '南昌', '济南', '青岛', '郑州', '武汉', '长沙', '广州', '深圳', '南宁', '海口', '重庆', '成都', '贵阳', '昆明', '西安', '兰州', '西宁', '银川', '乌鲁木齐'],
    '地区生产总值': [41610.9, 3329.1, 44652.8, 15704.3, 12013.1, 12308.23, 7802.66, 7203.5, 12027.46, 14920.75, 12934.7, 18866.43, 13966.11, 28839, 32387.68, 5218.35, 2134.77, 29129, 20817.5, 4921.17, 7541.37, 747.57, 11486.51, 3343.5, 1644.35, 2535.63],
    '城镇非私营单位在岗职工平均工资(元)': [215143, 109513, 217363, 134567, 117760, 115549, 124463, 106663, 128703, 134405, 97244, 129004, 121171, 152324, 164754, 107581, 106266, 111424, 120012, 105719, 118676, 162412, 121559, 100596, 118666, 122657]
}

df = pd.DataFrame(data)

# Extracting features for clustering
features = df[['地区生产总值', '城镇非私营单位在岗职工平均工资(元)']]

# KMeans clustering with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=42)
df['Cluster'] = kmeans.fit_predict(features)

# Specify a font that supports Chinese characters
plt.rcParams['font.sans-serif'] = ['SimHei']  # SimHei is a font commonly used for Chinese characters

# Visualizing the clusters
plt.figure(figsize=(10, 6))
plt.scatter(features['地区生产总值'], features['城镇非私营单位在岗职工平均工资(元)'], c=df['Cluster'], cmap='viridis', edgecolor='k', s=100)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], c='red', marker='X', s=200, label='Centroids')
plt.title('K-Means Clustering')
plt.xlabel('地区生产总值')
plt.ylabel('城镇非私营单位在岗职工平均工资(元)')
plt.legend()
plt.show()
