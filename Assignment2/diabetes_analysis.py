import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 从 scikit-learn 导入必要的模块
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import warnings
warnings.filterwarnings('ignore')

# ==========================================
# 1. 数据加载与预处理
# ==========================================
print("正在加载并预处理数据...")
# 加载数据集
df = pd.read_csv('diabetes_dataset.csv')


# 处理缺失值 (更健壮的类型判断)
for col in df.columns:
    # 检查如果该列是数值型数据 (int, float 等)
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    # 否则 (即文本、字符串或类别数据)
    else:
        df[col] = df[col].fillna(df[col].mode()[0])


# 类别特征编码
cat_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
df_encoded = df.copy()
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    
# 分离特征 (X) 和目标变量 (y)
# 剔除导致数据泄露的直接特征（如糖尿病阶段和风险分数）
X = df_encoded.drop(['diagnosed_diabetes', 'diabetes_stage', 'diabetes_risk_score'], axis=1, errors='ignore')
y = df_encoded['diagnosed_diabetes']


# ==========================================
# 2. 方法一：随机森林分类 (监督学习)
# ==========================================
print("\n--- 开始执行随机森林分类 ---")
# 划分训练集和测试集 (80% 训练，20% 测试)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 初始化并训练随机森林模型
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)

# 预测
y_pred = rf.predict(X_test)

# 打印分类评估报告
print("\n分类评估报告:")
print(classification_report(y_test, y_pred))

# 可视化 1: 特征重要性
plt.figure(figsize=(10, 6))
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
sns.barplot(x=importances.values, y=importances.index, palette='viridis')
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()

# 可视化 2: 混淆矩阵
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()


# ==========================================
# 3. 方法二：K-Means 聚类 (无监督学习)
# ==========================================
print("\n--- 开始执行 K-Means 聚类 ---")
# 选取用于聚类的核心生理指标特征
health_cols = ['bmi', 'glucose_fasting', 'insulin_level', 'hba1c', 'systolic_bp', 'cholesterol_total']
X_cluster = df[health_cols].copy()

# 数据标准化 (K-Means 对数据的尺度非常敏感，必须标准化)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

# 训练 K-Means 模型，设定聚为 3 类
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# 将聚类结果添加回数据框中
df_cluster = X_cluster.copy()
df_cluster['Cluster'] = clusters

# 打印各聚类簇的特征均值
print("\n各聚类人群的生理特征均值:")
print(df_cluster.groupby('Cluster').mean().round(2))

# 可视化 3: 使用 PCA 降维展现聚类散点图
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='Set1', alpha=0.6)
plt.title('K-Means Clustering (PCA 2D Projection)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.tight_layout()
plt.show()

# 可视化 4: 聚类人群的生理特征对比分布 (箱线图)
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, col in enumerate(health_cols):
    sns.boxplot(x='Cluster', y=col, data=df_cluster, ax=axes[i], palette='Set2')
    axes[i].set_title(f'{col} Distribution by Cluster')
plt.tight_layout()
plt.show()

print("\n端到端分析流程执行完毕！")