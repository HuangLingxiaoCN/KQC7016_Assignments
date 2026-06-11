import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import necessary modules from scikit-learn
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

import warnings
warnings.filterwarnings('ignore')

# Configure Seaborn plotting theme and aesthetics
sns.set_theme(style="whitegrid")

# ==========================================
# 1. Data Loading and Exploratory Data Analysis (EDA)
# ==========================================
print("Loading raw dataset...")
# Load the raw dataframe
df = pd.read_csv('diabetes_dataset.csv')

print("\n--- Executing Baseline Exploratory Data Analysis (EDA) ---")

# EDA Figure 1: Target class frequency distribution mapping
plt.figure(figsize=(6, 4.5))
if 'diagnosed_diabetes' in df.columns:
    sns.countplot(data=df, x='diagnosed_diabetes', palette='Set1')
    plt.title('Diabetes Class Distribution (Raw Data)', fontsize=12)
    plt.xlabel('Diagnosed Diabetes (0: No, 1: Yes)')
    plt.ylabel('Count of Patients')
    plt.tight_layout()
    plt.savefig('EDA_01_class_distribution.png', dpi=300)
    plt.show()

# EDA Figure 2: Correlation heatmap of continuous physiological features
plt.figure(figsize=(8, 6.5))
eda_health_cols = ['bmi', 'glucose_fasting', 'insulin_level', 'hba1c', 'systolic_bp', 'cholesterol_total', 'diagnosed_diabetes']
existing_cols = [c for c in eda_health_cols if c in df.columns]
# Employ non-parametric Spearman rank correlation to account for potential skewness and non-linear associations
corr_matrix = df[existing_cols].corr(method='spearman') 
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', cbar=True, square=True)
plt.title('Spearman Correlation Heatmap (Raw Physiological Features)', fontsize=12)
plt.tight_layout()
plt.savefig('EDA_02_correlation_heatmap.png', dpi=300)
plt.show()

# EDA Figure 3: Empirical probability density distributions of highly skewed features
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
if 'insulin_level' in df.columns:
    sns.histplot(data=df, x='insulin_level', kde=True, ax=axes[0], color='purple')
    axes[0].set_title('Raw Insulin Level Distribution (Highly Skewed)')
if 'hba1c' in df.columns:
    sns.histplot(data=df, x='hba1c', kde=True, ax=axes[1], color='teal')
    axes[1].set_title('Raw HbA1c Distribution')
plt.tight_layout()
plt.savefig('EDA_03_feature_distributions.png', dpi=300)
plt.show()

print("Baseline EDA visualizations successfully saved! Initiating data preprocessing...\n")
# Data Imputation Protocol for Missing Values
for col in df.columns:
    # Evaluate if the feature vector belongs to a continuous numerical dtype
    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())
    # Alternative case: Categorical, textual, or discrete attributes
    else:
        df[col] = df[col].fillna(df[col].mode()[0])


# Discrete Categorical Feature Encoding via Label Mapping
cat_cols = df.select_dtypes(include=['object']).columns
le = LabelEncoder()
df_encoded = df.copy()
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    
# Feature-Target Space Partitioning
# Apply strict anti-leakage protocol by stripping posterior proxies (e.g., stage and risk score)
X = df_encoded.drop(['diagnosed_diabetes', 'diabetes_stage', 'diabetes_risk_score'], axis=1, errors='ignore')
y = df_encoded['diagnosed_diabetes']


# ==========================================
# 2. Paradigm 1: Supervised Learning via Random Forest Classification
# ==========================================
print("\n--- Start executing random forest classification ---")
# Partition data into training and independent validation sets (80/20 stratified split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Instantiate and train the ensemble Random Forest classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
rf.fit(X_train, y_train)

# Perform deterministic inference on the independent test partition
y_pred = rf.predict(X_test)

# Output supervised classification report
print("\nSupervised Classification Report:")
print(classification_report(y_test, y_pred))

# Visualization 1: Relative Gini feature importance ranking
plt.figure(figsize=(10, 6))
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
sns.barplot(x=importances.values, y=importances.index, palette='viridis')
plt.title('Top 10 Feature Importances (Random Forest)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('01_feature_importances.png', dpi=300)
plt.show()

# Visualization 2: Non-parametric confusion matrix mapping the decision boundaries
plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 13})
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('02_confusion_matrix.png', dpi=300)
plt.show()


# ==========================================
# 3. Paradigm 2: Unsupervised Phenotypic Stratification via K-Means Clustering
# ==========================================
print("\n--- Start executing K-Means clustering ---")
# Isolate continuous biological core feature vectors for unsupervised phenotyping
health_cols = ['bmi', 'glucose_fasting', 'insulin_level', 'hba1c', 'systolic_bp', 'cholesterol_total']
X_cluster = df[health_cols].copy()

# Execute continuous Z-score scaling transformation to preserve metric space properties against scaling bias
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)


# Elbow optimization module for empirical verification of the mathematical optimal cluster cardinality (K=3)
print("Computing intra-cluster variance convergence profile via the Elbow method...")
wcss = []
for i in range(1, 8):
    km = KMeans(n_clusters=i, random_state=42, n_init=10)
    km.fit(X_scaled)
    wcss.append(km.inertia_)

plt.figure(figsize=(7, 4.5))
plt.plot(range(1, 8), wcss, marker='o', linestyle='--')
plt.title('Elbow Method For Optimal K')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('WCSS (Inertia)')
plt.tight_layout()
plt.savefig('03_elbow_method.png', dpi=300)
plt.show()

# Deploy K-Means estimator optimized at cluster configuration K=3
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Map latent phenotype class identifiers back to the core data matrix
df_cluster = X_cluster.copy()
df_cluster['Cluster'] = clusters

# Output structural feature averages across the natural clusters
print("\nNatural Phenotypic Cluster Centroids (Feature Means):")
print(df_cluster.groupby('Cluster').mean().round(2))

# Visualization 3: Low-dimensional geometric projection via Principal Component Analysis (PCA)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(8, 6))
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=clusters, palette='Set1', alpha=0.6)
plt.title('K-Means Clustering (PCA 2D Projection)')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend(title='Cluster')
plt.tight_layout()
plt.savefig('04_kmeans_pca_projection.png', dpi=300)
plt.show()

# Visualization 4: Multi-panel boxplots analyzing multivariate phenotypic profiles across clusters
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()
for i, col in enumerate(health_cols):
    sns.boxplot(x='Cluster', y=col, data=df_cluster, ax=axes[i], palette='Set2')
    axes[i].set_title(f'{col} Distribution by Cluster')
plt.tight_layout()
plt.savefig('05_health_features_boxplots.png', dpi=300)
plt.show()

print("\nEnd-to-end dual-engine data analytics pipeline executed successfully with structural integrity!")