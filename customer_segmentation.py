import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Ensure images folder exists
os.makedirs("images", exist_ok=True)

print("Loading dataset...")
df = pd.read_csv("data/transactions.csv", encoding="ISO-8859-1")
print("Initial Shape:", df.shape)

# -----------------------------
# DATA CLEANING
# -----------------------------
print("\nCleaning data...")

df = df.dropna(subset=['CustomerID'])
df = df[df['Quantity'] > 0]

df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['InvoiceDate'])

df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

print("After Cleaning Shape:", df.shape)

# -----------------------------
# RFM FEATURE ENGINEERING
# -----------------------------
print("\nCreating RFM features...")

snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (snapshot_date - x.max()).days,
    'InvoiceNo': 'nunique',
    'TotalPrice': 'sum'
})

rfm.columns = ['Recency', 'Frequency', 'Monetary']

print("\nRFM Summary:")
print(rfm.describe())

# -----------------------------
# SCALING
# -----------------------------
print("\nScaling features...")
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# -----------------------------
# PCA
# -----------------------------
print("\nApplying PCA...")
pca = PCA(n_components=0.95)
rfm_pca = pca.fit_transform(rfm_scaled)
print("Number of PCA Components:", pca.n_components_)

# -----------------------------
# FIND OPTIMAL K
# -----------------------------
print("\nFinding optimal K...")

inertia = []
sil_scores = []
k_range = range(3, 7)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    labels = kmeans.fit_predict(rfm_pca)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(rfm_pca, labels))

# Elbow Plot
plt.figure()
plt.plot(k_range, inertia, marker='o')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig("images/elbow.png")
plt.show()

# Silhouette Plot
plt.figure()
plt.plot(k_range, sil_scores, marker='o')
plt.title("Silhouette Scores")
plt.xlabel("Number of Clusters")
plt.ylabel("Score")
plt.tight_layout()
plt.savefig("images/silhouette.png")
plt.show()

best_k = k_range[np.argmax(sil_scores)]
print("Best K based on silhouette:", best_k)

# -----------------------------
# FINAL MODEL
# -----------------------------
print("\nTraining final model...")
kmeans = KMeans(n_clusters=best_k, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_pca)

# -----------------------------
# CLUSTER ANALYSIS
# -----------------------------
cluster_summary = rfm.groupby('Cluster').mean().round(2)
print("\nCluster Summary:")
print(cluster_summary)

# -----------------------------
# PCA VISUALIZATION
# -----------------------------
rfm['PC1'] = rfm_pca[:, 0]
rfm['PC2'] = rfm_pca[:, 1]

plt.figure(figsize=(8,6))
sns.scatterplot(data=rfm, x='PC1', y='PC2', hue='Cluster', palette='Set2')
plt.title("Customer Segments (PCA)")
plt.tight_layout()
plt.savefig("images/pca_clusters.png")
plt.show()

# -----------------------------
# HEATMAP
# -----------------------------
plt.figure(figsize=(8,5))
sns.heatmap(cluster_summary, annot=True, cmap="coolwarm")
plt.title("Cluster Characteristics")
plt.tight_layout()
plt.savefig("images/heatmap.png")
plt.show()

# -----------------------------
# SAVE OUTPUTS
# -----------------------------
print("\nSaving outputs...")
rfm.to_csv("data/rfm_clusters.csv")
cluster_summary.to_csv("data/cluster_summary.csv")

# -----------------------------
# BUSINESS INSIGHTS
# -----------------------------
print("\nBusiness Insights:")

avg_monetary = cluster_summary['Monetary'].mean()
avg_recency = cluster_summary['Recency'].mean()

for cluster in cluster_summary.index:
    rec = cluster_summary.loc[cluster, 'Recency']
    mon = cluster_summary.loc[cluster, 'Monetary']

    if mon > avg_monetary:
        print(f"Cluster {cluster}: High value customers → Loyalty programs")
    elif rec > avg_recency:
        print(f"Cluster {cluster}: Dormant customers → Re-engagement campaigns")
    else:
        print(f"Cluster {cluster}: Regular customers → Upsell opportunities")

print("\nProject completed successfully.")
