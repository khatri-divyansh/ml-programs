
# Step 1: Import required libraries
import pandas as pd
import numpy as np
from sklearn import datasets
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Step 2: Load the Iris dataset (without labels)
iris = datasets.load_iris()
X = iris.data  # Only features, no target labels

# Step 3: Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Apply K-Means clustering
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# Step 5: Get cluster labels and centroids
labels = kmeans.labels_
centroids = kmeans.cluster_centers_

# Step 6: Visualize the clusters
plt.figure(figsize=(8, 6))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels, cmap='viridis', s=50)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=200, marker='X', label='Centroids')
plt.title("K-Means Clustering on Iris Dataset")
plt.xlabel("Feature 1 (standardized)")
plt.ylabel("Feature 2 (standardized)")
plt.legend()
plt.show()

# Step 7: Print cluster centers
print("Cluster Centers (Standardized Feature Space):\n", centroids)

# Step 8: Compare predicted clusters with actual labels (optional, just to check accuracy)
y_true = iris.target
print("\nActual Labels (0=setosa, 1=versicolor, 2=virginica):")
print(y_true[:10])
print("Predicted Cluster Labels:")
print(labels[:10])
