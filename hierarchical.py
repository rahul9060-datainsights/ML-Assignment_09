import os
os.environ["OMP_NUM_THREADS"] = "4"

import matplotlib.pyplot as plt
import time
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering, KMeans

X, y = make_blobs(n_samples=1000, centers=3,
                  n_features=2, random_state=42)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Hierarchical Clustering
start_time = time.perf_counter()

hc = AgglomerativeClustering(n_clusters=3, linkage="ward")
hc_labels = hc.fit_predict(X_scaled)

hc_time = time.perf_counter() - start_time

print("Hierarchical Clustering Execution Time:",
      hc_time, "seconds")

# 5. K-Means Clustering
start_time = time.perf_counter()

km = KMeans(n_clusters=3, random_state=42, n_init=10)
km_labels = km.fit_predict(X_scaled)

km_time = time.perf_counter() - start_time

print("K-Means Execution Time:",
      km_time, "seconds")

# 6. Compare Execution Time
print("\nExecution Time Comparison")

if hc_time > km_time:
    print("K-Means is faster than Hierarchical Clustering")
elif hc_time < km_time:
    print("Hierarchical Clustering is faster than K-Means")
else:
    print("Both algorithms took equal time")

# 7. Visualize Hierarchical Clustering
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1],
            c=hc_labels, cmap="viridis", edgecolor="k")
plt.title("Hierarchical Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

# 8. Visualize K-Means Clustering
plt.subplot(1, 2, 2)
plt.scatter(X_scaled[:, 0], X_scaled[:, 1],
            c=km_labels, cmap="viridis", edgecolor="k")
plt.title("K-Means Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.tight_layout()
plt.show()

# 9. Plot Execution Time Comparison
plt.figure(figsize=(7, 5))

methods = ["Hierarchical", "K-Means"]
times = [hc_time, km_time]

plt.bar(methods, times, color=["blue", "green"])

plt.title("Execution Time Comparison")
plt.xlabel("Clustering Methods")
plt.ylabel("Execution Time (Seconds)")

plt.show()
