import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.preprocessing import StandardScaler

data = load_iris()

X = data.data[:, [0, 2]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Generate Dendrogram using Single Linkage
Z_single = linkage(X_scaled, method="single")

plt.figure(figsize=(10, 6))
dendrogram(Z_single)

plt.title("Dendrogram using Single Linkage")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# 4. Generate Dendrogram using Complete Linkage
Z_complete = linkage(X_scaled, method="complete")

plt.figure(figsize=(10, 6))
dendrogram(Z_complete)

plt.title("Dendrogram using Complete Linkage")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()

# 5. Generate Dendrogram using Ward Linkage
Z_ward = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 6))
dendrogram(Z_ward)

plt.title("Dendrogram using Ward Linkage")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")
plt.show()
