import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
df=pd.read_csv("Iris.csv")
X=df.drop(["Id","Species"],axis=1)
kmeans=KMeans(n_clusters=3,random_state=42)
kmeans.fit(X)
print("Cluster Centers:")
print(kmeans.cluster_centers_)
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X)
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
centers=pca.transform(kmeans.cluster_centers_)
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0],X_pca[:,1],c=kmeans.labels_)
plt.scatter(centers[:,0],centers[:,1],marker="X",s=200)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("K-Means Clustering on Iris Dataset")
plt.show()