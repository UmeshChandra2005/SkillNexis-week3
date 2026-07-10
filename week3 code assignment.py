import pandas as pd
import matplotlib.pyplot as plt
from google.colab import files
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix
df=pd.read_csv("Iris.csv")
X=df.drop(["Id","Species"],axis=1)
le=LabelEncoder()
y=le.fit_transform(df["Species"])
kmeans=KMeans(n_clusters=3,random_state=42)
clusters=kmeans.fit_predict(X)
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X)
plt.figure(figsize=(8,6))
plt.scatter(X_pca[:,0],X_pca[:,1],c=clusters)
plt.scatter(pca.transform(kmeans.cluster_centers_)[:,0],pca.transform(kmeans.cluster_centers_)[:,1],marker="X",s=200)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Iris Flower Clustering")
plt.show()
print("Cluster Centers:")
print(kmeans.cluster_centers_)
print("Explained Variance Ratio:")
print(pca.explained_variance_ratio_)
print("Predicted Clusters:")
print(clusters)
print("True Labels:")
print(y)
print("Confusion Matrix:")
print(confusion_matrix(y,clusters))