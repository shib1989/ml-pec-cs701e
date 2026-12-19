from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
import numpy as np

X = StandardScaler().fit_transform(load_iris().data)   # 150 flowers, 4 columns
for link in ["single", "complete", "average"]:
    agg = AgglomerativeClustering(n_clusters=3, linkage=link).fit(X)
    sizes = sorted(np.bincount(agg.labels_).tolist(), reverse=True)
    print(f"{link:8s} team sizes: {sizes}")
