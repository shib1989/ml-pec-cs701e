from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import numpy as np

X, y = load_iris(return_X_y=True)
P = X[:, 2:4]                          # petal length, petal width (cm)
km = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(P)
print(km.cluster_centers_.round(2))    # the 3 centres
print("WCSS:", round(km.inertia_, 2))
print("team sizes:", np.bincount(km.labels_))
print("rounds:", km.n_iter_)
