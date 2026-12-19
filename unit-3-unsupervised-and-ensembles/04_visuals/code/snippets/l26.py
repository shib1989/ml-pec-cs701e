from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import numpy as np

X = StandardScaler().fit_transform(load_wine().data)   # 178 wines x 13 columns
pca = PCA().fit(X)
print("ratio:", pca.explained_variance_ratio_[:4].round(3))
print("for 95%:", PCA(n_components=0.95).fit(X).n_components_, "components")
p2 = PCA(n_components=2).fit(X)
Z = p2.transform(X)                    # every wine is now 2 numbers
back = p2.inverse_transform(Z)         # back to 13 columns
print("2-D shape:", Z.shape, " kept:", p2.explained_variance_ratio_.sum().round(3))
print("reconstruction error:", np.mean((X - back) ** 2).round(3))
