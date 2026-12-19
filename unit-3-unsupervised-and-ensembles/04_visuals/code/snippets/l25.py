import numpy as np
from sklearn.datasets import load_iris

X = load_iris().data[[80, 82, 84, 99, 123, 145]][:, [0, 2]]  # sepal, petal
Z = (X - X.mean(0)) / X.std(0)        # standardise each column
C = Z.T @ Z / len(Z)                   # covariance matrix (divide by n)
vals, vecs = np.linalg.eigh(C)         # eigenvalues, small one first
u1 = vecs[:, 1] * np.sign(vecs[0, 1])  # long axis, pointing up-right
print(C.round(3))
print("eigenvalues:", vals[::-1].round(3))
print("long axis u1:", u1.round(3))
print("spread kept:", (vals[1] / vals.sum()).round(3))
print("flower 1 shadow:", (Z[0] @ u1).round(3))
