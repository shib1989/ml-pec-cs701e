import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
X, y = load_breast_cancer(return_X_y=True); y = 1 - y
X = StandardScaler().fit_transform(X); w = np.zeros(X.shape[1])
def grad_part(Xp, yp):                       # MAP: one worker, its own rows
    p = 1 / (1 + np.exp(-(Xp @ w)))
    return Xp.T @ (p - yp), len(yp)          # (sum of gradients, row count)
cuts = [(0, 100), (100, 250), (250, 400), (400, 569)]     # 4 workers
parts = [grad_part(X[a:b], y[a:b]) for a, b in cuts]
g_dist = sum(g for g, n in parts) / sum(n for g, n in parts)   # REDUCE
g_full = grad_part(X, y)[0] / len(y)                 # one machine, all rows
print("rows per worker:", [n for g, n in parts])
print("first 3 numbers:", g_dist[:3].round(4))
print("same as one machine?", np.allclose(g_dist, g_full))
