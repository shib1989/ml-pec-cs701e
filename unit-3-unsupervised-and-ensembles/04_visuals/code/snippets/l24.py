import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier as KNN
from sklearn.feature_selection import SelectKBest, f_classif

X, y = load_wine(return_X_y=True)
Xn = np.hstack([X, np.random.default_rng(0).normal(size=(len(X), 500))])  # +500 noise
cases = [("13 real", X, 13), ("513 (500 noise)", Xn, 513), ("513, keep best 5", Xn, 5)]
for name, D, k in cases:
    Xtr, Xte, ytr, yte = train_test_split(D, y, random_state=0, stratify=y)
    m = make_pipeline(StandardScaler(), SelectKBest(f_classif, k=k), KNN(5))
    print(f"{name:17s} accuracy {m.fit(Xtr, ytr).score(Xte, yte):.3f}")
