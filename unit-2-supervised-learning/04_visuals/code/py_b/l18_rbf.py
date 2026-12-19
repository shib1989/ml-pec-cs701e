from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# 200 generated points: an inner ring and an outer ring
X, y = make_circles(n_samples=200, noise=0.1, factor=0.4, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
for kernel in ["linear", "poly", "rbf"]:
    svm = SVC(kernel=kernel, degree=2)         # degree is used by "poly" only
    svm.fit(Xtr, ytr)
    print(kernel.ljust(6), "test accuracy =", round(svm.score(Xte, yte), 3))
