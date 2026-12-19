import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC

X, y = load_iris(return_X_y=True)
keep = y < 2                                   # setosa (0) and versicolor (1)
X2 = X[keep][:, :2]                            # sepal length, sepal width (cm)
y2 = np.where(y[keep] == 0, -1, 1)             # labels -1 and +1
svm = SVC(kernel="linear", C=1e6).fit(X2, y2)  # huge C: no point may cross
w, b = svm.coef_[0], svm.intercept_[0]
print("w =", w.round(2), " b =", round(b, 2))
print("support vectors:", X2[svm.support_].tolist())
print("alpha_i * y_i  :", svm.dual_coef_[0].round(2))      # Lagrange multipliers
print("w from alphas  :", (svm.dual_coef_[0] @ svm.support_vectors_).round(2))
