from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()                   # 569 real tumours
X = data.data[:, [0]]                         # one feature: mean radius
y = 1 - data.target                           # 1 = malignant, 0 = benign
model = LogisticRegression().fit(X, y)
print("theta_0:", round(model.intercept_[0], 3))
print("theta_1:", round(model.coef_[0, 0], 3))
for radius in [12, 15, 18]:
    p = model.predict_proba([[radius]])[0, 1]  # chance of malignant
    print(f"radius {radius}: p = {p:.3f} -> class {int(p >= 0.5)}")
