from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
import sklearn.linear_model as lm
X, y = load_diabetes(return_X_y=True)
X = StandardScaler().fit_transform(X)     # same scale, 10 features
models = {"plain": lm.LinearRegression(), "ridge": lm.Ridge(alpha=100),
          "lasso": lm.Lasso(alpha=5),
          "elastic": lm.ElasticNet(alpha=5, l1_ratio=0.5)}
for name, m in models.items():            # sklearn: lambda = "alpha"
    w = m.fit(X, y).coef_
    zeros = (abs(w) < 1e-6).sum()
    print(f"{name:8s} sum|w| = {abs(w).sum():6.1f}   zeros = {zeros}")
lam = lm.LassoCV(cv=5).fit(X, y).alpha_
print("lambda chosen by 5-fold CV:", round(lam, 2))
