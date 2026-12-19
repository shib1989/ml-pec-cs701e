from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from statsmodels.stats.contingency_tables import mcnemar
X, y = load_breast_cancer(return_X_y=True); y = 1 - y      # 1 = malignant
X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
A = make_pipeline(StandardScaler(), LogisticRegression()).fit(X_a, y_a)
B = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X_a, y_a)
ok_a, ok_b = A.predict(X_b) == y_b, B.predict(X_b) == y_b
n11, b, c, n00 = [(p & q).sum() for p in (ok_a, ~ok_a) for q in (ok_b, ~ok_b)]
res = mcnemar([[n11, b], [c, n00]], exact=False, correction=True)
print(f"only A right: {b}, only B right: {c}, p = {res.pvalue:.3f}")
