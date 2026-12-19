from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)          # 569 tumours, 30 features
y = 1 - y                                           # 1 = malignant, 0 = benign
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0,
                                      stratify=y)
sc = StandardScaler().fit(Xtr)                      # all 30 features on one scale
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
for name, ratio in [("L2", 0.0), ("L1", 1.0)]:      # l1_ratio: 0 = L2, 1 = L1
    m = LogisticRegression(C=0.1, l1_ratio=ratio, solver="liblinear").fit(Xtr, ytr)
    print(name, "test accuracy:", round(m.score(Xte, yte), 3),
          " non-zero weights:", (m.coef_ != 0).sum())
