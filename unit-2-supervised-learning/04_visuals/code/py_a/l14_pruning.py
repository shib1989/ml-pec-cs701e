from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)          # 569 tumours, 30 features
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0,
                                      stratify=y)
settings = {"full tree": {}, "max_depth=3": {"max_depth": 3},
            "min_samples_leaf=10": {"min_samples_leaf": 10},
            "ccp_alpha=0.01": {"ccp_alpha": 0.01}}
for name, kw in settings.items():                   # CART uses Gini by default
    t = DecisionTreeClassifier(random_state=0, **kw).fit(Xtr, ytr)
    print(f"{name:20s} leaves={t.get_n_leaves():2d} "
          f"train={t.score(Xtr, ytr):.3f} test={t.score(Xte, yte):.3f}")
