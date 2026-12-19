from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)

X, y = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
models = {"AdaBoost": AdaBoostClassifier(n_estimators=200, random_state=0),
          "GradientBoosting": GradientBoostingClassifier(random_state=0),
          "HistGradientBoosting": HistGradientBoostingClassifier(random_state=0),
          "RandomForest (bagging)": RandomForestClassifier(random_state=0)}
for name, m in models.items():
    print(f"{name:23s} test accuracy {m.fit(Xtr, ytr).score(Xte, yte):.3f}")
