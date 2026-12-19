from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
X, y = load_breast_cancer(return_X_y=True); y = 1 - y          # 1 = malignant
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                          random_state=42)
pipe = Pipeline([("scale", StandardScaler()), ("model", SVC())])
grid = {"model__C": [0.1, 1, 10], "model__gamma": [0.001, 0.01, 0.1]}
search = GridSearchCV(pipe, grid, cv=StratifiedKFold(5, shuffle=True, random_state=0))
search.fit(X_tr, y_tr)                   # the scaler is re-fitted inside every fold
print("best:", search.best_params_)
print(f"CV {search.best_score_:.3f}; final test {search.score(X_te, y_te):.3f}")
