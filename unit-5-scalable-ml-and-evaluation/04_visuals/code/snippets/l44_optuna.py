import optuna; from optuna.samplers import TPESampler
from sklearn.datasets import load_breast_cancer; from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
X, y = load_breast_cancer(return_X_y=True); y = 1 - y
X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
def objective(trial):            # one try = one (C, gamma), scored by 5-fold CV
    C = trial.suggest_float("C", 0.01, 1000, log=True)
    g = trial.suggest_float("gamma", 1e-4, 10, log=True)
    model = make_pipeline(StandardScaler(), SVC(C=C, gamma=g))
    return cross_val_score(model, X_a, y_a, cv=cv5).mean()
study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=0))
study.optimize(objective, n_trials=16)           # 16 tries, like the 4 x 4 grid
print({k: round(v, 5) for k, v in study.best_params.items()}, round(study.best_value, 3))
