"""v2_numbers.py — numbers for the v2 additions to Unit 5 (Lectures 40-46): confusion-matrix pictures and loss vs
error (L42), "It fails here → use this instead" experiments (L43, L44, L45). Real scikit-learn data throughout.
Reads u5_numbers.json (the L42 test scores), writes v2_numbers.json. Run: python3 v2_numbers.py  (about 30 s)
"""
import json, os, time, warnings
import numpy as np
import optuna
from scipy import stats
from scipy.stats import randint
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_score, GridSearchCV, RandomizedSearchCV,
                                     train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import log_loss, recall_score
warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
HERE = os.path.dirname(os.path.abspath(__file__))
U = json.load(open(os.path.join(HERE, "u5_numbers.json")))
r = lambda v, d=3: round(float(v), d)
N = {}
bc = load_breast_cancer(); X, y = bc.data, 1 - bc.target          # 1 = malignant, as in Lecture 42

# ---------- L42: loss vs error on the same 143 test patients (the 2-measurement screen of Lecture 42)
sc = np.array(U["L42"]["scores"]); yt = np.array(U["L42"]["labels"])
assert len(sc) == U["L42"]["n_test"]
def per_loss(p, t): return -np.log(p) if t == 1 else -np.log(1 - p)
ll = log_loss(yt, sc)
L = {"logloss": r(ll), "thr": {}}
for t in (0.3, 0.5, 0.7):
    pred = (sc >= t).astype(int)
    L["thr"][str(t)] = {"error": r(np.mean(pred != yt)), "logloss": r(ll)}   # log loss does not depend on the threshold
assert abs(L["thr"]["0.5"]["error"] - (1 - U["L42"]["acc"])) < 2e-3
# three real malignant patients: sure and right, just right, wrong
mal = np.where(yt == 1)[0]
def near(target): return int(mal[np.argmin(np.abs(sc[mal] - target))])
pick = [near(0.97), near(0.55), near(0.30)]
L["three"] = [{"row": i, "p": r(sc[i], 2), "y": 1, "said": "malignant" if sc[i] >= 0.5 else "benign",
               "error": int((sc[i] >= 0.5) != 1), "loss": r(per_loss(round(sc[i], 2), 1), 2)} for i in pick]
N["L42"] = L

# ---------- L43: plain k-fold on rare positives (real breast cancer, malignant made rare: 20 of 377)
pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
rng = np.random.default_rng(0); keep = np.concatenate([neg, rng.choice(pos, 20, replace=False)])
Xi, yi = X[keep], y[keep]
model = make_pipeline(StandardScaler(), LogisticRegression())
zero, total = 0, 0
for s in range(20):
    for tr, te in KFold(10, shuffle=True, random_state=s).split(Xi):
        zero += int(yi[te].sum() == 0); total += 1
seed = next(s for s in range(100) if any(yi[te].sum() == 0 for _, te in KFold(10, shuffle=True, random_state=s).split(Xi)))
def folds(cv):
    cnt, rec = [], []
    for tr, te in cv.split(Xi, yi):
        cnt.append(int(yi[te].sum()))
        rec.append(None if yi[te].sum() == 0 else r(recall_score(yi[te], model.fit(Xi[tr], yi[tr]).predict(Xi[te])), 2))
    return cnt, rec
pc, pr = folds(KFold(10, shuffle=True, random_state=seed)); scnt, srec = folds(StratifiedKFold(10, shuffle=True, random_state=seed))
N["L43"] = {"n": int(len(yi)), "pos": int(yi.sum()), "k": 10, "seed": seed, "plain_cnt": pc, "plain_rec": pr,
            "strat_cnt": scnt, "strat_rec": srec, "zero_folds": zero, "all_folds": total}
assert 0 in pc and min(scnt) == max(scnt) == 2

# ---------- L44: a 4-knob grid explodes; random search and Optuna get almost the same score in a fraction of the time
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
grid = {"max_depth": [2, 3, 4, 5, 6, 8, None], "min_samples_split": [2, 5, 10, 20, 40, 80],
        "min_samples_leaf": [1, 2, 4, 8, 16, 32], "criterion": ["gini", "entropy", "log_loss"]}
t = time.time(); g = GridSearchCV(DecisionTreeClassifier(random_state=0), grid, cv=cv).fit(Xtr, ytr); tg = time.time() - t
dist = {"max_depth": grid["max_depth"], "min_samples_split": randint(2, 81), "min_samples_leaf": randint(1, 33), "criterion": grid["criterion"]}
t = time.time(); rs = RandomizedSearchCV(DecisionTreeClassifier(random_state=0), dist, n_iter=40, cv=cv, random_state=0).fit(Xtr, ytr); tr_ = time.time() - t
def obj(tr):
    p = dict(max_depth=tr.suggest_categorical("max_depth", grid["max_depth"]), min_samples_split=tr.suggest_int("min_samples_split", 2, 80),
             min_samples_leaf=tr.suggest_int("min_samples_leaf", 1, 32), criterion=tr.suggest_categorical("criterion", grid["criterion"]))
    return cross_val_score(DecisionTreeClassifier(random_state=0, **p), Xtr, ytr, cv=cv).mean()
t = time.time(); st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)); st.optimize(obj, 40); to = time.time() - t
ob = DecisionTreeClassifier(random_state=0, **st.best_params).fit(Xtr, ytr)
n_set = len(g.cv_results_["params"])
N["L44"] = {"knobs": 4, "values": [len(v) for v in grid.values()], "settings": n_set, "fits": n_set * 5,
            "grid": {"tries": n_set, "cv": r(g.best_score_), "test": r(g.score(Xte, yte)), "sec": r(tg, 1)},
            "random": {"tries": 40, "cv": r(rs.best_score_), "test": r(rs.score(Xte, yte)), "sec": r(tr_, 1)},
            "optuna": {"tries": 40, "cv": r(st.best_value), "test": r(ob.score(Xte, yte)), "sec": r(to, 1)}}

# ---------- L45: one split picks a "winner" by luck; repeated CV + a paired t-test says "no real difference"
A = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)); B = lambda: RandomForestClassifier(200, random_state=0)
a_s, b_s = [], []
for s in range(50):
    a, b, c, d = train_test_split(X, y, test_size=0.25, stratify=y, random_state=s)
    a_s.append(A().fit(a, c).score(b, d)); b_s.append(B().fit(a, c).score(b, d))
a_s, b_s = np.array(a_s), np.array(b_s)
fa, fb = [], []
for tr, te in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y):
    fa.append(A().fit(X[tr], y[tr]).score(X[te], y[te])); fb.append(B().fit(X[tr], y[tr]).score(X[te], y[te]))
tt = stats.ttest_rel(fa, fb)
N["L45"] = {"splits": 50, "a_name": "KNN", "b_name": "random forest", "a": np.round(a_s, 3).tolist(), "b": np.round(b_s, 3).tolist(),
            "a_wins": int((a_s > b_s).sum()), "b_wins": int((b_s > a_s).sum()), "ties": int((a_s == b_s).sum()),
            "a_mean": r(a_s.mean()), "b_mean": r(b_s.mean()), "cv_a": r(np.mean(fa)), "cv_b": r(np.mean(fb)),
            "t": r(tt.statistic, 2), "p": r(tt.pvalue, 3), "k": 10}
assert N["L45"]["p"] > 0.05

json.dump(N, open(os.path.join(HERE, "v2_numbers.json"), "w"), indent=1)
for k, v in N.items(): print(k, json.dumps(v)[:700])
