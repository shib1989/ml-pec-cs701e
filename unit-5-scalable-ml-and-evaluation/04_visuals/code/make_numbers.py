"""make_numbers.py — every number used in Machine Learning (PEC-CS701E) Unit 5 decks, Lectures 40-46.
Writes u5_numbers.json next to this file. Real data only (scikit-learn bundled sets), except where a
slide says "simulated" (concept drift, federated phones) or "random numbers" (the leakage demo).
Hand-worked numbers are asserted here against the library result.
Run: python3 make_numbers.py
"""
import json, os, math, warnings
import numpy as np
from scipy import stats
from sklearn.datasets import load_breast_cancer, load_digits, load_diabetes, load_iris, load_wine
from sklearn.model_selection import (train_test_split, KFold, StratifiedKFold, LeaveOneOut, cross_val_score,
                                     GridSearchCV, RandomizedSearchCV, learning_curve, validation_curve)
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve, accuracy_score, precision_score, recall_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
import optuna

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
HERE = os.path.dirname(os.path.abspath(__file__))
N = {}
r2 = lambda v: round(float(v), 2)
r3 = lambda v: round(float(v), 3)

# ============================== L40 online learning ==============================
L = {}
# (a) batch vs mini-batch vs SGD paths: diabetes, one feature (bmi), both standardised; model y = w x + b
dia = load_diabetes()
x = dia.data[:, 2]; yv = dia.target
x = (x - x.mean()) / x.std(); yv = (yv - yv.mean()) / yv.std()
def loss(w, b): return float(np.mean((w * x + b - yv) ** 2) / 2)
def path(bs, lr, steps, seed=0):
    rng = np.random.default_rng(seed); w, b = -1.0, 1.5; P = [(w, b)]; order = rng.permutation(len(x)); k = 0
    for _ in range(steps):
        if bs >= len(x): idx = np.arange(len(x))
        else:
            if k + bs > len(x): order = rng.permutation(len(x)); k = 0
            idx = order[k:k + bs]; k += bs
        e = w * x[idx] + b - yv[idx]
        w -= lr * float(np.mean(e * x[idx])); b -= lr * float(np.mean(e))
        P.append((w, b))
    return P
wopt = float(np.sum(x * yv) / np.sum(x * x)); bopt = 0.0
L["paths"] = {"batch": path(len(x), 0.15, 25), "mini": path(32, 0.15, 25), "sgd": path(1, 0.15, 25)}
L["opt"] = [wopt, bopt]; L["n_dia"] = len(x)
L["loss_end"] = {k: r3(loss(*v[-1])) for k, v in L["paths"].items()}
L["loss_opt"] = r3(loss(wopt, bopt))
# hand SGD step on one real row (rounded to 2 decimals so it can be worked by hand)
i = int(np.argmin(np.abs(x - 1.0) + np.abs(yv - 1.5)))
xi, yi = r2(x[i]), r2(yv[i]); w0, b0, a = 0.0, 0.0, 0.1
yhat = w0 * xi + b0; err = yhat - yi; gw = err * xi; gb = err
w1 = w0 - a * gw; b1 = b0 - a * gb
L["hand"] = {"row": i, "x": xi, "y": yi, "alpha": a, "yhat": yhat, "err": r2(err), "gw": round(gw, 4), "gb": r2(gb),
             "w1": round(w1, 4), "b1": round(b1, 4)}
assert abs(w1 - 0.1 * xi * yi) < 1e-12 and abs(b1 - 0.1 * yi) < 1e-12

# (b) a stream of real digit images in batches of 50, SGDClassifier.partial_fit
dg = load_digits(); Xd = dg.data / 16.0; yd = dg.target
Xs, Xt, ys, yt = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)
BS = 50; nb = int(math.ceil(len(Xs) / BS))
clf = SGDClassifier(loss="log_loss", alpha=1e-4, average=True, random_state=0)   # averaged SGD: a smoother curve
acc = []
for k in range(nb):
    clf.partial_fit(Xs[k * BS:(k + 1) * BS], ys[k * BS:(k + 1) * BS], classes=np.arange(10))
    acc.append(r3(clf.score(Xt, yt)))
L["stream"] = {"n_stream": len(Xs), "n_test": len(Xt), "batch": BS, "n_batches": nb, "acc": acc}
# a full (all-at-once) model for comparison
full = SGDClassifier(loss="log_loss", alpha=1e-4, average=True, random_state=0, max_iter=1000, tol=1e-4).fit(Xs, ys)
L["stream"]["full_acc"] = r3(full.score(Xt, yt))

# (c) SIMULATED concept drift on the same digits: the question changes at batch 13
#     rule A: "is the digit 5 or more?"  -> rule B: "is the digit even?"
ruleA = lambda d: (d >= 5).astype(int); ruleB = lambda d: (d % 2 == 0).astype(int)
DRIFT = 13
live = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=0)
acc_live, acc_frozen, frozen = [], [], None
import copy
for k in range(nb):
    rule = ruleA if k < DRIFT else ruleB
    xb, db = Xs[k * BS:(k + 1) * BS], ys[k * BS:(k + 1) * BS]
    live.partial_fit(xb, rule(db), classes=[0, 1])
    if k == DRIFT - 1: frozen = copy.deepcopy(live)
    acc_live.append(r3(live.score(Xt, rule(yt))))
    acc_frozen.append(r3((frozen if frozen is not None else live).score(Xt, rule(yt))))
L["drift"] = {"at": DRIFT, "live": acc_live, "frozen": acc_frozen}

# (d) failure: the same stream sorted by digit (all 0s first, ... all 9s last)
o = np.argsort(ys, kind="stable"); Xo, yo = Xs[o], ys[o]
srt = SGDClassifier(loss="log_loss", alpha=1e-4, average=True, random_state=0)
for k in range(nb):
    srt.partial_fit(Xo[k * BS:(k + 1) * BS], yo[k * BS:(k + 1) * BS], classes=np.arange(10))
pred = srt.predict(Xt)
L["sorted"] = {"acc": r3(accuracy_score(yt, pred)), "pred_counts": np.bincount(pred, minlength=10).tolist(),
               "shuffled_acc": acc[-1]}
N["L40"] = L

# ============================== L41 distributed learning ==============================
L = {}
bc = load_breast_cancer(); Xc, yc = bc.data, 1 - bc.target   # 1 = malignant
rad = [r2(v) for v in Xc[:6, 0]]                                 # "mean radius" of the first 6 patients
W = [rad[:1], rad[1:3], rad[3:6]]                                # 3 workers hold 1, 2 and 3 rows
maps = [(round(sum(w), 2), len(w)) for w in W]
S_ = round(sum(m[0] for m in maps), 2); C_ = sum(m[1] for m in maps)
mean_true = S_ / C_
mean_of_means = sum(m[0] / m[1] for m in maps) / 3
assert abs(mean_true - np.mean(rad)) < 1e-9
L["mr"] = {"rad": rad, "workers": W, "maps": maps, "S": S_, "C": C_, "mean": r2(mean_true),
           "worker_means": [r2(m[0] / m[1]) for m in maps], "mean_of_means": r2(mean_of_means)}
# a gradient as map + reduce (logistic regression on all 569 rows, 4 unequal chunks)
Xz = StandardScaler().fit_transform(Xc); w = np.zeros(Xz.shape[1])
def part(Xp, yp): p = 1 / (1 + np.exp(-(Xp @ w))); return Xp.T @ (p - yp), len(yp)
parts = [part(Xz[a:b], yc[a:b]) for a, b in [(0, 100), (100, 250), (250, 400), (400, 569)]]
g_dist = sum(p[0] for p in parts) / sum(p[1] for p in parts)
g_full = part(Xz, yc)[0] / len(yc)
L["grad_maxdiff"] = float(np.max(np.abs(g_dist - g_full)))
assert L["grad_maxdiff"] < 1e-12

# SIMULATED federated averaging: 5 "phones" each hold a part of the digits training set
rng = np.random.default_rng(0); idx = rng.permutation(len(Xs)); phones = np.array_split(idx, 5)
def sgd_model(): return SGDClassifier(loss="log_loss", alpha=1e-4, random_state=0)
glob = sgd_model(); glob.partial_fit(Xs[:10], ys[:10], classes=np.arange(10))
glob.coef_[:] = 0; glob.intercept_[:] = 0
fed_acc = []
for rnd in range(10):
    coefs, ints, sizes = [], [], []
    for p in phones:
        m = copy.deepcopy(glob)
        m.partial_fit(Xs[p], ys[p])
        coefs.append(m.coef_.copy()); ints.append(m.intercept_.copy()); sizes.append(len(p))
    wts = np.array(sizes) / sum(sizes)
    glob.coef_ = sum(wt * c for wt, c in zip(wts, coefs)); glob.intercept_ = sum(wt * c for wt, c in zip(wts, ints))
    fed_acc.append(r3(glob.score(Xt, yt)))
alone = sgd_model()
for _ in range(10): alone.partial_fit(Xs[phones[0]], ys[phones[0]], classes=np.arange(10))
central = sgd_model()
for _ in range(10): central.partial_fit(Xs, ys, classes=np.arange(10))
L["fed"] = {"phones": 5, "rows_per_phone": [len(p) for p in phones], "rounds": 10, "acc": fed_acc,
            "alone": r3(alone.score(Xt, yt)), "central": r3(central.score(Xt, yt))}
N["L41"] = L

# ============================== L42 metrics ==============================
L = {}
FEAT = ["mean texture", "mean compactness"]   # a quick 2-measurement screen (makes real mistakes)
fi = [list(bc.feature_names).index(f) for f in FEAT]
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
m2 = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr[:, fi], ytr)
sc = m2.predict_proba(Xte[:, fi])[:, 1]
def cm_at(t, s=sc, yy=yte):
    p = (s >= t).astype(int)
    tp = int(((p == 1) & (yy == 1)).sum()); fp = int(((p == 1) & (yy == 0)).sum())
    fn = int(((p == 0) & (yy == 1)).sum()); tn = int(((p == 0) & (yy == 0)).sum())
    return tp, fp, fn, tn
tp, fp, fn, tn = cm_at(0.5)
pred = (sc >= 0.5).astype(int)
acc_ = (tp + tn) / len(yte); prec = tp / (tp + fp); rec = tp / (tp + fn); f1 = 2 * prec * rec / (prec + rec)
assert abs(acc_ - accuracy_score(yte, pred)) < 1e-12 and abs(prec - precision_score(yte, pred)) < 1e-12
assert abs(rec - recall_score(yte, pred)) < 1e-12 and abs(f1 - f1_score(yte, pred)) < 1e-12
cmx = confusion_matrix(yte, pred, labels=[1, 0])
assert cmx.tolist() == [[tp, fn], [fp, tn]]
auc = roc_auc_score(yte, sc)
L.update({"features": FEAT, "n_train": len(ytr), "n_test": len(yte), "pos_test": int(yte.sum()), "neg_test": int((1 - yte).sum()),
          "pos_all": int(yc.sum()), "neg_all": int((1 - yc).sum()),
          "tp": tp, "fp": fp, "fn": fn, "tn": tn, "acc": r3(acc_), "prec": r3(prec), "rec": r3(rec), "f1": r3(f1), "auc": r3(auc),
          "fpr05": r3(fp / (fp + tn))})
# full 30-feature model, for comparison
mf = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr)
L["auc_full"] = r3(roc_auc_score(yte, mf.predict_proba(Xte)[:, 1]))
# thresholds for the interactive check and the trade-off slide
L["thr"] = {}
for t in (0.3, 0.5, 0.7):
    a_, b_, c_, d_ = cm_at(t)
    L["thr"][str(t)] = {"tp": a_, "fp": b_, "fn": c_, "tn": d_, "prec": r3(a_ / (a_ + b_)) if a_ + b_ else None,
                        "rec": r3(a_ / (a_ + c_)), "fpr": r3(b_ / (b_ + d_))}
fpr_, tpr_, th_ = roc_curve(yte, sc)
L["roc"] = {"fpr": [r3(v) for v in fpr_], "tpr": [r3(v) for v in tpr_]}
L["scores"] = [round(float(v), 4) for v in sc]; L["labels"] = yte.astype(int).tolist()
# hand ROC/AUC on 8 test patients (4 malignant, 4 benign), chosen spread out over the score range
pos_i = np.where(yte == 1)[0]; neg_i = np.where(yte == 0)[0]
ps = pos_i[np.argsort(sc[pos_i])]; ns = neg_i[np.argsort(sc[neg_i])]
pick_p = ps[np.linspace(len(ps) * 0.15, len(ps) - 1, 4).astype(int)]
pick_n = ns[np.linspace(0, len(ns) * 0.9, 4).astype(int)]
eight = sorted([(r2(sc[k]), 1) for k in pick_p] + [(r2(sc[k]), 0) for k in pick_n], reverse=True)
s8 = np.array([e[0] for e in eight]); y8 = np.array([e[1] for e in eight])
assert len(set(s8.tolist())) == 8, "tie in the 8 hand scores"
pairs_ok = sum(1 for a8, la in eight for b8, lb in eight if la == 1 and lb == 0 and a8 > b8)
auc8 = pairs_ok / 16
assert abs(auc8 - roc_auc_score(y8, s8)) < 1e-12
L["eight"] = {"scores": s8.tolist(), "labels": y8.tolist(), "pairs_ok": pairs_ok, "auc": auc8}
# the accuracy trap: the lazy "always benign" model, on the real test set and on a 1-in-10 version (rows dropped)
L["lazy_acc"] = r3(L["neg_test"] / L["n_test"])
keep_pos = pos_i[:10]; sub = np.concatenate([neg_i, keep_pos])   # 90 benign + 10 malignant = 1 in 10
L["trap"] = {"n": len(sub), "pos": 10, "lazy_acc": r3((yte[sub] == 0).mean()), "lazy_rec": 0.0,
             "model_acc": r3(((sc[sub] >= 0.5).astype(int) == yte[sub]).mean()),
             "model_rec": r3(((sc[keep_pos] >= 0.5)).mean())}
N["L42"] = L

# ============================== L43 cross-validation ==============================
L = {}
pipe = make_pipeline(StandardScaler(), LogisticRegression())
# one split is luck: 50 different random 75/25 splits of the 2-measurement screen
accs = []
for s in range(50):
    a, b, c, d = train_test_split(Xc[:, fi], yc, test_size=0.25, stratify=yc, random_state=s)
    accs.append(r3(make_pipeline(StandardScaler(), LogisticRegression()).fit(a, c).score(b, d)))
L["splits"] = {"acc": accs, "min": min(accs), "max": max(accs)}
# 5-fold stratified on the same screen
skf = StratifiedKFold(5, shuffle=True, random_state=0)
f5 = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), Xc[:, fi], yc, cv=skf)
f5r = [r3(v) for v in f5]
mu = sum(f5r) / 5; sd = math.sqrt(sum((v - mu) ** 2 for v in f5r) / 5)
assert abs(mu - f5.mean()) < 0.002 and abs(sd - f5.std()) < 0.002
L["k5"] = {"scores": f5r, "mean": r3(mu), "std": r3(sd), "fold_sizes": [len(te) for _, te in skf.split(Xc, yc)]}
# iris is stored sorted by class: plain KFold without shuffling fails
ir = load_iris(); Xi, yi_ = ir.data, ir.target
kf = KFold(3); plain = cross_val_score(KNeighborsClassifier(5), Xi, yi_, cv=kf)
L["iris_plain"] = [r3(v) for v in plain]
L["iris_plain_test_classes"] = [sorted(set(yi_[te].tolist())) for _, te in kf.split(Xi)]
L["iris_plain_train_classes"] = [sorted(set(yi_[tr].tolist())) for tr, _ in kf.split(Xi)]
sk3 = StratifiedKFold(3, shuffle=True, random_state=0)
strat = cross_val_score(KNeighborsClassifier(5), Xi, yi_, cv=sk3)
L["iris_strat"] = [r3(v) for v in strat]
L["iris_strat_counts"] = [np.bincount(yi_[te], minlength=3).tolist() for _, te in sk3.split(Xi, yi_)]
# leave-one-out on iris (150 fits)
loo = cross_val_score(KNeighborsClassifier(5), Xi, yi_, cv=LeaveOneOut())
L["loo"] = {"fits": len(loo), "mean": r3(loo.mean()), "wrong": int((loo == 0).sum())}
# nested CV: SVC on all 30 cancer measurements
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}
inner = StratifiedKFold(5, shuffle=True, random_state=1); outer = StratifiedKFold(5, shuffle=True, random_state=2)
gs = GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=inner)
gs.fit(Xc, yc)
nested = cross_val_score(GridSearchCV(make_pipeline(StandardScaler(), SVC()), grid, cv=inner), Xc, yc, cv=outer)
L["nested"] = {"non_nested_best": r3(gs.best_score_), "nested_mean": r3(nested.mean()), "nested_std": r3(nested.std()),
               "nested_scores": [r3(v) for v in nested], "best": {k.split("__")[1]: v for k, v in gs.best_params_.items()},
               "fits": 5 * (16 * 5 + 1)}
N["L43"] = L

# ============================== L44 tuning ==============================
L = {}
Xa, Xb, ya, yb = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
Cs = [0.1, 1, 10, 100]; Gs = [0.001, 0.01, 0.1, 1]
g = GridSearchCV(make_pipeline(StandardScaler(), SVC()), {"svc__C": Cs, "svc__gamma": Gs}, cv=cv5).fit(Xa, ya)
heat = g.cv_results_["mean_test_score"].reshape(len(Cs), len(Gs))  # rows C, cols gamma (sorted param order)
L["grid"] = {"C": Cs, "gamma": Gs, "heat": [[r3(v) for v in row] for row in heat], "best": {k.split("__")[1]: v for k, v in g.best_params_.items()},
             "best_score": r3(g.best_score_), "fits": len(Cs) * len(Gs) * 5, "test": r3(g.score(Xb, yb))}
grid_order = [r3(v) for v in g.cv_results_["mean_test_score"]]
# random search, 16 tries from log-uniform ranges
r = RandomizedSearchCV(make_pipeline(StandardScaler(), SVC()),
                       {"svc__C": stats.loguniform(0.01, 1000), "svc__gamma": stats.loguniform(1e-4, 10)},
                       n_iter=16, cv=cv5, random_state=0).fit(Xa, ya)
L["random"] = {"C": [float(v) for v in r.cv_results_["param_svc__C"]], "gamma": [float(v) for v in r.cv_results_["param_svc__gamma"]],
               "score": [r3(v) for v in r.cv_results_["mean_test_score"]],
               "best": {k.split("__")[1]: float(v) for k, v in r.best_params_.items()}, "best_score": r3(r.best_score_), "test": r3(r.score(Xb, yb))}
# Bayesian optimisation with Optuna (TPE), 16 trials, seeded
def objective(trial):
    C = trial.suggest_float("C", 0.01, 1000, log=True); gm = trial.suggest_float("gamma", 1e-4, 10, log=True)
    return cross_val_score(make_pipeline(StandardScaler(), SVC(C=C, gamma=gm)), Xa, ya, cv=cv5).mean()
st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
st.optimize(objective, n_trials=16)
o_sc = [r3(t.value) for t in st.trials]
mf_ = make_pipeline(StandardScaler(), SVC(**st.best_params)).fit(Xa, ya)
L["optuna"] = {"C": [t.params["C"] for t in st.trials], "gamma": [t.params["gamma"] for t in st.trials], "score": o_sc,
               "best": st.best_params, "best_score": r3(st.best_value), "test": r3(mf_.score(Xb, yb))}
def bsf(v):
    out, b = [], -1
    for s in v: b = max(b, s); out.append(b)
    return out
assert L["optuna"]["score"][:10] == L["random"]["score"][:10]   # same seed: the same 10 random first tries
WASTE = 0.7
L["waste"] = {"random_last6": sum(v < WASTE for v in L["random"]["score"][10:]), "optuna_last6": sum(v < WASTE for v in o_sc[10:]),
              "first10": sum(v < WASTE for v in o_sc[:10]), "lazy": min(o_sc)}
L["race"] = {"grid": bsf(grid_order), "random": bsf(L["random"]["score"]), "optuna": bsf(o_sc)}
L["big_grid"] = {"settings": 3, "values": 10, "combos": 10 ** 3, "fits": 10 ** 3 * 5}
L["default"] = {"cv": r3(cross_val_score(make_pipeline(StandardScaler(), SVC()), Xa, ya, cv=cv5).mean())}
N["L44"] = L

# ============================== L45 model selection ==============================
L = {}
sizes = np.linspace(0.1, 1.0, 8)
ts, tr_s, va_s = learning_curve(SVC(), Xd, yd, train_sizes=sizes, cv=StratifiedKFold(5, shuffle=True, random_state=0))
L["lc"] = {"sizes": ts.tolist(), "train": [r3(v) for v in tr_s.mean(1)], "val": [r3(v) for v in va_s.mean(1)]}
ts2, tr2, va2 = learning_curve(GaussianNB(), Xd, yd, train_sizes=sizes, cv=StratifiedKFold(5, shuffle=True, random_state=0))
ts3, tr3, va3 = learning_curve(DecisionTreeClassifier(random_state=0), Xd, yd, train_sizes=sizes, cv=StratifiedKFold(5, shuffle=True, random_state=0))
L["lc_nb"] = {"sizes": ts2.tolist(), "train": [r3(v) for v in tr2.mean(1)], "val": [r3(v) for v in va2.mean(1)]}
L["lc_tree"] = {"sizes": ts3.tolist(), "train": [r3(v) for v in tr3.mean(1)], "val": [r3(v) for v in va3.mean(1)]}
depths = list(range(1, 13))
vtr, vva = validation_curve(DecisionTreeClassifier(random_state=0), Xc, yc, param_name="max_depth", param_range=depths,
                            cv=StratifiedKFold(5, shuffle=True, random_state=0))
vm = vva.mean(1)
L["vc"] = {"depth": depths, "train": [r3(v) for v in vtr.mean(1)], "val": [r3(v) for v in vm], "best_depth": depths[int(np.argmax(vm))]}
# paired t-test over the same 5 folds: logistic regression vs decision tree (depth 3), all 30 cancer measurements
f5c = StratifiedKFold(5, shuffle=True, random_state=0)
A = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), Xc, yc, cv=f5c)
Bm = cross_val_score(DecisionTreeClassifier(max_depth=3, random_state=0), Xc, yc, cv=f5c)
Ar = [r3(v) for v in A]; Br = [r3(v) for v in Bm]
dd = [round(a - b, 3) for a, b in zip(Ar, Br)]
dm = sum(dd) / 5; dsd = math.sqrt(sum((v - dm) ** 2 for v in dd) / 4); tval = dm / (dsd / math.sqrt(5))
tt = stats.ttest_rel(Ar, Br)
assert abs(tval - tt.statistic) < 1e-6
L["ttest"] = {"A": Ar, "B": Br, "d": dd, "dmean": round(dm, 4), "dsd": round(dsd, 4), "t": r2(tval), "p": r3(tt.pvalue),
              "tcrit": r2(stats.t.ppf(0.975, 4))}
# McNemar on one test set (the L42/L44 split, 143 patients): logistic regression vs decision tree (depth 3)
pa = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xa, ya).predict(Xb) == yb
pb = DecisionTreeClassifier(max_depth=3, random_state=0).fit(Xa, ya).predict(Xb) == yb
both = int((pa & pb).sum()); only_a = int((pa & ~pb).sum()); only_b = int((~pa & pb).sum()); none_ = int((~pa & ~pb).sum())
chi = (abs(only_a - only_b) - 1) ** 2 / (only_a + only_b)
pch = 1 - stats.chi2.cdf(chi, 1)
mc = mcnemar([[both, only_a], [only_b, none_]], exact=False, correction=True)
assert abs(chi - mc.statistic) < 1e-9 and abs(pch - mc.pvalue) < 1e-9
L["mcnemar"] = {"both": both, "only_a": only_a, "only_b": only_b, "none": none_, "chi2": r2(chi), "p": r3(pch),
                "acc_a": r3(pa.mean()), "acc_b": r3(pb.mean()), "n": len(yb), "crit": r2(stats.chi2.ppf(0.95, 1))}
N["L45"] = L

# ============================== L46 pipeline ==============================
L = {}
Xp, Xq, yp, yq = train_test_split(Xc, yc, test_size=0.2, stratify=yc, random_state=42)
pp = Pipeline([("scale", StandardScaler()), ("model", SVC())])
gp = GridSearchCV(pp, {"model__C": [0.1, 1, 10], "model__gamma": [0.001, 0.01, 0.1]}, cv=StratifiedKFold(5, shuffle=True, random_state=0)).fit(Xp, yp)
L["e2e"] = {"n_train": len(yp), "n_test": len(yq), "best": {k.split("__")[1]: v for k, v in gp.best_params_.items()},
            "cv": r3(gp.best_score_), "test": r3(gp.score(Xq, yq))}
# leakage demo with RANDOM numbers (no real signal): pick 20 "best" of 5,000 columns using ALL rows, then CV
rg = np.random.default_rng(0); Xn = rg.normal(size=(100, 5000)); yn = rg.integers(0, 2, 100)
cvn = StratifiedKFold(5, shuffle=True, random_state=0)
Xsel = SelectKBest(f_classif, k=20).fit_transform(Xn, yn)
leak = cross_val_score(LogisticRegression(), Xsel, yn, cv=cvn).mean()
safe = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression()), Xn, yn, cv=cvn).mean()
L["leak"] = {"rows": 100, "cols": 5000, "k": 20, "leak": r3(leak), "safe": r3(safe)}
N["L46"] = L

json.dump(N, open(os.path.join(HERE, "u5_numbers.json"), "w"), indent=1)
print("wrote u5_numbers.json")
for k in N:
    small = {a: b for a, b in N[k].items() if a not in ("scores", "labels", "paths", "roc")}
    print(k, json.dumps(small)[:1500])
