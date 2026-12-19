"""v2_numbers.py — numbers for the v2 "It fails here → use this instead" slides of Unit 3 (Lectures 21-29).
Every experiment is run here with scikit-learn on real bundled data where possible; synthetic shapes are marked
"synthetic" in the json and on the slides. Output: v2_numbers.json (read by make_figs_v2.py and make_slides.js).
Run: python3 v2_numbers.py   (about 1 minute on one CPU)
"""
import json, os, time, warnings
import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_iris, make_moons, make_blobs, load_breast_cancer, load_digits
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import cross_val_score, StratifiedKFold, StratifiedShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.decomposition import PCA
from sklearn.manifold import Isomap
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
r = lambda v, d=3: round(float(v), d)
N = {}

# L21: one random start can get stuck; k-means++ with 10 restarts always finds the best (real iris, all 150 flowers, 4 measurements)
X, y = load_iris(return_X_y=True)
J1 = [KMeans(3, init="random", n_init=1, random_state=s).fit(X).inertia_ for s in range(50)]
J10 = [KMeans(3, init="k-means++", n_init=10, random_state=s).fit(X).inertia_ for s in range(50)]
best = min(J1 + J10)
stuck = [j for j in J1 if j > best + 1]
N["L21"] = {"runs": 50, "J1": [r(j, 2) for j in J1], "J10": [r(j, 2) for j in J10], "best": r(best, 2),
            "worst1": r(max(J1), 2), "stuck": len(stuck), "worst10": r(max(J10), 2)}
assert max(J10) - best < 1e-6 and len(stuck) > 0

# L22: two bent moons (synthetic): K-Means cuts straight; single linkage (Lecture 23) follows the shape
Xm, ym = make_moons(300, noise=0.06, random_state=0)   # same moons as u3_numbers.py (Lecture 22 limits picture)
acc = lambda a, b: max(np.mean(a == b), np.mean(a != b))
km = KMeans(2, n_init=10, random_state=0).fit_predict(Xm)
sl = AgglomerativeClustering(2, linkage="single").fit_predict(Xm)
N["L22"] = {"X": np.round(Xm, 3).tolist(), "y": ym.tolist(), "km": km.tolist(), "sl": sl.tolist(),
            "km_acc": r(acc(km, ym)), "sl_acc": r(acc(sl, ym)), "km_ari": r(adjusted_rand_score(ym, km)), "sl_ari": r(adjusted_rand_score(ym, sl))}

# L23: hierarchical (Ward) time grows fast with n; K-Means stays quick, same quality (synthetic 4-blob data)
T = {"n": [], "hier": [], "km": [], "hier_ari": [], "km_ari": []}
for n in [2000, 4000, 8000, 16000]:
    Xb, yb = make_blobs(n, centers=4, cluster_std=1.0, random_state=1)
    t = time.time(); a = AgglomerativeClustering(4, linkage="ward").fit_predict(Xb); th = time.time() - t
    t = time.time(); k = KMeans(4, n_init=10, random_state=0).fit_predict(Xb); tk = time.time() - t
    T["n"].append(n); T["hier"].append(r(th, 2)); T["km"].append(r(tk, 3))
    T["hier_ari"].append(r(adjusted_rand_score(yb, a), 2)); T["km_ari"].append(r(adjusted_rand_score(yb, k), 2))
T["pairs_16000"] = 16000 * 15999 // 2
N["L23"] = T

# L24: KNN drowns in useless columns; select the useful columns first (real breast cancer + 300 random columns)
Xc, yc = load_breast_cancer(return_X_y=True)
rng = np.random.default_rng(0); Xn = np.hstack([Xc, rng.normal(size=(len(Xc), 300))])
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
knn = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5))
N["L24"] = {"n_noise": 300, "real": r(cross_val_score(knn(), Xc, yc, cv=cv5).mean()),
            "noisy": r(cross_val_score(knn(), Xn, yc, cv=cv5).mean()),
            "select": r(cross_val_score(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=10), KNeighborsClassifier(5)), Xn, yc, cv=cv5).mean()),
            "k": 10}

# L25: a curved shape (synthetic arc): PCA's straight line folds the ends together; a non-linear method keeps the order
rng = np.random.default_rng(0); t = np.sort(rng.uniform(0, 1.75 * np.pi, 200))
Xa = np.c_[np.cos(t), np.sin(t)] + rng.normal(0, 0.04, (200, 2))
p = PCA(1).fit(Xa); zp = p.transform(Xa)[:, 0]
zi = Isomap(n_neighbors=10, n_components=1).fit_transform(Xa)[:, 0]
N["L25"] = {"X": np.round(Xa, 3).tolist(), "t": np.round(t, 3).tolist(), "zp": np.round(zp, 3).tolist(), "zi": np.round(zi, 3).tolist(),
            "pc1_dir": np.round(p.components_[0], 3).tolist(), "mean": np.round(p.mean_, 3).tolist(),
            "kept": r(p.explained_variance_ratio_[0]), "rho_pca": r(abs(spearmanr(zp, t)[0])), "rho_nl": r(abs(spearmanr(zi, t)[0]))}

# L26: the label hides in a small-spread direction (synthetic): PCA keeps the big spread and loses the label;
# selecting the column linked to the label (Lecture 24) keeps it
rng = np.random.default_rng(0); n = 400; yl = rng.integers(0, 2, n); f = rng.normal(0, 1, n)
X4 = np.c_[f + rng.normal(0, .2, n), f + rng.normal(0, .2, n), f + rng.normal(0, .2, n), (2 * yl - 1) + rng.normal(0, .5, n)]
pr = PCA().fit(StandardScaler().fit_transform(X4)).explained_variance_ratio_
N["L26"] = {"n": n, "ratio": np.round(pr, 3).tolist(),
            "pca1": r(cross_val_score(make_pipeline(StandardScaler(), PCA(1), LogisticRegression()), X4, yl, cv=cv5).mean()),
            "sel1": r(cross_val_score(make_pipeline(StandardScaler(), SelectKBest(f_classif, k=1), LogisticRegression()), X4, yl, cv=cv5).mean())}

# L27: one deep tree wobbles from split to split; bagging 100 trees is higher and steadier (real breast cancer, 30 splits)
ss30 = StratifiedShuffleSplit(30, test_size=0.3, random_state=0)
tree = cross_val_score(DecisionTreeClassifier(random_state=0), Xc, yc, cv=ss30)
bag = cross_val_score(BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0), Xc, yc, cv=ss30)
N["L27"] = {"splits": 30, "tree": np.round(tree, 3).tolist(), "bag": np.round(bag, 3).tolist(),
            "tree_mean": r(tree.mean()), "bag_mean": r(bag.mean()), "tree_min": r(tree.min()), "bag_min": r(bag.min()),
            "tree_max": r(tree.max()), "bag_max": r(bag.max()), "bag_wins": int((bag > tree).sum())}

# L28: bagged trees look alike; a random forest's trees differ more and win (real digits, 10 splits)
Xd, yd = load_digits(return_X_y=True)
ss10 = StratifiedShuffleSplit(10, test_size=0.3, random_state=0)
b10 = cross_val_score(BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0), Xd, yd, cv=ss10)
f10 = cross_val_score(RandomForestClassifier(200, random_state=0), Xd, yd, cv=ss10)
Xtr, Xte, ytr, yte = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)
bg = BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=0).fit(Xtr, ytr)
rf = RandomForestClassifier(200, random_state=0).fit(Xtr, ytr)
def agree(P):
    m = [np.mean(P[i] == P[j]) for i in range(len(P)) for j in range(i + 1, len(P))]
    return float(np.mean(m))
Pb = np.array([e.predict(Xte[:, fe]) for e, fe in zip(bg.estimators_[:50], bg.estimators_features_[:50])])
Pr = np.array([e.predict(Xte) for e in rf.estimators_[:50]])
N["L28"] = {"bag": np.round(b10, 3).tolist(), "rf": np.round(f10, 3).tolist(), "bag_mean": r(b10.mean()), "rf_mean": r(f10.mean()),
            "rf_wins": int((f10 > b10).sum()), "splits": 10, "agree_bag": r(agree(Pb)), "agree_rf": r(agree(Pr)), "n": int(len(yd))}

# L29: bagging cannot fix a too-simple model (stumps, high bias) — boosting can; but on noisy labels boosting chases
# the noise and bagging-style forests win (real breast cancer, 10 splits; 20% of TRAINING labels flipped on purpose)
stump = lambda: DecisionTreeClassifier(max_depth=1)
cl = {k: cross_val_score(m, Xc, yc, cv=StratifiedShuffleSplit(10, test_size=0.3, random_state=0)).mean() for k, m in
      [("stump", stump()), ("bag", BaggingClassifier(stump(), n_estimators=200, random_state=0)),
       ("ada", AdaBoostClassifier(stump(), n_estimators=200, random_state=0))]}
nz = {"rf": [], "gb": [], "ada": []}
for k, (tr, te) in enumerate(StratifiedShuffleSplit(10, test_size=0.3, random_state=0).split(Xc, yc)):
    rn = np.random.default_rng(k); yn = yc[tr].copy(); fl = rn.random(len(tr)) < 0.2; yn[fl] = 1 - yn[fl]
    nz["rf"].append(RandomForestClassifier(300, random_state=0).fit(Xc[tr], yn).score(Xc[te], yc[te]))
    nz["gb"].append(GradientBoostingClassifier(n_estimators=500, max_depth=3, random_state=0).fit(Xc[tr], yn).score(Xc[te], yc[te]))
    nz["ada"].append(AdaBoostClassifier(stump(), n_estimators=200, random_state=0).fit(Xc[tr], yn).score(Xc[te], yc[te]))
N["L29"] = {"clean": {k: r(v) for k, v in cl.items()}, "noisy": {k: r(np.mean(v)) for k, v in nz.items()}, "flip": 0.2, "splits": 10}
assert N["L29"]["clean"]["ada"] > N["L29"]["clean"]["bag"] and N["L29"]["noisy"]["rf"] > N["L29"]["noisy"]["gb"]

json.dump(N, open(os.path.join(HERE, "v2_numbers.json"), "w"), indent=1)
for k, v in N.items(): print(k, {a: b for a, b in v.items() if not isinstance(b, list)})
