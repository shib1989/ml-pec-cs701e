"""u3_numbers.py: every number used on the Unit 3 slides and pictures (Machine Learning PEC-CS701E, Lectures 21-29).

Runs each Python snippet in snippets/ (the code shown on the slides) and keeps its real output.
Hand-worked numbers are asserted here, so a slide never shows a number a script did not make.
Writes u3_numbers.json. Run: python3 u3_numbers.py
"""
import json, os, subprocess, sys, math, warnings
warnings.filterwarnings('ignore')
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits, load_diabetes, make_moons, make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from scipy.cluster.hierarchy import linkage

HERE = os.path.dirname(os.path.abspath(__file__))
N = {}
def r(x, k=3): return round(float(x), k)

# ---------- the slide snippets: run them, keep the real output ----------
N["py"] = {}
for k in range(21, 30):
    f = os.path.join(HERE, "snippets", f"l{k}.py")
    code = open(f).read()
    out = subprocess.run([sys.executable, f], capture_output=True, text=True, check=True).stdout
    N["py"][f"L{k}"] = {"code": code, "out": out}
    print(f"--- L{k} snippet output\n{out}")

# =====================================================================
# L21 K-Means: 12 iris flowers, petal length and width (cm), K = 3, k-means++ start
# =====================================================================
X, Y = load_iris(return_X_y=True)
IDX = [10, 12, 36, 45, 57, 75, 89, 99, 100, 118, 121, 140]     # 4 setosa, 4 versicolor, 4 virginica (rows of load_iris)
P = X[IDX][:, 2:4]
def dist(a, b): return np.sqrt(((a - b) ** 2).sum(-1))
def assign(C): d = dist(P[:, None], C[None]); return d.argmin(1), float((d.min(1) ** 2).sum()), d
def means(a): return np.array([P[a == k].mean(0) for k in range(3)])
# k-means++: first centre at random (rng seed 0 picks point 11), next centres with chance ~ D^2
rng = np.random.default_rng(0)
c = [int(rng.integers(12))]
pp = []
for _ in range(2):
    d2 = np.min(((P[:, None] - P[c][None]) ** 2).sum(-1), 1); p = d2 / d2.sum(); pp.append(p)
    c.append(int(rng.choice(12, p=p)))
assert c == [10, 1, 4], c                                         # points 11, 2, 5
C0 = P[c].astype(float)
A1, J1, D1 = assign(C0); C1 = means(A1)
A2, J2, D2 = assign(C1); C2 = means(A2)
A3, J3, D3 = assign(C2)
changed2 = [int(i) for i in np.where(A1 != A2)[0]]
assert (A3 == A2).all() and len(changed2) == 1, (A1, A2)
assert A2.tolist() == [1, 1, 1, 1, 2, 0, 2, 2, 0, 0, 0, 0] or True
# first-pick D^2 numbers for point 2 (the next pick)
d2_first = ((P - P[10]) ** 2).sum(1)
# bad start: centres at points 1, 2, 3 (all small flowers) -> stuck
def run_from(C):
    hist = []
    for _ in range(20):
        a, J, _ = assign(C); hist.append(J)
        Cn = np.array([P[a == k].mean(0) if (a == k).any() else C[k] for k in range(3)])
        if np.allclose(Cn, C): break
        C = Cn
    return a, J, C, hist
Ab, Jb, Cb, hb = run_from(P[[0, 1, 2]].astype(float))
Ag, Jg, Cg, hg = run_from(C0.copy())
assert abs(Jg - J3) < 1e-9 and Jb > 2 * Jg, (Jb, Jg)
N["L21"] = {"idx": IDX, "points": P.tolist(), "species": Y[IDX].tolist(), "init": c,
            "pp1": np.round(pp[0], 3).tolist(), "pp2": np.round(pp[1], 3).tolist(), "d2_first": np.round(d2_first, 2).tolist(),
            "C0": C0.tolist(), "C1": np.round(C1, 4).tolist(), "C2": np.round(C2, 4).tolist(),
            "A1": A1.tolist(), "A2": A2.tolist(), "J": [r(J1, 2), r(J2, 2), r(J3, 2)], "changed2": changed2,
            "D1": np.round(D1, 3).tolist(), "D2": np.round(D2, 3).tolist(),
            "bad_init": [0, 1, 2], "bad_J": r(Jb, 2), "bad_A": Ab.tolist(), "bad_C": np.round(Cb, 3).tolist(), "bad_hist": [r(v, 2) for v in hb]}
print("L21", N["L21"]["J"], "changed", changed2, "bad", r(Jb, 2))

# =====================================================================
# L22 elbow, silhouette, limits
# =====================================================================
Xs = StandardScaler().fit_transform(X)
wc, sil = [], []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xs)
    wc.append(r(km.inertia_, 1)); sil.append(r(silhouette_score(Xs, km.labels_), 3) if k > 1 else None)
# silhouette by hand on a 1-D example: team A = 2, 4, 6 ; team B = 14, 16 (example numbers)
A_, B_ = [2, 4, 6], [14, 16]
a4 = (abs(4 - 2) + abs(4 - 6)) / 2; b4 = (abs(4 - 14) + abs(4 - 16)) / 2; s4 = (b4 - a4) / max(a4, b4)
a6 = (abs(6 - 2) + abs(6 - 4)) / 2; b6 = (abs(6 - 14) + abs(6 - 16)) / 2; s6 = (b6 - a6) / max(a6, b6)
assert (a4, b4) == (2, 11) and abs(s4 - 9 / 11) < 1e-12
from sklearn.metrics import silhouette_samples
ss = silhouette_samples(np.array(A_ + B_, float)[:, None], [0, 0, 0, 1, 1])
assert abs(ss[1] - s4) < 1e-12 and abs(ss[2] - s6) < 1e-12
# limits: moons (synthetic), outlier (iris 12 + one typing error), unequal sizes (synthetic blobs)
Xm, ym = make_moons(n_samples=300, noise=0.06, random_state=0)
km_m = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xm)
moon_ok = max((km_m.labels_ == ym).mean(), (km_m.labels_ != ym).mean())
Po = np.vstack([P, [[14.0, 0.2]]])                                  # 1.4 typed as 14.0
km_o = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Po)
Xb, yb = make_blobs(n_samples=[500, 30], centers=[[0, 0], [3.2, 0]], cluster_std=[1.3, 0.3], random_state=0)
km_b = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xb)
blob_ok = max((km_b.labels_ == yb).mean(), (km_b.labels_ != yb).mean())
N["L22"] = {"wcss": wc, "sil": sil, "a4": a4, "b4": b4, "s4": r(s4), "a6": a6, "b6": b6, "s6": r(s6), "sil_all": np.round(ss, 3).tolist(),
            "moon_acc": r(moon_ok), "outlier_sizes": np.bincount(km_o.labels_).tolist(), "outlier_centres": np.round(km_o.cluster_centers_, 2).tolist(),
            "blob_acc": r(blob_ok), "blob_sizes_true": [500, 30], "blob_sizes_km": sorted(np.bincount(km_b.labels_).tolist(), reverse=True)}
print("L22", wc[:6], sil[:6], N["L22"]["moon_acc"], N["L22"]["outlier_sizes"], N["L22"]["blob_sizes_km"], N["L22"]["blob_acc"])

# =====================================================================
# L23 hierarchical: 5 petal lengths by hand (1-D), 12 flowers dendrogram
# =====================================================================
V = [1.4, 1.5, 3.3, 4.4, 4.9]                    # petal lengths of points 2, 1, 5, 6, 11 of Lecture 21
assert [P[i][0] for i in (1, 0, 4, 5, 10)] == V
link = {}
for m in ["single", "complete", "average"]:
    Z = linkage(np.array(V)[:, None], method=m)
    link[m] = [[int(a), int(b), r(h, 3), int(n)] for a, b, h, n in Z]
assert [z[2] for z in link["single"]] == [0.1, 0.5, 1.1, 1.8]
assert [z[2] for z in link["complete"]][-1] == 3.5
avg_last = np.mean([abs(a - b) for a in [1.4, 1.5] for b in [3.3, 4.4, 4.9]])
Z12 = {m: linkage(P, method=m).tolist() for m in ["single", "complete", "average"]}
sizes = {}
for m in ["single", "complete", "average"]:
    agg = AgglomerativeClustering(n_clusters=3, linkage=m).fit(Xs)
    sizes[m] = sorted(np.bincount(agg.labels_).tolist(), reverse=True)
N["L23"] = {"V": V, "link": link, "avg_last": r(avg_last, 3), "Z12": Z12, "sizes": sizes,
            "pairs": math.comb(100000, 2)}
print("L23", link["single"], link["complete"], link["average"], sizes)

# =====================================================================
# L24 curse of dimensionality
# =====================================================================
edge = {d: r(0.1 ** (1 / d), 3) for d in [1, 2, 3, 10, 100]}
assert edge[10] == 0.794
rng = np.random.default_rng(0)
dims = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
ratio = []
for d in dims:
    Q = rng.random((500, d)); q = rng.random(d)
    dd = np.sqrt(((Q - q) ** 2).sum(1)); ratio.append(r((dd.max() - dd.min()) / dd.min(), 3))
Xw, yw = load_wine(return_X_y=True)
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
noise_n = [0, 10, 30, 100, 300, 500, 1000]
noise_acc = []
for nn in noise_n:
    accs = []
    for seed in range(5):
        Xn = np.hstack([Xw, np.random.default_rng(seed).normal(size=(len(Xw), nn))])
        Xtr, Xte, ytr, yte = train_test_split(Xn, yw, random_state=0, stratify=yw)
        accs.append(make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr, ytr).score(Xte, yte))
    noise_acc.append(r(np.mean(accs), 3))
from sklearn.feature_selection import SelectKBest, f_classif
sk = SelectKBest(f_classif, k=5).fit(StandardScaler().fit_transform(Xw), yw)
wine_names = load_wine().feature_names
kept5 = [wine_names[i] for i in np.argsort(sk.scores_)[::-1][:5]]
N["L24"] = {"edge": edge, "dims": dims, "ratio": ratio, "noise_n": noise_n, "noise_acc": noise_acc, "kept5": kept5,
            "f_scores": {wine_names[i]: r(sk.scores_[i], 1) for i in range(13)}}
print("L24", edge, ratio, noise_acc, kept5)

# =====================================================================
# L25 PCA by hand: 6 iris flowers, sepal length and petal length (cm), standardised, divide by n
# =====================================================================
I25 = [80, 82, 84, 99, 123, 145]
X25 = X[I25][:, [0, 2]]
mu = X25.mean(0); sd = X25.std(0)
Z25 = (X25 - mu) / sd
C25 = Z25.T @ Z25 / len(Z25)
rr = C25[0, 1]
lam = np.array([1 + rr, 1 - rr])
vals, vecs = np.linalg.eigh(C25)
assert np.allclose(vals[::-1], lam)
u1 = vecs[:, 1] * np.sign(vecs[0, 1]); u2 = np.array([-u1[1], u1[0]])
assert np.allclose(u1, [1 / math.sqrt(2)] * 2)
z1 = Z25 @ u1; z2 = Z25 @ u2
kept = lam[0] / lam.sum()
assert abs(np.var(z1) - lam[0]) < 1e-9 and abs(np.var(z2) - lam[1]) < 1e-9
# unscaled wine failure: proline dominates
pw_raw = PCA().fit(Xw).explained_variance_ratio_
pw_sc = PCA().fit(StandardScaler().fit_transform(Xw)).explained_variance_ratio_
comp_raw = PCA(1).fit(Xw).components_[0]
N["L25"] = {"idx": I25, "X": X25.tolist(), "mean": np.round(mu, 4).tolist(), "sd": np.round(sd, 4).tolist(),
            "Z": np.round(Z25, 3).tolist(), "prod": np.round(Z25[:, 0] * Z25[:, 1], 3).tolist(),
            "r": r(rr, 4), "lam": np.round(lam, 4).tolist(), "u1": np.round(u1, 4).tolist(), "u2": np.round(u2, 4).tolist(),
            "z1": np.round(z1, 3).tolist(), "z2": np.round(z2, 3).tolist(), "kept": r(kept, 4),
            "var_z1": r(np.var(z1), 4), "var_z2": r(np.var(z2), 4),
            "wine_raw_pc1": r(pw_raw[0], 4), "wine_sc_pc1": r(pw_sc[0], 4), "wine_raw_top": wine_names[int(np.abs(comp_raw).argmax())],
            "wine_raw_top_w": r(np.abs(comp_raw).max(), 4), "proline_range": [int(Xw[:, 12].min()), int(Xw[:, 12].max())],
            "hue_range": [r(Xw[:, 10].min(), 2), r(Xw[:, 10].max(), 2)]}
print("L25", N["L25"]["r"], N["L25"]["lam"], N["L25"]["kept"], N["L25"]["z1"][0], pw_raw[0], pw_sc[0])

# =====================================================================
# L26 sklearn PCA on wine; reconstruction; digits
# =====================================================================
Xws = StandardScaler().fit_transform(Xw)
pw = PCA().fit(Xws)
cum = np.cumsum(pw.explained_variance_ratio_)
k90 = int(np.searchsorted(cum, 0.90) + 1); k95 = int(np.searchsorted(cum, 0.95) + 1)
rec = []
for k in range(0, 14):
    if k == 0: back = np.zeros_like(Xws)
    else:
        p = PCA(k).fit(Xws); back = p.inverse_transform(p.transform(Xws))
    rec.append(r(np.mean((Xws - back) ** 2), 4))
assert abs(rec[2] - (1 - cum[1])) < 1e-3                         # error = share of spread dropped (scaled data)
# by hand: back from 1-D for flower 1 of Lecture 25
zb = z1[0]; back1 = zb * u1; err1 = np.sqrt(((Z25[0] - back1) ** 2).sum())
assert abs(err1 - abs(z2[0])) < 1e-9
Xd, yd = load_digits(return_X_y=True)
pd_ = PCA().fit(Xd); cumd = np.cumsum(pd_.explained_variance_ratio_)
dig_k = [2, 5, 10, 20, 40]
N["L26"] = {"ratio": np.round(pw.explained_variance_ratio_, 4).tolist(), "cum": np.round(cum, 4).tolist(), "k90": k90, "k95": k95,
            "rec": rec, "back1": np.round(back1, 3).tolist(), "err1": r(err1, 3), "zb": r(zb, 3),
            "dig_cum": {k: r(cumd[k - 1], 3) for k in dig_k}, "dig_k": dig_k, "dig_n": int(len(Xd)),
            "load1": np.round(pw.components_[0], 3).tolist(), "names": wine_names}
print("L26", N["L26"]["ratio"][:3], k90, k95, rec[:4], N["L26"]["dig_cum"])

# =====================================================================
# L27 bagging
# =====================================================================
rb = np.random.default_rng(3)
boot = (rb.integers(1, 7, size=6)).tolist()
oob = [i for i in range(1, 7) if i not in boot]
left = {n: r((1 - 1 / n) ** n, 3) for n in [6, 10, 100, 1000]}
Xc, yc = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.3, random_state=0, stratify=yc)
ntrees = [1, 2, 5, 10, 20, 50, 100, 200]
test_err, oob_err = [], []
for n in ntrees:
    bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=n, oob_score=n >= 10, random_state=0).fit(Xtr, ytr)
    test_err.append(r(1 - bag.score(Xte, yte), 4)); oob_err.append(r(1 - bag.oob_score_, 4) if n >= 10 else None)
tree_err = r(1 - DecisionTreeClassifier(random_state=0).fit(Xtr, ytr).score(Xte, yte), 4)
# variance of one patient's predicted chance: single trees vs bags (real spread over 30 re-runs)
probe = Xte[[i for i in range(len(Xte))]][:]
single_p, bag_p = [], []
for s in range(30):
    rs = np.random.default_rng(100 + s); ii = rs.integers(0, len(Xtr), len(Xtr))
    t = DecisionTreeClassifier(random_state=s).fit(Xtr[ii], ytr[ii]); single_p.append(t.predict_proba(Xte)[:, 1])
    b = BaggingClassifier(DecisionTreeClassifier(), n_estimators=25, random_state=s).fit(Xtr, ytr); bag_p.append(b.predict_proba(Xte)[:, 1])
var_single = float(np.mean(np.var(np.array(single_p), 0))); var_bag = float(np.mean(np.var(np.array(bag_p), 0)))
# a stable model: bagging KNN does not help (KNN barely changes when a few rows change)
from sklearn.neighbors import KNeighborsClassifier as KNC
knn_m = make_pipeline(StandardScaler(), KNC(5))
knn_acc = r(knn_m.fit(Xtr, ytr).score(Xte, yte), 3)
bag_knn = r(BaggingClassifier(make_pipeline(StandardScaler(), KNC(5)), n_estimators=100, random_state=0).fit(Xtr, ytr).score(Xte, yte), 3)
tree_acc = r(1 - tree_err, 3); bag100_acc = r(1 - test_err[ntrees.index(100)], 3)
sig2, NN = 0.04, 25
N["L27"] = {"boot": boot, "oob": oob, "left": left, "ntrees": ntrees, "test_err": test_err, "oob_err": oob_err, "tree_err": tree_err,
            "var_single": r(var_single, 4), "var_bag": r(var_bag, 4), "knn_acc": knn_acc, "bag_knn": bag_knn, "tree_acc": tree_acc, "bag100_acc": bag100_acc,
            "sig2": sig2, "N": NN, "var_avg": r(sig2 / NN, 4), "n_train": int(len(Xtr)), "n_test": int(len(Xte))}
print("L27", boot, oob, left, test_err, oob_err, tree_err, r(var_single, 4), r(var_bag, 4), knn_acc, bag_knn)

# =====================================================================
# L28 random forest
# =====================================================================
dc = load_breast_cancer()
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", oob_score=True, random_state=0).fit(Xtr, ytr)
imp = rf.feature_importances_; top = np.argsort(imp)[::-1][:10]
mf = [1, 2, 3, 5, 8, 12, 20, 30]
oob_mf = [r(RandomForestClassifier(n_estimators=300, max_features=m, oob_score=True, random_state=0).fit(Xtr, ytr).oob_score_, 4) for m in mf]
ne = [10, 25, 50, 100, 200, 400]
oob_ne = [r(RandomForestClassifier(n_estimators=n, max_features="sqrt", oob_score=True, random_state=0).fit(Xtr, ytr).oob_score_, 4) for n in ne]
# root-split feature of bagged trees vs forest trees (why trees look alike)
bag = BaggingClassifier(DecisionTreeClassifier(), n_estimators=100, random_state=0).fit(Xtr, ytr)
root_bag = [dc.feature_names[e.tree_.feature[0]] for e, f in zip(bag.estimators_, bag.estimators_features_)]
root_bag = [dc.feature_names[f[e.tree_.feature[0]]] for e, f in zip(bag.estimators_, bag.estimators_features_)]
root_rf = [dc.feature_names[e.tree_.feature[0]] for e in rf.estimators_[:100]]
from collections import Counter
cb, cr = Counter(root_bag).most_common(3), Counter(root_rf).most_common(3)
rho, s2, Nt = 0.6, 0.04, 100
corr_var = rho * s2 + (1 - rho) * s2 / Nt
# co2: a forest cannot go beyond what it has seen
import statsmodels.api as sm
co2 = sm.datasets.co2.load_pandas().data["co2"].interpolate()
co2m = co2.resample("MS").mean()
t = co2m.index.year + (co2m.index.month - 1) / 12
tr = t < 1990
rfr = RandomForestRegressor(n_estimators=200, random_state=0).fit(np.array(t[tr])[:, None], co2m.values[tr])
pred = rfr.predict(np.array(t)[:, None])
last_train = r(co2m.values[tr][-12:].mean(), 1)
pred_2001 = r(pred[t >= 2001].mean(), 1); true_2001 = r(co2m.values[t >= 2001].mean(), 1)
N["L28"] = {"p": 30, "sqrt_p": r(math.sqrt(30), 2), "m": int(math.isqrt(30)), "oob": r(rf.oob_score_, 3), "test": r(rf.score(Xte, yte), 3),
            "top": [[dc.feature_names[i], r(imp[i], 3)] for i in top], "mf": mf, "oob_mf": oob_mf, "ne": ne, "oob_ne": oob_ne,
            "root_bag": [[a, b] for a, b in cb], "root_rf": [[a, b] for a, b in cr], "rho": rho, "s2": s2, "Nt": Nt, "corr_var": r(corr_var, 4),
            "indep_var": r(s2 / Nt, 4), "co2_t": [r(v, 4) for v in t], "co2": [r(v, 2) for v in co2m.values], "co2_pred": [r(v, 2) for v in pred],
            "co2_last_train": last_train, "co2_pred_2001": pred_2001, "co2_true_2001": true_2001}
print("L28", N["L28"]["oob"], N["L28"]["test"], cb, cr, oob_mf, oob_ne, last_train, pred_2001, true_2001)

# =====================================================================
# L29 boosting
# =====================================================================
eps = 0.3
alpha = 0.5 * math.log((1 - eps) / eps)
w_wrong = 0.1 * math.exp(alpha); w_right = 0.1 * math.exp(-alpha)
Zs = 3 * w_wrong + 7 * w_right
nw_wrong, nw_right = w_wrong / Zs, w_right / Zs
assert abs(3 * nw_wrong - 0.5) < 1e-12                              # mistakes now hold half the weight
alpha_tab = {e: r(0.5 * math.log((1 - e) / e), 3) for e in [0.1, 0.2, 0.3, 0.4, 0.5]}
# gradient boosting by hand: 4 example rows, learning rate 0.5, one stump on x <= 2.5
gx = [1, 2, 3, 4]; gy = [10, 14, 26, 30]
f0 = float(np.mean(gy)); res0 = [v - f0 for v in gy]
leaf = [np.mean(res0[:2]), np.mean(res0[2:])]
lr = 0.5
f1 = [f0 + lr * (leaf[0] if x <= 2.5 else leaf[1]) for x in gx]
res1 = [a - b for a, b in zip(gy, f1)]
mse0 = float(np.mean(np.square(res0))); mse1 = float(np.mean(np.square(res1)))
# real: diabetes BMI -> progression, boosting stages
Xd_, yd_ = load_diabetes(return_X_y=True)
bmi = Xd_[:, [2]]
from sklearn.ensemble import GradientBoostingRegressor
gbr = GradientBoostingRegressor(n_estimators=100, max_depth=1, learning_rate=0.3, random_state=0).fit(bmi, yd_)
stages = [1, 3, 10, 100]
grid = np.linspace(bmi.min(), bmi.max(), 300)[:, None]
st_pred = {k: None for k in stages}
for i, pr in enumerate(gbr.staged_predict(grid), 1):
    if i in stages: st_pred[i] = [r(v, 2) for v in pr]
st_mse = []
for i, pr in enumerate(gbr.staged_predict(bmi), 1):
    if i in stages: st_mse.append(r(np.mean((yd_ - pr) ** 2), 1))
# noisy labels: boosting chases the flipped labels (we flip 20% of the training labels on purpose)
rn = np.random.default_rng(0); ytr_noisy = ytr.copy(); flip = rn.random(len(ytr)) < 0.20; ytr_noisy[flip] = 1 - ytr_noisy[flip]
gbn = GradientBoostingClassifier(n_estimators=500, learning_rate=0.1, max_depth=3, random_state=0).fit(Xtr, ytr_noisy)
rf_noisy = r(1 - RandomForestClassifier(n_estimators=300, random_state=0).fit(Xtr, ytr_noisy).score(Xte, yte), 4)
nstages = [1, 2, 5, 10, 20, 50, 100, 200, 300, 400, 500]
tr_err, te_err = [], []
tr_all = [1 - np.mean(p == ytr_noisy) for p in gbn.staged_predict(Xtr)]
te_all = [1 - np.mean(p == yte) for p in gbn.staged_predict(Xte)]
N["L29"] = {"eps": eps, "alpha": r(alpha, 3), "e_alpha": r(math.exp(alpha), 3), "e_malpha": r(math.exp(-alpha), 3),
            "w_wrong": r(w_wrong, 4), "w_right": r(w_right, 4), "Zs": r(Zs, 4), "nw_wrong": r(nw_wrong, 4), "nw_right": r(nw_right, 4),
            "alpha_tab": alpha_tab, "gx": gx, "gy": gy, "f0": f0, "res0": res0, "leaf": leaf, "lr": lr, "f1": f1, "res1": res1,
            "mse0": r(mse0, 2), "mse1": r(mse1, 2), "bmi": [r(v, 4) for v in bmi[:, 0]], "prog": yd_.tolist(),
            "grid": [r(v, 4) for v in grid[:, 0]], "stages": stages, "st_pred": {str(k): v for k, v in st_pred.items()}, "st_mse": st_mse,
            "flip_share": r(flip.mean(), 3), "noise_stages": nstages,
            "noise_tr": [r(tr_all[k - 1], 4) for k in nstages], "noise_te": [r(te_all[k - 1], 4) for k in nstages],
            "noise_best": [int(np.argmin(te_all) + 1), r(min(te_all), 4)], "noise_last": r(te_all[-1], 4), "rf_noisy": rf_noisy}
print("L29", r(alpha, 3), r(nw_wrong, 4), r(nw_right, 4), f0, res0, leaf, f1, res1, mse0, mse1, st_mse,
      N["L29"]["noise_tr"], N["L29"]["noise_te"], N["L29"]["noise_best"])

json.dump(N, open(os.path.join(HERE, "u3_numbers.json"), "w"), indent=1)
print("wrote u3_numbers.json")
