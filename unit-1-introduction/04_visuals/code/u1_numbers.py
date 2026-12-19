"""u1_numbers.py — every number used on the Unit 1 slides (Lectures 1-8), and the real output of each Python slide.

Machine Learning (PEC-CS701E) · Unit 1 · Introduction.
Writes u1_numbers.json next to this file. make_u1_figs.py, make_slides.js and the interactive HTML read it,
so no number is typed by hand.
Data: scikit-learn iris, breast cancer, diabetes (raw values), digits; statsmodels co2 (NOAA/Scripps, public domain).
Small teaching examples (10 SMS, umbrella rules, the noisy sine curve, darts, circles) are made here and are
labelled "example" on every slide that uses them.
Run: python3 u1_numbers.py   (CPU, under a minute)
"""
import io, json, os, contextlib, textwrap, itertools
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_breast_cancer, load_diabetes, load_digits, make_circles
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
N = {}
SEEDS = list(range(10))          # every averaged curve loops over these seeds


def r(x, k=2):
    if isinstance(x, (list, tuple, np.ndarray)): return [r(v, k) for v in x]
    return round(float(x), k)


def run(code):
    """Run a Python slide's code exactly as shown and keep what it prints."""
    code = textwrap.dedent(code).strip("\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(code, {})
    return {"code": code, "out": buf.getvalue().rstrip("\n")}


IX, IY = load_iris(return_X_y=True)
NAMES = ["setosa", "versicolor", "virginica"]

# ======================= L1: rules vs learning =======================
SMS = [  # 10 example SMS (made up for teaching), 1 = spam
    ("FREE recharge offer, click now", 1), ("You WON 5000 rupees, claim FREE gift", 1),
    ("Update your KYC, click this link now", 1), ("FREE data pack, click here", 1),
    ("Loan approved, click to claim", 1),
    ("Train is late by 10 minutes", 0), ("Are you free this evening?", 0),
    ("Class at 10 tomorrow, bring notes", 0), ("Buy fish on the way home", 0),
    ("Click a photo of the notice board", 0)]
WORDS = ["free", "click", "claim", "now", "train", "class"]
def has(msg, w): return w in [t.strip(",.?!").lower() for t in msg.split()]
wc = {w: [sum(has(m, w) for m, l in SMS if l == 1), sum(has(m, w) for m, l in SMS if l == 0)] for w in WORDS}
rule = [(m, l, int(has(m, "free"))) for m, l in SMS]
rule_wrong = [m for m, l, g in rule if g != l]
assert len(rule_wrong) == 3          # 2 spam without "free", 1 normal SMS with "free"
N["L1"] = dict(sms=SMS, words=WORDS, word_counts=wc, rule_wrong=rule_wrong)

# threshold search: versicolor (1) vs virginica (2) on petal length
k = IY > 0; PL, NM = IX[k, 2], IY[k]
TS = r(np.arange(4.35, 5.3, 0.1), 2)
wrong = [int(((PL > t) != (NM == 2)).sum()) for t in TS]
best = int(np.argmin(wrong))
N["L1"].update(thresholds=TS, wrong=wrong, best_t=TS[best], best_wrong=wrong[best],
               setosa_t=2.45, setosa_wrong=int(((IX[:, 2] > 2.45) != (IY > 0)).sum()),
               pl_vers=r(PL[NM == 1], 1), pl_virg=r(PL[NM == 2], 1))
assert N["L1"]["best_wrong"] == 7 and N["L1"]["setosa_wrong"] == 0
# failure: learn the threshold from only 6 flowers (3 + 3, seed 6), test on the other 94
rng = np.random.default_rng(6)
i1 = rng.choice(np.where(NM == 1)[0], 3, replace=False); i2 = rng.choice(np.where(NM == 2)[0], 3, replace=False)
t6 = (PL[i1].max() + PL[i2].min()) / 2
rest = np.setdiff1d(np.arange(100), np.r_[i1, i2])
N["L1"].update(few_vers=r(PL[i1], 1), few_virg=r(PL[i2], 1), few_t=r(t6, 2),
               few_wrong=int(((PL[rest] > t6) != (NM[rest] == 2)).sum()),
               full_wrong_on_rest=int(((PL[rest] > TS[best]) != (NM[rest] == 2)).sum()), n_rest=len(rest))
N["L1"]["py"] = run('''
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
keep = y > 0                       # versicolor (1), virginica (2)
petal, name = X[keep, 2], y[keep]  # petal length in cm

best_t, best_wrong = None, 999
for t in [4.55, 4.65, 4.75, 4.95]:
    wrong = ((petal > t) != (name == 2)).sum()
    print("threshold", t, "cm -> mistakes", wrong)
    if wrong < best_wrong:
        best_t, best_wrong = t, wrong
print("learned rule: petal >", best_t, "cm -> virginica")
''')

# ======================= L2: classification =======================
PW = IX[k, 3]
CS = r(np.arange(6.05, 7.0, 0.1), 2)
lw = [int(((PL + PW > c) != (NM == 2)).sum()) for c in CS]
c_best = CS[int(np.argmin(lw))]
new = (4.9, 1.6)
N["L2"] = dict(rows=[[*r(IX[i], 1), NAMES[IY[i]]] for i in [0, 50, 100, 51, 101]],
               line_c=c_best, line_wrong=min(lw), line_cs=CS, line_ws=lw,
               new=list(new), new_sum=r(sum(new), 1), new_class="virginica" if sum(new) > c_best else "versicolor",
               acc=r(100 * (100 - min(lw)) / 100, 0), thr_acc=r(100 - N["L1"]["best_wrong"], 0))
# overlap: sepal length only, versicolor vs virginica
SL = IX[k, 0]
st = r(np.arange(5.05, 7.5, 0.1), 2)
sw = [int(((SL > t) != (NM == 2)).sum()) for t in st]
N["L2"].update(sepal_best_t=st[int(np.argmin(sw))], sepal_best_wrong=min(sw))
N["L2"]["py"] = run('''
import numpy as np
from sklearn.datasets import load_iris
X, y = load_iris(return_X_y=True)
keep = y > 0                              # versicolor, virginica
L, W, name = X[keep, 2], X[keep, 3], y[keep]

guess = np.where(L + W > 6.45, 2, 1)      # the line rule
right = (guess == name).sum()
print("flowers:", len(name))
print("right:", right, " wrong:", len(name) - right)
print("accuracy:", right / len(name))
''')
assert N["L2"]["line_c"] == 6.45

# ======================= L3: regression =======================
DX, DY = load_diabetes(return_X_y=True, scaled=False)
BMI = DX[:, 2]
b, a = np.polyfit(BMI, DY, 1)
pred = a + b * BMI
pick = [0, 1, 2]
N["L3"] = dict(a=r(a, 1), b=r(b, 2), pred30=r(a + b * 30, 0), n=len(DY),
               patients=[[r(BMI[i], 1), int(DY[i]), r(a + b * BMI[i], 0), r(abs(DY[i] - (a + b * BMI[i])), 0)] for i in pick],
               mae=r(np.abs(DY - pred).mean(), 1), ymin=int(DY.min()), ymax=int(DY.max()), median=r(np.median(DY), 1))
# same data as a classification question: high (> median) or not, by one BMI threshold
hi = DY > np.median(DY)
bt = r(np.arange(20.05, 35, 0.1), 2)
bw = [int(((BMI > t) != hi).sum()) for t in bt]
N["L3"].update(bmi_t=bt[int(np.argmin(bw))], bmi_acc=r(100 * (len(DY) - min(bw)) / len(DY), 1))
import statsmodels.api as sm
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
w = co2["1990-01-01":"1994-12-01"]
tt = np.arange(len(w)) / 12
cb, ca = np.polyfit(tt, w.values, 1)
N["L3"].update(co2_start=str(w.index[0].date()), co2_end=str(w.index[-1].date()), co2_y=r(w.values, 2),
               co2_line=[r(ca, 2), r(cb, 3)], co2_mae=r(np.abs(w.values - (ca + cb * tt)).mean(), 2),
               co2_swing=r(w.values.max() - w.values.min(), 1))
N["L3"]["py"] = run('''
import numpy as np
from sklearn.datasets import load_diabetes
X, y = load_diabetes(return_X_y=True, scaled=False)
bmi = X[:, 2]                     # body mass index of 442 patients
b, a = np.polyfit(bmi, y, 1)      # best straight line y = a + b*bmi
print("line: y =", round(a, 1), "+", round(b, 2), "* bmi")
print("predict for bmi 30:", round(a + b * 30))
miss = np.abs(y - (a + b * bmi))
print("average miss:", round(miss.mean(), 1))
''')

# ======================= L4: unsupervised =======================
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(IX)
ct = pd.crosstab(km.labels_, IY).values
agree = int(ct.max(1).sum())
GB = [1.2, 1.5, 1.4, 8.0, 8.4, 7.9]          # example: monthly mobile data of 6 friends (GB)
gaps = r(np.diff(sorted(GB)), 1)
N["L4"] = dict(sizes=np.bincount(km.labels_).tolist(), crosstab=ct.tolist(), agree=agree, agree_pct=r(100 * agree / 150, 1),
               gb=GB, gb_sorted=sorted(GB), gaps=gaps, big_gap=max(gaps),
               mean_lo=r(np.mean(sorted(GB)[:3]), 2), mean_hi=r(np.mean(sorted(GB)[3:]), 2))
counts, edges = np.histogram(IX[:, 2], bins=np.arange(1, 7.5, 0.5))
N["L4"].update(hist_counts=counts.tolist(), hist_edges=r(edges, 1))
DGX, DGY = load_digits(return_X_y=True)
pca = PCA(2, random_state=0).fit(DGX)
N["L4"].update(digits_shape=list(DGX.shape), pca_var=r(100 * pca.explained_variance_ratio_.sum(), 1))
U = np.random.default_rng(0).uniform(0, 10, (200, 2))
kmu = KMeans(3, n_init=10, random_state=0).fit(U)
N["L4"].update(noise_sizes=np.bincount(kmu.labels_).tolist())
N["L4"]["py"] = run('''
import numpy as np
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
X, y = load_iris(return_X_y=True)        # we will NOT give y to the model
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(X)
groups = km.labels_                       # one group number per flower
print("flowers in each group:", np.bincount(groups))
for g in range(3):                        # now peek at the real names
    print("group", g, "real names:", np.bincount(y[groups == g], minlength=3))
''')

# ======================= L5: train vs test =======================
BX, BY = load_breast_cancer(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(BX, BY, test_size=0.2, random_state=0, stratify=BY)
DEP = list(range(1, 13))
tr_acc = np.zeros(len(DEP)); te_acc = np.zeros(len(DEP))
for s in SEEDS:
    a_, b_, c_, d_ = train_test_split(BX, BY, test_size=0.2, random_state=s, stratify=BY)
    for j, dpt in enumerate(DEP):
        m = DecisionTreeClassifier(max_depth=dpt, random_state=0).fit(a_, c_)
        tr_acc[j] += m.score(a_, c_) / len(SEEDS); te_acc[j] += m.score(b_, d_) / len(SEEDS)
SIZES = [20, 40, 80, 160, 320, 455]
lc_tr = np.zeros(len(SIZES)); lc_te = np.zeros(len(SIZES))
for s in SEEDS:
    a_, b_, c_, d_ = train_test_split(BX, BY, test_size=0.2, random_state=s, stratify=BY)
    for j, n_ in enumerate(SIZES):
        m = DecisionTreeClassifier(random_state=0).fit(a_[:n_], c_[:n_])
        lc_tr[j] += m.score(a_[:n_], c_[:n_]) / len(SEEDS); lc_te[j] += m.score(b_, d_) / len(SEEDS)
split_scores = [DecisionTreeClassifier(random_state=0).fit(*[v for v in train_test_split(BX, BY, test_size=0.2, random_state=s, stratify=BY)][0::2])
                .score(*train_test_split(BX, BY, test_size=0.2, random_state=s, stratify=BY)[1::2]) for s in range(20)]
N["L5"] = dict(n=len(BY), n_train=len(ytr), n_test=len(yte), n_benign=int(BY.sum()), n_malig=int((BY == 0).sum()),
               depths=DEP, tr_acc=r(100 * tr_acc, 1), te_acc=r(100 * te_acc, 1), best_depth=DEP[int(np.argmax(te_acc))],
               sizes=SIZES, lc_tr=r(100 * lc_tr, 1), lc_te=r(100 * lc_te, 1),
               split_scores=r(100 * np.array(split_scores), 1), split_min=r(100 * min(split_scores), 1), split_max=r(100 * max(split_scores), 1))
# the example noisy curve (also used by L6 and the interactive): y = sin(2*pi*x) + noise
g = np.random.default_rng(0)
xtr = np.round(np.sort(g.uniform(0, 1, 15)), 3); ytr_ = np.round(np.sin(2 * np.pi * xtr) + g.normal(0, 0.25, 15), 3)
xte = np.round(np.sort(g.uniform(0, 1, 15)), 3); yte_ = np.round(np.sin(2 * np.pi * xte) + g.normal(0, 0.25, 15), 3)
def polyfit_err(deg):
    V = lambda x: np.vander(2 * x - 1, deg + 1, increasing=True)       # x scaled to t = 2x - 1
    w, *_ = np.linalg.lstsq(V(xtr), ytr_, rcond=None)
    return w, float(np.abs(V(xtr) @ w - ytr_).mean()), float(np.abs(V(xte) @ w - yte_).mean())
curve = {d: polyfit_err(d) for d in range(1, 13)}
N["curve"] = dict(xtr=xtr.tolist(), ytr=ytr_.tolist(), xte=xte.tolist(), yte=yte_.tolist(),
                  train_err=[r(curve[d][1], 3) for d in range(1, 13)], test_err=[r(curve[d][2], 3) for d in range(1, 13)],
                  coef={d: curve[d][0].tolist() for d in (1, 3, 9, 12)})
N["L5"]["py"] = run('''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
X, y = load_breast_cancer(return_X_y=True)          # 569 patients
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=0, stratify=y)
print("train:", len(y_tr), " test:", len(y_te))
for depth in [1, 4, None]:                          # None = grow fully
    m = DecisionTreeClassifier(max_depth=depth, random_state=0)
    m.fit(X_tr, y_tr)
    print("depth", depth, " train", round(m.score(X_tr, y_tr), 3),
          " test", round(m.score(X_te, y_te), 3))
''')
# dartboard (picture, not data): 10 darts per board
dg = np.random.default_rng(3)
N["L5"]["darts"] = {name: r(np.array(c) + dg.normal(0, sd, (10, 2)), 2) for name, c, sd in
                    [("lb_lv", (0, 0), 0.12), ("lb_hv", (0, 0), 0.45), ("hb_lv", (0.55, 0.45), 0.12), ("hb_hv", (0.55, 0.45), 0.45)]}
# v2: plain-word numbers for each board: aim error (distance of the darts' centre from the bull's-eye) and spread
# (average distance of a dart from the darts' own centre). Picture, not data.
N["L5"]["dart_stats"] = {}
for k_, d_ in N["L5"]["darts"].items():
    d_ = np.array(d_); c_ = d_.mean(0)
    N["L5"]["dart_stats"][k_] = dict(aim=r(np.hypot(*c_), 2), spread=r(np.hypot(*(d_ - c_).T).mean(), 2))
# v2: the zones of the example curve (degree 1-12): best test degree, and the degrees on each side
_te = N["curve"]["test_err"]
N["curve"]["best_deg"] = int(np.argmin(_te)) + 1

# ======================= L6: hypothesis spaces =======================
INPUTS = [(0, 0), (0, 1), (1, 0), (1, 1)]           # (cloudy, monsoon month)
SEEN = {(1, 1): 1, (0, 0): 0, (1, 0): 1}            # three example days: umbrella yes/no
rules = list(itertools.product([0, 1], repeat=4))   # one output per input: 2^4 = 16 rules
ok = [rl for rl in rules if all(rl[INPUTS.index(i)] == v for i, v in SEEN.items())]
assert len(rules) == 16 and len(ok) == 2
setosa_max = float(IX[IY == 0, 2].max()); vers_min = float(IX[IY == 1, 2].min())
N["L6"] = dict(inputs=INPUTS, seen=[[*i, v] for i, v in SEEN.items()], rules=[list(x) for x in rules],
               ok=[list(x) for x in ok], setosa_max=setosa_max, vers_min=vers_min,
               knobs={d: d + 1 for d in (1, 3, 9, 12)})
N["L6"]["py"] = run('''
import itertools
days = [(0, 0), (0, 1), (1, 0), (1, 1)]      # (cloudy, monsoon month)
seen = {(1, 1): 1, (0, 0): 0, (1, 0): 1}     # 3 days we saw: umbrella?
rules = list(itertools.product([0, 1], repeat=4))
print("all rules:", len(rules))
keep = [rl for rl in rules
        if all(rl[days.index(d)] == ans for d, ans in seen.items())]
print("rules that fit all 3 days:", len(keep))
for rl in keep:
    print(dict(zip(days, rl)))
''')

# ======================= L7: inductive bias =======================
XS = IX[:, :2]
a_, b_, c_, d_ = train_test_split(XS, IY, test_size=0.3, random_state=0, stratify=IY)
learners = {"knn": KNeighborsClassifier(5), "tree": DecisionTreeClassifier(max_depth=3, random_state=0),
            "linear": LogisticRegression(max_iter=1000)}
acc7 = {kk: r(100 * m.fit(a_, c_).score(b_, d_), 1) for kk, m in learners.items()}
q = np.array([5.9, 2.95])
dist = np.sqrt(((XS - q) ** 2).sum(1)); order = np.argsort(dist, kind="stable")
assert dist[order[4]] < dist[order[5]] - 1e-9     # no tie at the 5th neighbour
near = [[*r(XS[i], 1), r(dist[i], 2), NAMES[IY[i]]] for i in order[:5]]
vote = np.bincount(IY[order[:5]], minlength=3)
tree_full = DecisionTreeClassifier(max_depth=3, random_state=0).fit(XS, IY)
lin_full = LogisticRegression(max_iter=1000).fit(XS, IY)
Xc, yc = make_circles(300, noise=0.1, factor=0.5, random_state=0)
ca_, cb_, cc_, cd_ = train_test_split(Xc, yc, test_size=0.3, random_state=0)
sg = np.random.default_rng(1); SX = sg.uniform(0, 1, (300, 2)); SY = (SX[:, 1] > SX[:, 0]).astype(int)
st_acc = {dpt: r(100 * DecisionTreeClassifier(max_depth=dpt, random_state=0).fit(SX[:200], SY[:200]).score(SX[200:], SY[200:]), 1) for dpt in (2, 6)}
N["L7"] = dict(acc=acc7, q=q.tolist(), near=near, vote=vote.tolist(), knn_says=NAMES[int(vote.argmax())],
               tree_says=NAMES[int(tree_full.predict([q])[0])], lin_says=NAMES[int(lin_full.predict([q])[0])],
               circ_lin=r(100 * LogisticRegression().fit(ca_, cc_).score(cb_, cd_), 1),
               circ_knn=r(100 * KNeighborsClassifier(5).fit(ca_, cc_).score(cb_, cd_), 1),
               stair=st_acc, stair_lin=r(100 * LogisticRegression().fit(SX[:200], SY[:200]).score(SX[200:], SY[200:]), 1))
N["L7"]["py"] = run('''
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
X, y = load_iris(return_X_y=True)
X = X[:, :2]                                   # sepal length, sepal width
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
for name, m in [("KNN, k=5", KNeighborsClassifier(5)),
                ("tree, depth 3", DecisionTreeClassifier(max_depth=3, random_state=0)),
                ("linear", LogisticRegression(max_iter=1000))]:
    m.fit(X_tr, y_tr)
    print(name.ljust(14), "test accuracy:", round(m.score(X_te, y_te), 3))
''')

# ======================= L8: sklearn on iris =======================
a_, b_, c_, d_ = train_test_split(IX, IY, test_size=0.2, random_state=1, stratify=IY)
knn = KNeighborsClassifier(n_neighbors=5).fit(a_, c_)
pr = knn.predict(b_)
cm = confusion_matrix(d_, pr)
tree8 = DecisionTreeClassifier(random_state=0).fit(a_, c_)
one = KNeighborsClassifier(1).fit(a_, c_)
N["L8"] = dict(shape=list(IX.shape), class_counts=np.bincount(IY).tolist(), n_train=len(c_), n_test=len(d_),
               test_counts=np.bincount(d_).tolist(), right=int((pr == d_).sum()), knn_acc=r(100 * knn.score(b_, d_), 1),
               tree_acc=r(100 * tree8.score(b_, d_), 1), cm=cm.tolist(),
               first5=[[*r(b_[i], 1), NAMES[d_[i]], NAMES[pr[i]]] for i in range(5)],
               one_train=r(100 * one.score(a_, c_), 1), one_test=r(100 * one.score(b_, d_), 1),
               seed_range=[r(100 * KNeighborsClassifier(5).fit(*train_test_split(IX, IY, test_size=0.2, random_state=s, stratify=IY)[0::2])
                             .score(*train_test_split(IX, IY, test_size=0.2, random_state=s, stratify=IY)[1::2]), 1) for s in range(5)])
miss = [i for i in range(len(d_)) if pr[i] != d_[i]]
N["L8"]["miss"] = [[*r(b_[i], 1), NAMES[d_[i]], NAMES[pr[i]]] for i in miss]
N["L8"]["py"] = run('''
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)                    # 1. load
print("data:", X.shape)
X_tr, X_te, y_tr, y_te = train_test_split(           # 2. split
    X, y, test_size=0.2, random_state=1, stratify=y)
print("train:", len(y_tr), " test:", len(y_te))
model = KNeighborsClassifier(n_neighbors=5)          # 3. choose
model.fit(X_tr, y_tr)                                # 4. learn
print("first 5 guesses:", model.predict(X_te[:5]))   # 5. predict
print("first 5 answers:", y_te[:5])
print("test accuracy:", round(model.score(X_te, y_te), 3))  # 6. check
''')

json.dump(N, open(os.path.join(HERE, "u1_numbers.json"), "w"), indent=1)
for kk in ["L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8"]:
    print(kk, {a: b for a, b in N[kk].items() if a not in ("py", "sms", "rules", "darts", "co2_y", "split_scores")})
    print(N[kk]["py"]["out"]); print()
print("curve train", N["curve"]["train_err"]); print("curve test", N["curve"]["test_err"])
