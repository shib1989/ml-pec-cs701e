"""make_numbers_v2.py: numbers for the v2 additions to Unit 4 of Machine Learning (PEC-CS701E) (19 Dec 2026).
- L37: batch, stochastic and mini-batch gradient descent on the six real diabetes patients of Lectures 9-10
  (scikit-learn diabetes rows [189, 4, 50, 76, 249, 215]; BMI measured from its mean 27.5; cost J = MSE).
- "It fails here -> use this instead" experiments for L32, L34, L35, L36, L37, L39 (real data unless marked synthetic).
- L37 loss vs error: training loss and test error of a small network, epoch by epoch.
- L39 learning curves on digits: network vs SVM vs logistic regression as the training set grows.
Writes u4_v2_numbers.json. Run: python3 make_numbers_v2.py   (about 1 minute on CPU)"""
import json, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda v, k=4: round(float(v), k)
N = {}

# ======================= L37: three kinds of gradient descent =======================
from sklearn.datasets import load_diabetes
D = load_diabetes(scaled=False); ROWS = [189, 4, 50, 76, 249, 215]
bmi = D.data[ROWS, 2]; y = D.target[ROWS].astype(float)
assert bmi.tolist() == [20.2, 23.0, 25.7, 29.0, 32.0, 35.1] and y.tolist() == [79, 135, 155, 170, 215, 263]
xbar = bmi.mean(); x = bmi - xbar
assert abs(xbar - 27.5) < 1e-9
def J(t0, t1): return float(((t0 + t1 * x - y) ** 2).mean())
ne = np.linalg.lstsq(np.c_[np.ones(6), x], y, rcond=None)[0]
ALPHA, EPOCHS = 0.01, 30
rng = np.random.default_rng(0); ORDERS = [rng.permutation(6) for _ in range(EPOCHS)]
def run(bs):
    t = np.zeros(2); path = [t.copy()]; cost = [J(*t)]; first = None; per_pass = [J(*t)]
    for ep in range(EPOCHS):
        idx = ORDERS[ep] if bs < 6 else np.arange(6)
        for k in range(0, 6, bs):
            b = idx[k:k + bs]; e = t[0] + t[1] * x[b] - y[b]
            g = np.array([2 * e.mean(), 2 * (e * x[b]).mean()])
            if first is None: first = dict(rows=b.tolist(), e=e.round(2).tolist(), g=g.round(2).tolist())
            t = t - ALPHA * g; path.append(t.copy()); cost.append(J(*t))
            if first is not None and "t" not in first: first["t"] = t.round(3).tolist()
        per_pass.append(J(*t))
    return dict(path=np.array(path).round(3).tolist(), cost=[R(c, 1) for c in cost], per_pass=[R(c, 1) for c in per_pass],
                first=first, updates=len(path) - 1, end=t.round(2).tolist(), end_cost=R(J(*t), 1))
G = dict(bmi=bmi.tolist(), y=y.tolist(), xbar=R(xbar, 2), x=x.round(1).tolist(), alpha=ALPHA, epochs=EPOCHS,
         orders=[o.tolist() for o in ORDERS], J0=R(J(0, 0), 1), ne=ne.round(3).tolist(), J_ne=R(J(*ne), 1))
G["batch"], G["mini"], G["sgd"] = run(6), run(2), run(1)
# hand checks shown on screen
b1 = G["batch"]["first"]; assert b1["g"] == [-339.0, -586.03] and b1["t"] == [3.39, 5.86]
assert G["batch"]["updates"] == 30 and G["mini"]["updates"] == 90 and G["sgd"]["updates"] == 180
s1 = G["sgd"]["first"]; r1 = s1["rows"][0]
assert abs(s1["g"][0] - 2 * (-y[r1])) < 0.01 and abs(s1["g"][1] - 2 * (-y[r1]) * x[r1]) < 0.01
assert G["sgd"]["end_cost"] < G["mini"]["end_cost"] < G["batch"]["end_cost"]          # per pass: more updates, closer
assert max(G["sgd"]["cost"]) > G["J0"]                                                # but SGD's cost jumps up at times
G["J_check"] = R(J(0, 0), 1); assert G["J_check"] == 32130.8 and abs(G["J_ne"] - 120.2) < 0.05
N["gd3"] = G

# ======================= L32 fail: plain least squares with 65 features, 100 patients -> Ridge =======================
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import train_test_split
Xd, yd = load_diabetes(return_X_y=True)
pl, rg, lams = [], [], []
for s in range(10):
    a, b, c, d = train_test_split(Xd, yd, train_size=100, random_state=s)
    p = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), LinearRegression()).fit(a, c)
    r = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(),
                      RidgeCV(alphas=np.logspace(-2, 4, 30))).fit(a, c)
    pl.append(((p.predict(b) - d) ** 2).mean()); rg.append(((r.predict(b) - d) ** 2).mean()); lams.append(r[-1].alpha_)
    if s == 0: tr0 = (((p.predict(a) - c) ** 2).mean(), ((r.predict(a) - c) ** 2).mean())
N["l32_fail"] = dict(n_train=100, n_test=len(yd) - 100, n_feat=65, plain=R(np.mean(pl), 0), ridge=R(np.mean(rg), 0),
                     plain_runs=[R(v, 0) for v in pl], ridge_runs=[R(v, 0) for v in rg], train_plain=R(tr0[0], 0), train_ridge=R(tr0[1], 0),
                     lam_median=R(np.median(lams), 1), wins=int(sum(r_ < p_ for r_, p_ in zip(rg, pl))))
assert N["l32_fail"]["plain"] > 3 * N["l32_fail"]["ridge"] and N["l32_fail"]["wins"] == 10

# ======================= L34 fail: plain ARIMA misses the yearly wave =======================
import pandas as pd
import statsmodels.api as sm
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
def recursive(lags):
    df = pd.DataFrame({f"lag{k}": co2.shift(k) for k in lags}); df["target"] = co2; df = df.dropna()
    lr = LinearRegression().fit(df[:-24].drop(columns="target"), df[:-24].target)
    hist = list(co2[:-24].values); out = []
    for h in range(24):
        row = pd.DataFrame([[hist[-k] for k in lags]], columns=[f"lag{k}" for k in lags]); p = lr.predict(row)[0]
        out.append(p); hist.append(p)
    return np.array(out)
test = co2[-24:].values
p12, p2 = recursive((1, 2, 12)), recursive((1, 2))
U = json.load(open(os.path.join(HERE, "u4_numbers.json")))
N["l34_fail"] = dict(lag12=p12.round(2).tolist(), lag2=p2.round(2).tolist(), mae_lag12=R(np.abs(p12 - test).mean(), 3),
                     mae_lag2=R(np.abs(p2 - test).mean(), 3), mae_plain=U["L34"]["arima"]["mae_plain"], mae_seas=U["L34"]["arima"]["mae_seas"])
F = N["l34_fail"]; assert F["mae_seas"] < F["mae_lag12"] < F["mae_plain"] < F["mae_lag2"]

# ======================= L35 fail: one perceptron on a curved border (synthetic moons) -> MLP =======================
from sklearn.datasets import make_moons, load_digits
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.neural_network import MLPClassifier
Xm, ym = make_moons(400, noise=0.2, random_state=0)
a, b, c, d = train_test_split(Xm, ym, test_size=0.3, random_state=0)
per = Perceptron(random_state=0).fit(a, c); mlp = MLPClassifier((16, 16), max_iter=3000, random_state=0).fit(a, c)
gx, gy = np.meshgrid(np.linspace(-1.6, 2.6, 85), np.linspace(-1.2, 1.7, 60)); G2 = np.c_[gx.ravel(), gy.ravel()]
N["l35_fail"] = dict(per=R(per.score(b, d), 3), mlp=R(mlp.score(b, d), 3), n_train=len(c), n_test=len(d),
                     test_x=b.round(3).tolist(), test_y=d.tolist(), gx=gx[0].round(3).tolist(), gy=gy[:, 0].round(3).tolist(),
                     per_grid=per.predict(G2).reshape(gx.shape).tolist(), mlp_grid=mlp.predict(G2).reshape(gx.shape).tolist())
assert N["l35_fail"]["mlp"] - N["l35_fail"]["per"] > 0.15

# ======================= digits split used in Unit 4 (same as make_numbers.py) =======================
Xg, yg = load_digits(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(Xg / 16, yg, test_size=0.3, random_state=0)

# ======================= L36 fail: step size too big -> training breaks =======================
st = {}
for lr in (0.1, 1.0, 5.0):
    net = MLPClassifier((32,), solver="sgd", momentum=0.0, learning_rate_init=lr, max_iter=30, random_state=0).fit(Xtr, ytr)
    st[str(lr)] = dict(acc=R(net.score(Xte, yte), 3), curve=[R(v) for v in net.loss_curve_])
N["l36_fail"] = st
assert st["5.0"]["acc"] < 0.15 and st["1.0"]["acc"] > 0.9 and st["1.0"]["acc"] > st["0.1"]["acc"]

# ======================= L37: loss vs error, epoch by epoch (100 training digits) =======================
from sklearn.metrics import log_loss
idx = np.arange(100)
net = MLPClassifier((64,), solver="adam", learning_rate_init=0.01, max_iter=1, warm_start=True, random_state=0, alpha=0.0)
tl, te, tel = [], [], []
for ep in range(150):
    net.fit(Xtr[idx], ytr[idx])
    tl.append(log_loss(ytr[idx], net.predict_proba(Xtr[idx]), labels=range(10)))
    te.append(1 - net.score(Xte, yte)); tel.append(log_loss(yte, net.predict_proba(Xte), labels=range(10)))
N["l37_lve"] = dict(n_train=100, n_test=len(yte), train_loss=[R(v) for v in tl], test_err=[R(v) for v in te], test_loss=[R(v) for v in tel],
                    best_err_epoch=int(np.argmin(te)) + 1, best_loss_epoch=int(np.argmin(tel)) + 1,
                    train_acc_end=R(net.score(Xtr[idx], ytr[idx]), 3))
V = N["l37_lve"]; assert V["train_loss"][-1] < V["train_loss"][49] < V["train_loss"][0] and V["test_loss"][-1] > min(V["test_loss"])

# ======================= L37 fail: the wrong loss for classes (MSE) -> cross-entropy =======================
Y1 = np.eye(10)[ytr]; wl = {}
for loss in ("ce", "mse"):
    W = np.zeros((64, 10)); bb = np.zeros(10); acc = {}
    for it in range(1, 201):
        z = Xtr @ W + bb; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        dd = p - Y1
        g = dd / len(Y1) if loss == "ce" else p * (dd - (dd * p).sum(1, keepdims=True)) / len(Y1)   # chain rule through softmax
        W -= 0.5 * Xtr.T @ g; bb -= 0.5 * g.sum(0)
        if it in (10, 25, 50, 100, 200): acc[it] = R(((Xte @ W + bb).argmax(1) == yte).mean(), 3)
    wl[loss] = acc
N["l37_fail"] = dict(steps=[10, 25, 50, 100, 200], ce=[wl["ce"][k] for k in (10, 25, 50, 100, 200)],
                     mse=[wl["mse"][k] for k in (10, 25, 50, 100, 200)], alpha=0.5)
assert N["l37_fail"]["ce"][-1] - N["l37_fail"]["mse"][-1] > 0.08

# ======================= L39: when deep learning is good: learning curves on digits =======================
from sklearn.svm import SVC
sizes = [20, 50, 100, 200, 500, len(ytr)]; lc = {k: [] for k in ("mlp", "svm", "log")}
for n_ in sizes:
    acc = {k: [] for k in lc}
    for s in range(3):
        i = np.random.default_rng(s).choice(len(ytr), n_, replace=False)
        acc["mlp"].append(MLPClassifier((64,), max_iter=500, random_state=s).fit(Xtr[i], ytr[i]).score(Xte, yte))
        acc["svm"].append(SVC().fit(Xtr[i], ytr[i]).score(Xte, yte))
        acc["log"].append(LogisticRegression(max_iter=3000).fit(Xtr[i], ytr[i]).score(Xte, yte))
    for k in lc: lc[k].append(R(np.mean(acc[k]), 3))
N["l39_lc"] = dict(sizes=sizes, **lc)
assert lc["mlp"][-1] > lc["mlp"][0] + 0.3

# ======================= L39 fail: a small table -> logistic regression is as good (and needs no tuning) =======================
from sklearn.datasets import load_wine, load_breast_cancer
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
tab = {}
for name, ld in (("wine", load_wine), ("cancer", load_breast_cancer)):
    X_, y_ = ld(return_X_y=True); cv = StratifiedKFold(5, shuffle=True, random_state=0)
    mods = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
            "tree": DecisionTreeClassifier(max_depth=3, random_state=0),
            "mlp_scaled": make_pipeline(StandardScaler(), MLPClassifier((64, 64), max_iter=1000, random_state=0)),
            "mlp_raw": MLPClassifier((64, 64), max_iter=1000, random_state=0)}
    tab[name] = {k: R(cross_val_score(m, X_, y_, cv=cv).mean(), 3) for k, m in mods.items()}
    tab[name]["rows"], tab[name]["cols"] = int(X_.shape[0]), int(X_.shape[1])
N["l39_fail"] = tab
assert tab["wine"]["mlp_raw"] < 0.6 and tab["wine"]["logistic"] >= tab["wine"]["mlp_scaled"]

json.dump(N, open(os.path.join(HERE, "u4_v2_numbers.json"), "w"), indent=1, default=float)
print("wrote u4_v2_numbers.json")
print("gd3 first", G["batch"]["first"], G["mini"]["first"], G["sgd"]["first"])
print("gd3 end", {k: (G[k]["end"], G[k]["end_cost"], max(G[k]["cost"])) for k in ("batch", "mini", "sgd")})
print("gd3 per pass", {k: [G[k]["per_pass"][e] for e in (1, 5, 10, 20, 30)] for k in ("batch", "mini", "sgd")})
print("l32", {k: v for k, v in N["l32_fail"].items() if "runs" not in k})
print("l34", {k: v for k, v in N["l34_fail"].items() if "mae" in k})
print("l35", N["l35_fail"]["per"], N["l35_fail"]["mlp"])
print("l36", {k: (v["acc"], v["curve"][:2], v["curve"][-1]) for k, v in st.items()})
print("l37 lve", V["train_loss"][0], V["train_loss"][49], V["train_loss"][-1], V["test_err"][0], V["test_err"][49], V["test_err"][-1], V["best_err_epoch"], V["best_loss_epoch"], V["train_acc_end"])
print("l37 fail", N["l37_fail"])
print("l39 lc", N["l39_lc"]); print("l39 tab", tab)
