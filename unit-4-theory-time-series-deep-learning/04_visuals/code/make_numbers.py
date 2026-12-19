"""make_numbers.py: every number used on the Unit 4 slides and pictures of Machine Learning (PEC-CS701E).
Runs each Python snippet in snippets/ and stores its code and REAL output; computes the worked examples and
the data behind the figures; asserts the hand-worked numbers. Writes u4_numbers.json.
Run: python3 make_numbers.py   (about 30 s on CPU)"""
import json, os, subprocess, sys, warnings
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_numbers as NN

N = {}
def snip(name):
    f = os.path.join(HERE, "snippets", name)
    out = subprocess.run([sys.executable, f], capture_output=True, text=True, check=True, cwd=HERE).stdout
    return {"code": open(f).read(), "out": out}
R = lambda v, k=4: round(float(v), k)

# ---------------- L30 PAC ----------------
def pac_m(H, eps, delta): return int(np.ceil((np.log(H) + np.log(1 / delta)) / eps))
L = {}
L["mango"] = dict(H=100, eps=0.1, delta=0.05, lnH=R(np.log(100), 3), ln1d=R(np.log(20), 3),
                  raw=R((np.log(100) + np.log(20)) / 0.1, 2), m=pac_m(100, 0.1, 0.05))
assert L["mango"]["m"] == 77 and L["mango"]["lnH"] == 4.605 and L["mango"]["ln1d"] == 2.996
L["table"] = [[h, e, d, pac_m(h, e, d)] for h, e, d in
              [(100, 0.1, 0.05), (100, 0.05, 0.05), (100, 0.1, 0.01), (10**6, 0.1, 0.05), (3**10, 0.1, 0.05)]]
L["conj"] = dict(n=10, H=3**10, lnH=R(np.log(3**10), 2), m=pac_m(3**10, 0.1, 0.05))
# simulation: true rule "ripe if softness >= 60", softness uniform 1..100, learner = smallest ripe softness seen
rng = np.random.default_rng(0)
ms = list(range(5, 101, 5)); share = []
for m in ms:
    bad = 0
    for run in range(4000):
        x = rng.integers(1, 101, size=m)
        t = x[x >= 60].min() if (x >= 60).any() else 101
        bad += (t - 60) / 100 > 0.1
    share.append(bad / 4000)
L["sim"] = dict(m=ms, share=share, theory=[R(0.89 ** m, 4) for m in ms],
                m_true=int(np.ceil(np.log(0.05) / np.log(0.89))))
assert L["sim"]["m_true"] == 26
L["py"] = snip("l30_pac.py")
N["L30"] = L

# ---------------- L31 VC ----------------
from sklearn.svm import SVC
from itertools import product
L = {}
P3 = np.array([[2, 2], [6, 3], [3, 6]], float)
labs = []
for lab in product([0, 1], repeat=3):
    lab = list(lab)
    if len(set(lab)) == 1:
        labs.append(dict(lab=lab, w=None, b=None, ok=True)); continue
    s = SVC(kernel="linear", C=1e6).fit(P3, lab)
    labs.append(dict(lab=lab, w=s.coef_[0].tolist(), b=float(s.intercept_[0]), ok=bool(s.score(P3, lab) == 1)))
assert all(d["ok"] for d in labs) and len(labs) == 8
L["three"] = dict(points=P3.tolist(), labs=labs)
P4 = np.array([[2, 2], [6, 2], [6, 6], [2, 6]], float); lab4 = [1, 0, 1, 0]   # XOR corners
s4 = SVC(kernel="linear", C=1e6).fit(P4, lab4)
L["four"] = dict(points=P4.tolist(), lab=lab4, best=int(round(s4.score(P4, lab4) * 4)))
assert L["four"]["best"] < 4
# 4 points: how many of the 16 labellings can a line make? (brute force with SVC)
ok4 = sum(1 for lab in product([0, 1], repeat=4) if len(set(lab)) == 1 or
          SVC(kernel="linear", C=1e6).fit(P4, list(lab)).score(P4, list(lab)) == 1)
L["four"]["made"] = ok4
assert ok4 == 14
# thresholds on a line: x >= t is positive. 2 points: (+, -) with x1 < x2 impossible
def thr_labels(pts):
    ts = [p - 0.5 for p in pts] + [pts[-1] + 0.5]
    return {tuple(int(p >= t) for p in pts) for t in ts}
L["thr"] = dict(one=len(thr_labels([4])), two=len(thr_labels([2, 5])), missing=[list(m) for m in set(product([0, 1], repeat=2)) - thr_labels([2, 5])])
assert L["thr"]["one"] == 2 and L["thr"]["two"] == 3 and L["thr"]["missing"] == [[1, 0]]
# VC bound (Blumer et al. 1989; Mitchell 1997 eq. 7.7): m >= (1/eps)(4 log2(2/delta) + 8 d log2(13/eps))
def vc_m(d, eps, delta): return (4 * np.log2(2 / delta) + 8 * d * np.log2(13 / eps)) / eps
L["vcb"] = dict(d=3, eps=0.1, delta=0.05, a=R(4 * np.log2(40), 2), bterm=R(8 * 3 * np.log2(130), 2),
                m=int(np.ceil(vc_m(3, 0.1, 0.05))), m10=int(np.ceil(vc_m(11, 0.1, 0.05))))
assert L["vcb"]["a"] == 21.29 and L["vcb"]["m"] == 1899
L["py"] = snip("l31_vc.py")
N["L31"] = L

# ---------------- L32 bias-variance + regularisation ----------------
L = {}
f = lambda x: np.sin(2 * np.pi * x)
# v2 (19 Dec): fixed design, as in ESL 7.3: the same 10 x positions every time, only the noise in y is new.
# Each "training set" = 10 noisy points. The same 300 sets are used for every degree (and by the L32 video).
rng = np.random.default_rng(1)
n = 10; sigma = 0.3; runs = 300
xs = np.linspace(0, 1, n); xt = np.linspace(0, 1, 101)
YS = f(xs) + rng.normal(0, sigma, (runs, n))
degs = list(range(1, 10)); bias2, var, train_mse = [], [], []; fits = {}; avg = {}
for d in degs:
    preds = np.array([np.polyval(np.polyfit(xs, yv, d), xt) for yv in YS])
    tr = np.mean([((np.polyval(np.polyfit(xs, yv, d), xs) - yv) ** 2).mean() for yv in YS])
    b2 = ((preds.mean(0) - f(xt)) ** 2).mean(); vv = preds.var(0).mean()
    assert abs(b2 + vv - ((preds - f(xt)) ** 2).mean()) < 1e-9          # the identity: bias^2 + variance = mean squared miss of the truth
    bias2.append(R(b2)); var.append(R(vv)); train_mse.append(R(tr))
    if d in (1, 3, 9): fits[d] = preds[:20].round(3).tolist(); avg[d] = preds.mean(0).round(4).tolist()
L["bv"] = dict(degs=degs, bias2=bias2, var=var, noise=R(sigma ** 2), total=[R(b + v + sigma ** 2) for b, v in zip(bias2, var)],
               train_mse=train_mse, n=n, runs=runs, sigma=sigma, xs=xs.round(4).tolist(), sets=YS[:20].round(3).tolist(),
               xt=xt.round(4).tolist(), ft=f(xt).round(4).tolist(), fits={str(k): v for k, v in fits.items()},
               avg={str(k): v for k, v in avg.items()})
best = degs[int(np.argmin([b + v for b, v in zip(bias2, var)]))]
L["bv"]["best"] = best
assert best == 3 and bias2[0] > bias2[2] and var[8] > 10 * var[2] and train_mse[8] < 1e-6   # degree 9 passes through all 10 points
# regularisation moves degree 9 along the bias-variance curve: Ridge on the same 300 sets (powers of t = 2x - 1)
from sklearn.linear_model import Ridge
Tp = lambda x: np.vander(2 * x - 1, 10, increasing=True)[:, 1:]
lams = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
rb, rv = [], []
for lam in lams:
    P_ = np.array([Ridge(alpha=lam).fit(Tp(xs), yv).predict(Tp(xt)) for yv in YS])
    rb.append(R(((P_.mean(0) - f(xt)) ** 2).mean())); rv.append(R(P_.var(0).mean()))
L["ridge_bv"] = dict(lams=lams, bias2=rb, var=rv, total=[R(b + v + sigma ** 2) for b, v in zip(rb, rv)])
L["ridge_bv"]["best"] = lams[int(np.argmin(L["ridge_bv"]["total"]))]
assert rb[-1] > rb[0] and rv[-1] < rv[0] and min(L["ridge_bv"]["total"]) < L["bv"]["total"][8]
L["pen"] = dict(w=[3, -4], l1=7, l2=25, mse=2.0, lam=0.1, ridge=R(2.0 + 0.1 * 25, 2), lasso=R(2.0 + 0.1 * 7, 2))
assert L["pen"]["ridge"] == 4.5 and L["pen"]["lasso"] == 2.7
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import lasso_path, Ridge, LassoCV
Xd, yd = load_diabetes(return_X_y=True); Xd = StandardScaler().fit_transform(Xd)
names = load_diabetes().feature_names
alphas = np.logspace(-2, 2, 40)
_, lc, _ = lasso_path(Xd, yd, alphas=alphas)
rc = np.array([Ridge(alpha=a * 100).fit(Xd, yd).coef_ for a in alphas]).T
L["paths"] = dict(alphas=alphas.round(5).tolist(), lasso=lc.round(3).tolist(), ridge=rc.round(3).tolist(), names=names)
cv = LassoCV(cv=5).fit(Xd, yd)
L["cv"] = dict(alpha=R(cv.alpha_, 3), alphas=cv.alphas_.round(5).tolist(), mse=cv.mse_path_.mean(1).round(2).tolist())
L["py"] = snip("l32_reg.py")
N["L32"] = L

# ---------------- L33 time series ----------------
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.seasonal import seasonal_decompose
co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
L = {}
L["series"] = dict(t=[d.strftime("%Y-%m") for d in co2.index], y=co2.round(2).tolist(),
                   first=R(co2.iloc[0], 1), last=R(co2.iloc[-1], 1), n=len(co2), weeks=2284, missing=59)
dec = seasonal_decompose(co2, model="additive", period=12)
L["dec"] = dict(trend=dec.trend.round(3).fillna(-1).tolist(), seasonal=dec.seasonal.round(3).tolist(),
                resid=dec.resid.round(3).fillna(0).tolist())
seas = dec.seasonal.iloc[:12]
mon = {d.month: v for d, v in zip(dec.seasonal.index[:12], seas)}
L["dec"]["peak_month"] = int(max(mon, key=mon.get)); L["dec"]["low_month"] = int(min(mon, key=mon.get))
L["dec"]["swing"] = R(max(mon.values()) - min(mon.values()), 2)
a = acf(co2, nlags=36)
L["acf"] = a.round(4).tolist()
d1 = co2.diff().dropna()
L["acf_diff"] = acf(d1, nlags=36).round(4).tolist()
L["adf"] = dict(raw=R(adfuller(co2)[1], 4), diff=R(adfuller(d1)[1], 4), raw_stat=R(adfuller(co2)[0], 2), diff_stat=R(adfuller(d1)[0], 2))
L["rise"] = R(co2.iloc[-1] - co2.iloc[0], 1)
# toy autocorrelation example (example numbers): tea sales 1..6
toy = np.array([1, 2, 3, 4, 5, 6.]); dv = toy - toy.mean()
r1 = (dv[:-1] * dv[1:]).sum() / (dv ** 2).sum()
L["toy"] = dict(x=toy.tolist(), mean=3.5, ss=R((dv ** 2).sum(), 2), lag1=R((dv[:-1] * dv[1:]).sum(), 2), r1=R(r1, 3))
assert L["toy"]["ss"] == 17.5 and L["toy"]["lag1"] == 8.75 and L["toy"]["r1"] == 0.5
L["py"] = snip("l33_ts.py")
N["L33"] = L

# ---------------- L34 lags + ARIMA ----------------
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
L = {}
L["toy"] = dict(x=[1, 2, 3, 4, 5, 6], rows=[[1, 2, 3], [2, 3, 4], [3, 4, 5], [4, 5, 6]])   # lag2, lag1, target
df = pd.DataFrame({f"lag{k}": co2.shift(k) for k in (1, 2, 12)}); df["target"] = co2; df = df.dropna()
tr, te = df[:-24], df[-24:]
lr = LinearRegression().fit(tr.drop(columns="target"), tr.target)
pred = lr.predict(te.drop(columns="target"))
L["lag"] = dict(coef=lr.coef_.round(3).tolist(), icpt=R(lr.intercept_, 3), mae=R(np.abs(pred - te.target).mean(), 3),
                head=df.head(3).round(2).reset_index().astype(str).values.tolist(), pred=pred.round(2).tolist())
train, test = co2[:-24], co2[-24:]
fa = ARIMA(train, order=(1, 1, 1)).fit(); fb = ARIMA(train, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12)).fit()
pa, pb = fa.forecast(24), fb.forecast(24)
L["arima"] = dict(test_t=[d.strftime("%Y-%m") for d in test.index], test=test.round(2).tolist(),
                  plain=pa.round(2).tolist(), seas=pb.round(2).tolist(),
                  mae_plain=R(np.abs(pa - test).mean(), 3), mae_seas=R(np.abs(pb - test).mean(), 3),
                  ar=R(fb.params["ar.L1"], 3), ma=R(fb.params["ma.L1"], 3), sma=R(fb.params["ma.S.L12"], 3))
# toy AR(1) example: x_t = c + phi x_{t-1}, c = 1, phi = 0.5, x_{t-1} = 6
L["ar_toy"] = dict(c=1, phi=0.5, prev=6, next=1 + 0.5 * 6)
assert L["ar_toy"]["next"] == 4
L["py"] = snip("l34_lags.py"); L["py2"] = snip("l34_arima.py")
N["L34"] = L

# ---------------- L35 neuron, perceptron, MLP, activations ----------------
L = {}
z = np.linspace(-6, 6, 241)
sg = 1 / (1 + np.exp(-z))
L["act"] = dict(z=z.round(3).tolist())
L["vals"] = {str(v): dict(sig=R(1 / (1 + np.exp(-v))), dsig=R((1 / (1 + np.exp(-v))) * (1 - 1 / (1 + np.exp(-v)))),
                          tanh=R(np.tanh(v)), dtanh=R(1 - np.tanh(v) ** 2), relu=R(max(0, v)), drelu=1.0 if v > 0 else 0.0)
             for v in (-2.0, 0.0, 1.5)}
assert L["vals"]["0.0"]["dsig"] == 0.25
# perceptron on AND by hand: w = (0, 0), b = 0, alpha = 1, output 1 if s > 0
Xa = [(0, 0), (0, 1), (1, 0), (1, 1)]; ya = [0, 0, 0, 1]
w = [0.0, 0.0]; b = 0.0; trace = []
for ep in range(1, 10):
    errs = 0
    for (x1, x2), t in zip(Xa, ya):
        s = w[0] * x1 + w[1] * x2 + b; o = 1 if s > 0 else 0
        if o != t:
            w = [w[0] + (t - o) * x1, w[1] + (t - o) * x2]; b += (t - o); errs += 1
            trace.append(dict(ep=ep, x=[x1, x2], t=t, o=o, w=list(w), b=b))
    if errs == 0: break
L["and"] = dict(trace=trace, w=w, b=b, epochs=ep)
assert all((1 if w[0] * x1 + w[1] * x2 + b > 0 else 0) == t for (x1, x2), t in zip(Xa, ya))
# the umbrella neuron (L35 worked example): same inputs as L36's h1
L["umb"] = dict(x=list(NN.X), w=[NN.W0["w1"], NN.W0["w2"]], b=NN.W0["b1"], z=R(NN.F1["z1"]), h=R(NN.F1["h1"]))
# vanishing gradients: best case product of sigmoid slopes over n layers
L["vanish"] = dict(layers=list(range(1, 11)), sig=[0.25 ** k for k in range(1, 11)], s10=0.25 ** 10)
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
Xg, yg = load_digits(return_X_y=True); Xtr, Xte, ytr, yte = train_test_split(Xg / 16, yg, test_size=0.3, random_state=0)
deep = {}
for act in ["logistic", "tanh", "relu"]:
    net = MLPClassifier(hidden_layer_sizes=(16,) * 8, activation=act, max_iter=200, random_state=0).fit(Xtr, ytr)
    deep[act] = dict(acc=R(net.score(Xte, yte), 3), curve=[R(v, 4) for v in net.loss_curve_],
                     first_layer_grad=None)
L["deep"] = deep
assert deep["logistic"]["acc"] < 0.2 and deep["relu"]["acc"] > 0.85
L["py"] = snip("l35_mlp.py")
N["L35"] = L

# ---------------- L36 forward / backward ----------------
L = {}
f4 = lambda d: {k: R(v) for k, v in d.items()}
L["x"] = list(NN.X); L["y"] = NN.Y; L["alpha"] = NN.ALPHA; L["w0"] = NN.W0
L["f1"] = f4(NN.F1); L["f2"] = f4(NN.F2)
L["b"] = {k: R(v) for k, v in NN.B1.items() if not isinstance(v, dict)}
L["g"] = f4(NN.B1["g"]); L["new"] = f4(NN.B1["new"])
L["drop_pct"] = R(100 * (NN.F1["L"] - NN.F2["L"]) / NN.F1["L"], 1)
# 50 more steps: loss keeps falling
p = dict(NN.W0); losses = []
for k in range(61):
    fw = NN.forward(p); losses.append(R(fw["L"])); p = NN.backward(p, fw)["new"]
L["losses"] = losses
L["py"] = snip("l36_backprop.py")
assert f"loss = {L['f1']['L']:.4f}" in L["py"]["out"] and f"loss = {L['f2']['L']:.4f}" in L["py"]["out"]
N["L36"] = L

# ---------------- L37 losses, optimisers, dropout, batch norm ----------------
L = {}
yhs = [0.9, 0.5, 0.1]
L["loss_ex"] = [dict(yh=v, mse=R(0.5 * (1 - v) ** 2), ce=R(-np.log(v))) for v in yhs]
assert L["loss_ex"][2]["ce"] == 2.3026 and L["loss_ex"][0]["ce"] == 0.1054
curves = {}
for solver in ["sgd", "adam"]:
    net = MLPClassifier(hidden_layer_sizes=(32,), solver=solver, momentum=0.0, learning_rate_init=0.01, max_iter=30,
                        random_state=0).fit(Xtr, ytr)
    curves[solver] = dict(curve=[R(v) for v in net.loss_curve_], acc=R(net.score(Xte, yte), 3))
L["opt"] = curves
batch = np.array([2., 4., 6., 8.]); mu = batch.mean(); sd = batch.std()
L["bn"] = dict(x=batch.tolist(), mean=mu, var=R(batch.var(), 3), sd=R(sd, 3), out=((batch - mu) / sd).round(2).tolist())
assert L["bn"]["out"] == [-1.34, -0.45, 0.45, 1.34]
rng = np.random.default_rng(3)
L["drop"] = dict(h=[0.6, 0.2, 0.9, 0.4, 0.7, 0.3], mask=[1, 0, 1, 1, 0, 1], p=0.5)
L["drop"]["out"] = [R(h * m / (1 - 0.5), 2) for h, m in zip(L["drop"]["h"], L["drop"]["mask"])]
L["py"] = snip("l37_opt.py")
N["L37"] = L

# ---------------- L38 representations ----------------
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsClassifier
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
L = {}
ae = MLPRegressor(hidden_layer_sizes=(32, 2, 32), activation="tanh", max_iter=800, learning_rate_init=0.003, tol=1e-7,
                  n_iter_no_change=50, random_state=0).fit(Xtr, Xtr)
def code(Z): return np.tanh(np.tanh(Z @ ae.coefs_[0] + ae.intercepts_[0]) @ ae.coefs_[1] + ae.intercepts_[1])
ctr, cte = code(Xtr), code(Xte)
pca = PCA(2).fit(Xtr)
L["ae"] = dict(code=cte.round(3).tolist(), y=yte.tolist(), err=R(((ae.predict(Xte) - Xte) ** 2).mean()),
               knn=R(KNeighborsClassifier(5).fit(ctr, ytr).score(cte, yte), 3),
               pca_err=R(((pca.inverse_transform(pca.transform(Xte)) - Xte) ** 2).mean()),
               pca_knn=R(KNeighborsClassifier(5).fit(pca.transform(Xtr), ytr).score(pca.transform(Xte), yte), 3),
               orig=Xte[:6].round(3).tolist(), rebuilt=np.clip(ae.predict(Xte[:6]), 0, 1).round(3).tolist(), first=cte[0].round(2).tolist())
assert L["ae"]["knn"] > L["ae"]["pca_knn"] and L["ae"]["err"] < L["ae"]["pca_err"]
# transfer from digits 0-4 to digits 5-9 with few labels (an honest small test)
A = yg < 5; Bm = ~A; Xg2 = Xg / 16
src = MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=0).fit(Xg2[A], yg[A])
feat = lambda Z: np.maximum(0, Z @ src.coefs_[0] + src.intercepts_[0])
XB, yB = Xg2[Bm], yg[Bm]; res = {}
for nper in (3, 10):
    r = []
    for seed in range(5):
        rg = np.random.default_rng(seed)
        idx = np.concatenate([rg.choice(np.where(yB == k)[0], nper, replace=False) for k in range(5, 10)])
        rest = np.setdiff1d(np.arange(len(yB)), idx)
        raw = LogisticRegression(max_iter=3000).fit(XB[idx], yB[idx]).score(XB[rest], yB[rest])
        tr_ = LogisticRegression(max_iter=3000).fit(feat(XB[idx]), yB[idx]).score(feat(XB[rest]), yB[rest])
        r.append((raw, tr_))
    m_ = np.mean(r, 0); res[str(nper)] = dict(raw=R(m_[0], 3), reuse=R(m_[1], 3))
L["transfer"] = res
assert res["3"]["raw"] > res["3"]["reuse"]          # on tiny, easy digits reuse does not help (the failure case)
# toy embedding table (example numbers)
L["emb"] = dict(words=["Howrah", "Sealdah", "biryani", "rosogolla"], vec=[[0.9, 0.1], [0.85, 0.15], [0.1, 0.8], [0.15, 0.95]])
L["py"] = snip("l38_autoencoder.py")
assert f"{L['ae']['err']:.4f}" in L["py"]["out"]
N["L38"] = L

# ---------------- L39 network in Python ----------------
from sklearn.metrics import confusion_matrix
L = {}
net = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", solver="adam", max_iter=300, random_state=0).fit(Xtr, ytr)
pr = net.predict(Xte); cm = confusion_matrix(yte, pr)
wrong = np.where(pr != yte)[0]
L["net"] = dict(acc=R(net.score(Xte, yte), 3), train=R(net.score(Xtr, ytr), 3), curve=[R(v) for v in net.loss_curve_],
                wrong=len(wrong), cm=cm.tolist(), ex_wrong=[dict(img=Xte[i].round(3).tolist(), true=int(yte[i]), pred=int(pr[i]))
                                                              for i in wrong[:6]],
                n_all=len(yg), n_test=len(yte), weights=int(sum(w.size for w in net.coefs_ + net.intercepts_)))
assert L["net"]["weights"] == 64 * 64 + 64 + 64 * 10 + 10
# one test digit and its 10 output chances
pp = net.predict_proba(Xte[:1])[0]
L["one"] = dict(img=Xte[0].round(3).tolist(), true=int(yte[0]), probs=pp.round(3).tolist(), pred=int(pp.argmax()))
# hidden size sweep (for the "try it" slide)
sw = {}
for hs in (4, 16, 64):
    sw[str(hs)] = R(MLPClassifier(hidden_layer_sizes=(hs,), max_iter=300, random_state=0).fit(Xtr, ytr).score(Xte, yte), 3)
L["sweep"] = sw
L["py"] = snip("l39_mlp_digits.py")
assert f"{L['net']['acc']}" in L["py"]["out"] or f"{L['net']['acc']:.3f}" in L["py"]["out"]
N["L39"] = L

json.dump(N, open(os.path.join(HERE, "u4_numbers.json"), "w"), indent=1, default=float)
print("wrote u4_numbers.json")
for k in ("L30", "L31", "L32", "L33", "L34", "L35", "L36", "L37", "L38", "L39"):
    for p in ("py", "py2"):
        if p in N[k]: print(f"--- {k} {p}\n{N[k][p]['out']}", end="")
print("L32 best degree", N["L32"]["bv"]["best"], "bias2", N["L32"]["bv"]["bias2"][:4], "var", N["L32"]["bv"]["var"][:10])
print("L33", N["L33"]["adf"], N["L33"]["dec"]["peak_month"], N["L33"]["dec"]["low_month"], N["L33"]["dec"]["swing"])
print("L34", N["L34"]["lag"]["coef"], N["L34"]["arima"]["mae_plain"], N["L34"]["arima"]["mae_seas"])
print("L35 and", N["L35"]["and"]["w"], N["L35"]["and"]["b"], N["L35"]["and"]["epochs"], len(N["L35"]["and"]["trace"]), {k: v["acc"] for k, v in N["L35"]["deep"].items()})
print("L37", N["L37"]["opt"]["sgd"]["acc"], N["L37"]["opt"]["adam"]["acc"], N["L37"]["loss_ex"])
print("L38", {k: v for k, v in N["L38"]["ae"].items() if k in ("err", "knn", "pca_err", "pca_knn", "first")}, N["L38"]["transfer"])
print("L39", N["L39"]["net"]["acc"], N["L39"]["net"]["wrong"], N["L39"]["one"]["pred"], N["L39"]["sweep"])
