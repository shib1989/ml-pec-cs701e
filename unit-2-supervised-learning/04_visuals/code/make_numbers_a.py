"""make_numbers_a.py — every number on the slides, pictures and animations of Unit 2, Lectures 9-14.

Writes numbers_a.json next to this file. make_figs_a.py, make_slides_a.js, the two animation scripts and the
interactive all read it, so no number is typed by hand. Each Python slide's code is written to py_a/*.py,
run with python3, and its real stdout is kept in the JSON.
Data: scikit-learn diabetes (Efron et al. 2004), breast cancer (UCI, CC BY 4.0), iris (UCI, CC BY 4.0);
play-tennis table: Mitchell (1997) Table 3.2, a 14-row teaching example.
Run: python3 make_numbers_a.py   (CPU, under a minute)
"""
import json, os, subprocess, textwrap, warnings
import numpy as np
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "py_a"); os.makedirs(PY, exist_ok=True)
N = {}

def r(x, k=2):
    if isinstance(x, (list, tuple, np.ndarray)): return [r(v, k) for v in x]
    return round(float(x), k)

def run(name, code):
    """Write a Python slide's code to py_a/<name>.py, run it, keep its real stdout."""
    code = textwrap.dedent(code).strip("\n") + "\n"
    f = os.path.join(PY, name + ".py"); open(f, "w").write(code)
    out = subprocess.run(["python3", "-W", "ignore", f], cwd=PY, capture_output=True, text=True, check=True).stdout
    return {"file": "py_a/" + name + ".py", "code": code.rstrip("\n"), "out": out.rstrip("\n")}

# ======================= L9 / L10: six real diabetes patients =======================
D = load_diabetes(scaled=False); BMI_ALL, Y_ALL = D.data[:, 2], D.target
ROWS = [189, 4, 50, 76, 249, 215]                     # six real patients, BMI spread from 20 to 35
bmi = BMI_ALL[ROWS]; y = Y_ALL[ROWS]
assert bmi.tolist() == [20.2, 23.0, 25.7, 29.0, 32.0, 35.1] and y.tolist() == [79, 135, 155, 170, 215, 263]
def mse(t0, t1, xx=bmi, yy=y): return float((((t0 + t1 * xx) - yy) ** 2).mean())
# a guess line: y-hat = 10 * BMI - 100
g_pred = 10 * bmi - 100; g_err = g_pred - y
assert g_pred.round(1).tolist() == [102, 130, 157, 190, 220, 251] and g_err.round(1).tolist() == [23, -5, 2, 20, 5, -12]
assert round(mse(-100, 10), 1) == 187.8
A = np.c_[np.ones(6), bmi]; best6 = np.linalg.lstsq(A, y, rcond=None)[0]
full = LinearRegression().fit(BMI_ALL.reshape(-1, 1), Y_ALL)
full_mse = float(((full.predict(BMI_ALL.reshape(-1, 1)) - Y_ALL) ** 2).mean())
three = [("too flat", 169.5, 0.0), ("too steep", -300.0, 17.0), ("best for the 6", float(best6[0]), float(best6[1]))]
N["L9"] = dict(rows=ROWS, bmi=bmi.tolist(), y=y.tolist(), guess=dict(t0=-100, t1=10, pred=g_pred.round(1).tolist(),
               err=g_err.round(1).tolist(), sq=(g_err ** 2).round(1).tolist(), sum_sq=float((g_err ** 2).sum()), mse=r(mse(-100, 10), 1)),
               best6=r(best6, 3), best6_mse=r(mse(*best6), 1),
               three=[(n, r(a, 2), r(b, 3), r(mse(a, b), 1)) for n, a, b in three],
               full=dict(n=len(Y_ALL), t0=r(full.intercept_, 2), t1=r(full.coef_[0], 3), mse=r(full_mse, 1),
                         bmi_mean=r(BMI_ALL.mean(), 2), y_mean=r(Y_ALL.mean(), 2)),
               row0=dict(bmi=float(BMI_ALL[0]), y=float(Y_ALL[0]), pred=r(full.predict([[BMI_ALL[0]]])[0], 1)))
# multi-feature preview: BMI and blood pressure (bp)
two = LinearRegression().fit(D.data[:, [2, 3]], Y_ALL)
N["L9"]["two"] = dict(t=r([two.intercept_, *two.coef_], 2),
                      mse=r(((two.predict(D.data[:, [2, 3]]) - Y_ALL) ** 2).mean(), 1))
# failure case: one typing mistake (BMI 32.0 typed as 3.2) in the six patients (an example mistake)
bmi_bad = bmi.copy(); bmi_bad[4] = 3.2
bad = np.linalg.lstsq(np.c_[np.ones(6), bmi_bad], y, rcond=None)[0]
N["L9"]["typo"] = dict(bmi=bmi_bad.tolist(), t=r(bad, 2), mse_clean=r(mse(*best6), 1),
                       mse_typo=r(mse(*bad, xx=bmi_bad), 1))
N["L9"]["py"] = run("l09_linear_regression", '''
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

data = load_diabetes(scaled=False)            # 442 real patients
X = data.data[:, [2]]                         # one feature: BMI
y = data.target                               # disease progression after one year
model = LinearRegression().fit(X, y)          # finds theta_0 and theta_1
print("theta_1 (slope):    ", round(model.coef_[0], 2))
print("theta_0 (intercept):", round(model.intercept_, 2))
print("MSE on all 442:     ", round(mean_squared_error(y, model.predict(X)), 1))
print("prediction, BMI 30: ", round(model.predict([[30.0]])[0], 1))
''')

# ======================= L10: gradient descent on the same six patients =======================
XBAR = float(bmi.mean()); assert abs(XBAR - 27.5) < 1e-9
xc = bmi - XBAR
ALPHA = 0.02
def gd(alpha, steps, t=(0.0, 0.0)):
    t0, t1 = t; hist = [(t0, t1, mse(t0, t1, xc), None, None)]
    for _ in range(steps):
        e = (t0 + t1 * xc) - y
        g0, g1 = 2 * e.mean(), 2 * (e * xc).mean()
        t0, t1 = t0 - alpha * g0, t1 - alpha * g1
        hist.append((t0, t1, mse(t0, t1, xc), g0, g1))
    return hist
H = gd(ALPHA, 200)
g0_1, g1_1 = H[1][3], H[1][4]
assert round(g0_1, 2) == -339.0 and round(g1_1, 2) == -586.03
assert round(H[1][0], 2) == 6.78 and round(H[1][1], 2) == 11.72
slope_ne = float((xc * (y - y.mean())).sum() / (xc ** 2).sum()); t0_ne = float(y.mean())
assert abs(slope_ne - best6[1]) < 1e-9 and abs((t0_ne - slope_ne * XBAR) - best6[0]) < 1e-9
SHOW = [0, 1, 2, 3, 10, 25, 50, 100, 200]
N["L10"] = dict(xbar=XBAR, xc=r(xc, 1), alpha=ALPHA, J0=r(H[0][2], 1), sum_y=float(y.sum()), sum_xy=r((xc * y).sum(), 2),
                sum_x2=r((xc ** 2).sum(), 2), sum_y2=float((y ** 2).sum()),
                grad1=[r(g0_1, 2), r(g1_1, 2)], hist=[dict(step=k, t0=r(H[k][0], 2), t1=r(H[k][1], 3), J=r(H[k][2], 1)) for k in SHOW],
                path=[[r(h[0], 3), r(h[1], 4), r(h[2], 2)] for h in H],
                ne=dict(t0c=r(t0_ne, 2), t1=r(slope_ne, 3), t0raw=r(t0_ne - slope_ne * XBAR, 2), J=r(mse(t0_ne, slope_ne, xc), 1)))
# learning rate: too small, good, too big
lr = {}
for a in [0.002, 0.02, 0.04]:
    h = gd(a, 30); lr[str(a)] = [r(v[2], 1) for v in h]
assert lr["0.04"][-1] > lr["0.04"][0]          # too big: the cost grows
N["L10"]["lr"] = lr
N["L10"]["py"] = run("l10_gradient_descent", '''
import numpy as np
from sklearn.linear_model import LinearRegression

bmi = np.array([20.2, 23.0, 25.7, 29.0, 32.0, 35.1])   # six real patients
y = np.array([79, 135, 155, 170, 215, 263])
x = bmi - bmi.mean()                  # BMI measured from 27.5
t0, t1, alpha = 0.0, 0.0, 0.02        # start flat; alpha = step size
for step in range(200):
    e = (t0 + t1 * x) - y             # errors of the current line
    t0 = t0 - alpha * 2 * e.mean()
    t1 = t1 - alpha * 2 * (e * x).mean()
print("gradient descent:", round(t0, 2), round(t1, 3))
lr = LinearRegression().fit(x.reshape(-1, 1), y)
print("sklearn (exact): ", round(lr.intercept_, 2), round(lr.coef_[0], 3))
''')
assert N["L10"]["py"]["out"].splitlines()[0].split()[-2:] == [str(round(H[200][0], 2)), str(round(H[200][1], 3))]

# ======================= L11: logistic regression on tumour radius =======================
C = load_breast_cancer(); XC, YC = C.data, 1 - C.target            # y = 1 means malignant (cancer)
rad = XC[:, 0]; tex = XC[:, 1]
m1 = LogisticRegression().fit(rad.reshape(-1, 1), YC)   # default settings, as on the Python slide
th0, th1 = float(m1.intercept_[0]), float(m1.coef_[0, 0])
def sig(z): return 1 / (1 + np.exp(-z))
ex = []
for rr in [12.0, 15.0, 18.0]:
    z = th0 + th1 * rr; ex.append(dict(r=rr, z=r(z, 2), p=r(sig(z), 3)))
assert abs(ex[1]["p"] - m1.predict_proba([[15.0]])[0, 1]) < 1e-3
acc1 = float(m1.score(rad.reshape(-1, 1), YC))
m2 = LogisticRegression().fit(np.c_[rad, tex], YC)
N["L11"] = dict(n=len(YC), n_mal=int(YC.sum()), n_ben=int((1 - YC).sum()), th0=r(th0, 3), th1=r(th1, 3),
                boundary=r(-th0 / th1, 2), ex=ex, acc=r(acc1, 3),
                two=dict(t=r([m2.intercept_[0], *m2.coef_[0]], 3), acc=r(m2.score(np.c_[rad, tex], YC), 3)),
                sig=[(z, r(sig(z), 3)) for z in [-4, -2, 0, 2, 4]],
                logloss=dict(p_right=0.9, loss_right=r(-np.log(0.9), 3), p_wrong=0.1, loss_wrong=r(-np.log(0.1), 3),
                             p_half=0.5, loss_half=r(-np.log(0.5), 3)))
# a three-patient log-loss example from the fitted model (radius 12 benign, 15 malignant, 18 malignant: example labels)
lab = [0, 1, 1]
ll = [-(yy * np.log(sig(th0 + th1 * e["r"])) + (1 - yy) * np.log(1 - sig(th0 + th1 * e["r"]))) for yy, e in zip(lab, ex)]
N["L11"]["ll3"] = dict(labels=lab, each=r(ll, 3), mean=r(np.mean(ll), 3))
# linear regression on 0/1 labels: predictions outside 0..1
lin = LinearRegression().fit(rad.reshape(-1, 1), YC)
N["L11"]["lin01"] = dict(t=r([lin.intercept_, lin.coef_[0]], 3), at8=r(lin.predict([[8.0]])[0], 2), at25=r(lin.predict([[25.0]])[0], 2))
N["L11"]["py"] = run("l11_logistic_one_feature", '''
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression

data = load_breast_cancer()                   # 569 real tumours
X = data.data[:, [0]]                         # one feature: mean radius
y = 1 - data.target                           # 1 = malignant, 0 = benign
model = LogisticRegression().fit(X, y)
print("theta_0:", round(model.intercept_[0], 3))
print("theta_1:", round(model.coef_[0, 0], 3))
for radius in [12, 15, 18]:
    p = model.predict_proba([[radius]])[0, 1]  # chance of malignant
    print(f"radius {radius}: p = {p:.3f} -> class {int(p >= 0.5)}")
''')

# ======================= L12: C, L1/L2, one-vs-rest; the interactive sample =======================
rng = np.random.RandomState(7)
idx = np.r_[rng.choice(np.where(YC == 1)[0], 16, replace=False), rng.choice(np.where(YC == 0)[0], 24, replace=False)]
XS = np.c_[rad[idx], tex[idx]]; YS = YC[idx]
mu, sd = XS.mean(0), XS.std(0); ZS = (XS - mu) / sd
fits = {}
for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
    m = LogisticRegression(alpha=1 / c, tol=1e-10, max_iter=10000).fit(ZS, YS)
    fits[str(c)] = dict(b=r(m.intercept_[0], 4), w=r(m.coef_[0], 4), acc=r(m.score(ZS, YS), 3))
N["L12"] = dict(sample=dict(idx=idx.tolist(), radius=r(XS[:, 0], 2), texture=r(XS[:, 1], 2), y=YS.tolist(),
                            mu=r(mu, 4), sd=r(sd, 4)), fits=fits)
# L1 vs L2 on all 30 features (scaled), C = 0.1
Xtr, Xte, ytr, yte = train_test_split(XC, YC, test_size=0.25, random_state=0, stratify=YC)
sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
l2 = LogisticRegression(C=0.1, l1_ratio=0.0, solver="liblinear").fit(Ztr, ytr)
l1 = LogisticRegression(C=0.1, l1_ratio=1.0, solver="liblinear").fit(Ztr, ytr)
dead = LogisticRegression(C=0.001, l1_ratio=1.0, solver="liblinear").fit(Ztr, ytr)
N["L12"]["l1l2"] = dict(names=[str(n) for n in C.feature_names], w_l2=r(l2.coef_[0], 3), w_l1=r(l1.coef_[0], 3),
                        nz_l2=int((l2.coef_ != 0).sum()), nz_l1=int((l1.coef_ != 0).sum()),
                        acc_l2=r(l2.score(Zte, yte), 3), acc_l1=r(l1.score(Zte, yte), 3),
                        kept_l1=[str(C.feature_names[i]) for i in np.where(l1.coef_[0] != 0)[0]])
N["L12"]["dead"] = dict(C=0.001, nz=int((dead.coef_ != 0).sum()), acc=r(dead.score(Zte, yte), 3),
                        share_benign=r(1 - yte.mean(), 3))
assert N["L12"]["dead"]["nz"] == 0
# one-vs-rest on iris petals
I = load_iris(); XI = I.data[:, 2:]; YI = I.target
ovr = []
for k in range(3):
    m = LogisticRegression(alpha=0.0, max_iter=5000).fit(XI, (YI == k).astype(int))
    ovr.append(dict(name=str(I.target_names[k]), b=r(m.intercept_[0], 3), w=r(m.coef_[0], 3)))
xnew = np.array([[5.0, 1.6]])
scores = [float(sig(o["b"] + np.dot(o["w"], xnew[0]))) for o in ovr]
N["L12"]["ovr"] = dict(models=ovr, xnew=xnew[0].tolist(), p=r(scores, 3), pick=str(I.target_names[int(np.argmax(scores))]))
N["L12"]["py"] = run("l12_l1_l2", '''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

X, y = load_breast_cancer(return_X_y=True)          # 569 tumours, 30 features
y = 1 - y                                           # 1 = malignant, 0 = benign
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0,
                                      stratify=y)
sc = StandardScaler().fit(Xtr)                      # all 30 features on one scale
Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
for name, ratio in [("L2", 0.0), ("L1", 1.0)]:      # l1_ratio: 0 = L2, 1 = L1
    m = LogisticRegression(C=0.1, l1_ratio=ratio, solver="liblinear").fit(Xtr, ytr)
    print(name, "test accuracy:", round(m.score(Xte, yte), 3),
          " non-zero weights:", (m.coef_ != 0).sum())
''')

_o = N["L12"]["py"]["out"].splitlines()
assert f"{N['L12']['l1l2']['acc_l2']:.3f}" in _o[0] and f"{N['L12']['l1l2']['acc_l1']:.3f}" in _o[1] and _o[1].endswith(str(N["L12"]["l1l2"]["nz_l1"]))

# ======================= L13 / L14: the play-tennis table =======================
TEN = [  # Mitchell (1997) Table 3.2: Day, Outlook, Temperature, Humidity, Wind, PlayTennis
    ("D1", "Sunny", "Hot", "High", "Weak", "No"), ("D2", "Sunny", "Hot", "High", "Strong", "No"),
    ("D3", "Overcast", "Hot", "High", "Weak", "Yes"), ("D4", "Rain", "Mild", "High", "Weak", "Yes"),
    ("D5", "Rain", "Cool", "Normal", "Weak", "Yes"), ("D6", "Rain", "Cool", "Normal", "Strong", "No"),
    ("D7", "Overcast", "Cool", "Normal", "Strong", "Yes"), ("D8", "Sunny", "Mild", "High", "Weak", "No"),
    ("D9", "Sunny", "Cool", "Normal", "Weak", "Yes"), ("D10", "Rain", "Mild", "Normal", "Weak", "Yes"),
    ("D11", "Sunny", "Mild", "Normal", "Strong", "Yes"), ("D12", "Overcast", "Mild", "High", "Strong", "Yes"),
    ("D13", "Overcast", "Hot", "Normal", "Weak", "Yes"), ("D14", "Rain", "Mild", "High", "Strong", "No")]
COLS = ["Day", "Outlook", "Temperature", "Humidity", "Wind", "Play"]
FEATS = ["Outlook", "Temperature", "Humidity", "Wind"]
with open(os.path.join(PY, "play_tennis.csv"), "w") as fh:
    fh.write(",".join(COLS) + "\n" + "\n".join(",".join(t) for t in TEN) + "\n")
def ent(rows):
    n = len(rows);
    if n == 0: return 0.0
    p = sum(1 for t in rows if t[5] == "Yes") / n
    return float(-sum(q * np.log2(q) for q in (p, 1 - p) if q > 0))
def gini(rows):
    n = len(rows); p = sum(1 for t in rows if t[5] == "Yes") / n
    return float(1 - p ** 2 - (1 - p) ** 2)
def counts(rows): return [sum(1 for t in rows if t[5] == "Yes"), sum(1 for t in rows if t[5] == "No")]
def split_info(rows, f):
    j = COLS.index(f); vals = sorted(set(t[j] for t in rows), key=lambda v: [t[j] for t in TEN].index(v))
    parts = [(v, [t for t in rows if t[j] == v]) for v in vals]
    rest = sum(len(p) / len(rows) * ent(p) for _, p in parts)
    return dict(feature=f, parts=[dict(value=v, yes=counts(p)[0], no=counts(p)[1], H=r(ent(p), 3), days=[t[0] for t in p]) for v, p in parts],
                rest=r(rest, 3), ig=r(ent(rows) - rest, 3))
def id3(rows, feats, depth=0):
    c = counts(rows)
    if c[0] == 0 or c[1] == 0 or not feats:
        return dict(leaf="Yes" if c[0] >= c[1] else "No", yes=c[0], no=c[1], days=[t[0] for t in rows])
    infos = [split_info(rows, f) for f in feats]
    best = max(infos, key=lambda d: d["ig"])
    j = COLS.index(best["feature"])
    return dict(feature=best["feature"], H=r(ent(rows), 3), yes=c[0], no=c[1], days=[t[0] for t in rows],
                tries=infos, kids={p["value"]: id3([t for t in rows if t[j] == p["value"]], [f for f in feats if f != best["feature"]], depth + 1)
                                   for p in best["parts"]})
TREE = id3(TEN, FEATS)
root_igs = {d["feature"]: d["ig"] for d in TREE["tries"]}
assert TREE["H"] == 0.94 and root_igs == {"Outlook": 0.247, "Temperature": 0.029, "Humidity": 0.152, "Wind": 0.048}
assert TREE["feature"] == "Outlook" and TREE["kids"]["Sunny"]["feature"] == "Humidity" and TREE["kids"]["Rain"]["feature"] == "Wind"
assert TREE["kids"]["Overcast"]["leaf"] == "Yes"
sun_igs = {d["feature"]: d["ig"] for d in TREE["kids"]["Sunny"]["tries"]}
rain_igs = {d["feature"]: d["ig"] for d in TREE["kids"]["Rain"]["tries"]}
assert sun_igs == {"Temperature": 0.571, "Humidity": 0.971, "Wind": 0.02} and rain_igs == {"Temperature": 0.02, "Humidity": 0.02, "Wind": 0.971}
# failure: the Day column has 14 values, each with one row: IG = H(root) = 0.940
day_ig = r(ent(TEN) - 0.0, 3)
N["L13"] = dict(table=[list(t) for t in TEN], cols=COLS, root=dict(yes=9, no=5, H=TREE["H"]), tree=TREE,
                root_igs=root_igs, sun_igs=sun_igs, rain_igs=rain_igs, day_ig=day_ig,
                new_day=dict(Outlook="Sunny", Temperature="Cool", Humidity="High", Wind="Strong", answer="No"),
                ent_curve=[(p, r(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)) if 0 < p < 1 else 0.0, 3)) for p in [0, 0.25, 0.5, 0.75, 1.0]])
N["L13"]["py"] = run("l13_information_gain", '''
import numpy as np, pandas as pd

df = pd.read_csv("play_tennis.csv")         # 14 days, Mitchell (1997) Table 3.2

def H(labels):                              # entropy of a column of Yes/No
    p = labels.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

root = H(df["Play"])
print(f"H(root) = {root:.3f}")
for f in ["Outlook", "Temperature", "Humidity", "Wind"]:
    rest = sum(len(g) / len(df) * H(g["Play"]) for _, g in df.groupby(f))
    print(f"IG({f}) = {root - rest:.3f}")
''')

# ---------------- L14: Gini and CART binary splits on the same table ----------------
def bin_split(rows, f, v):
    j = COLS.index(f); a = [t for t in rows if t[j] == v]; b = [t for t in rows if t[j] != v]
    w = len(a) / len(rows) * gini(a) + len(b) / len(rows) * gini(b)
    return dict(feature=f, value=v, left=counts(a), right=counts(b), g_left=r(gini(a), 3), g_right=r(gini(b), 3),
                weighted=r(w, 3), gain=r(gini(rows) - w, 3))
cands = []
for f in FEATS:
    j = COLS.index(f); vals = sorted(set(t[j] for t in TEN), key=lambda v: [t[j] for t in TEN].index(v))
    if len(vals) == 2: vals = vals[:1]
    for v in vals: cands.append(bin_split(TEN, f, v))
cands.sort(key=lambda d: -d["gain"])
assert cands[0]["feature"] == "Outlook" and cands[0]["value"] == "Overcast"
N["L14"] = dict(gini_root=r(gini(TEN), 3), cands=cands,
                curve=[(p, r(1 - p ** 2 - (1 - p) ** 2, 3)) for p in [0, 0.25, 0.5, 0.75, 1.0]])
# breast cancer: full tree vs pruned
Xtr, Xte, ytr, yte = train_test_split(XC, C.target, test_size=0.25, random_state=0, stratify=C.target)
depth = []
for dmax in range(1, 9):
    t = DecisionTreeClassifier(max_depth=dmax, random_state=0).fit(Xtr, ytr)
    depth.append(dict(d=dmax, train=r(t.score(Xtr, ytr), 3), test=r(t.score(Xte, yte), 3), leaves=int(t.get_n_leaves())))
full_t = DecisionTreeClassifier(random_state=0).fit(Xtr, ytr)
path = full_t.cost_complexity_pruning_path(Xtr, ytr)
ccp = []
for a in path.ccp_alphas[:-1]:
    t = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xtr, ytr)
    ccp.append(dict(a=r(a, 4), leaves=int(t.get_n_leaves()), train=r(t.score(Xtr, ytr), 3), test=r(t.score(Xte, yte), 3)))
pr = DecisionTreeClassifier(random_state=0, ccp_alpha=0.01).fit(Xtr, ytr)
N["L14"].update(depth=depth, ccp=ccp, full=dict(leaves=int(full_t.get_n_leaves()), depth=int(full_t.get_depth()),
                train=r(full_t.score(Xtr, ytr), 3), test=r(full_t.score(Xte, yte), 3)),
                pruned=dict(alpha=0.01, leaves=int(pr.get_n_leaves()), depth=int(pr.get_depth()),
                            train=r(pr.score(Xtr, ytr), 3), test=r(pr.score(Xte, yte), 3),
                            root=str(C.feature_names[pr.tree_.feature[0]]), root_thr=r(pr.tree_.threshold[0], 2)))
assert N["L14"]["full"]["test"] < N["L14"]["pruned"]["test"]
N["L14"]["py"] = run("l14_pruning", '''
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_breast_cancer(return_X_y=True)          # 569 tumours, 30 features
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0,
                                      stratify=y)
settings = {"full tree": {}, "max_depth=3": {"max_depth": 3},
            "min_samples_leaf=10": {"min_samples_leaf": 10},
            "ccp_alpha=0.01": {"ccp_alpha": 0.01}}
for name, kw in settings.items():                   # CART uses Gini by default
    t = DecisionTreeClassifier(random_state=0, **kw).fit(Xtr, ytr)
    print(f"{name:20s} leaves={t.get_n_leaves():2d} "
          f"train={t.score(Xtr, ytr):.3f} test={t.score(Xte, yte):.3f}")
''')


# ---------------- failure examples (made-up points, labelled as examples on the slides) ----------------
rg = np.random.RandomState(3)
ang = rg.uniform(0, 2 * np.pi, 60); rad_r = np.r_[rg.uniform(0, 1.0, 30), rg.uniform(1.8, 2.6, 30)]
RING = np.c_[rad_r * np.cos(ang), rad_r * np.sin(ang)]; RY = np.r_[np.ones(30), np.zeros(30)].astype(int)
ring_m = LogisticRegression().fit(RING, RY)
N["L11"]["ring"] = dict(X=r(RING, 3), y=RY.tolist(), acc=r(ring_m.score(RING, RY), 3),
                        b=r(ring_m.intercept_[0], 3), w=r(ring_m.coef_[0], 3))
rs = np.random.RandomState(5); SX = rs.uniform(0, 10, (200, 2)); SY = (SX[:, 1] > SX[:, 0]).astype(int)
st = DecisionTreeClassifier(max_depth=4, random_state=0).fit(SX, SY)
SXt = rs.uniform(0, 10, (2000, 2)); SYt = (SXt[:, 1] > SXt[:, 0]).astype(int)
lr_s = LogisticRegression(alpha=0.0).fit(SX, SY)
N["L14"]["stair"] = dict(X=r(SX, 3), y=SY.tolist(), leaves=int(st.get_n_leaves()), acc_tree=r(st.score(SXt, SYt), 3),
                         acc_line=r(lr_s.score(SXt, SYt), 3))


# ======================= v2 (19 Dec): new numbers for the rework =======================
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Lasso, Ridge, lasso_path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from scipy.stats import norm

# ---- L9: error, loss, cost table (the guess line) and the training-loss / test-error preview ----
N["L9"]["table"] = [dict(i=i + 1, bmi=float(bmi[i]), y=int(y[i]), pred=r(g_pred[i], 1), err=r(g_err[i], 1), loss=r(g_err[i] ** 2, 1))
                    for i in range(6)]
assert round(sum(t["loss"] for t in N["L9"]["table"]) / 6, 1) == N["L9"]["guess"]["mse"]
Xtr9, Xte9, ytr9, yte9 = train_test_split(BMI_ALL.reshape(-1, 1), Y_ALL, test_size=0.25, random_state=0)
m9 = LinearRegression().fit(Xtr9, ytr9)
N["L9"]["traintest"] = dict(n_tr=len(ytr9), n_te=len(yte9), train=r(((m9.predict(Xtr9) - ytr9) ** 2).mean(), 1),
                            test=r(((m9.predict(Xte9) - yte9) ** 2).mean(), 1))
# ---- L9: when a straight line fails: tumour area grows with radius squared (real data) ----
rad1, area = XC[:, [0]], XC[:, 3]
a_tr, a_te, b_tr, b_te = train_test_split(rad1, area, test_size=0.25, random_state=0)
cur = {}
for name, m in [("line", LinearRegression()), ("curve", make_pipeline(PolynomialFeatures(2), LinearRegression())),
                ("tree", DecisionTreeRegressor(max_depth=5, random_state=0))]:
    m.fit(a_tr, b_tr); e = m.predict(a_te) - b_te
    cur[name] = dict(rmse=r(np.sqrt((e ** 2).mean()), 1), r2=r(m.score(a_te, b_te), 3))
    if name == "curve": cur["curve_coef"] = r([m[-1].intercept_, *m[-1].coef_[1:]], 3)
    if name == "line": cur["line_coef"] = r([m.intercept_, m.coef_[0]], 2)
assert cur["curve"]["rmse"] < cur["tree"]["rmse"] < cur["line"]["rmse"]
N["L9"]["curved"] = dict(cur, n_tr=len(b_tr), n_te=len(b_te), x=r(rad1[:, 0], 2), y=r(area, 1))

# ---- L10: the two-spaces video and the "fails" slide ----
three_c = [(n_, r(a + b * XBAR, 2), r(b, 3), r(mse(a + b * XBAR, b, xc), 1)) for n_, a, b, _ in N["L9"]["three"]]
for (n_, a, b, j), (_, _, _, j9) in zip(three_c, N["L9"]["three"]): assert abs(j - j9) < 0.2
N["L10"]["three_c"] = three_c
for a_ in [0.04, 0.002]:
    h = gd(a_, 30); N["L10"]["path_" + str(a_)] = [[r(v[0], 3), r(v[1], 4), r(v[2], 2)] for v in h]
# raw (uncentred) BMI: the same rule, two step sizes, 200 steps
def gd_raw(alpha, steps):
    t0, t1 = 0.0, 0.0
    for _ in range(steps):
        e = (t0 + t1 * bmi) - y
        t0, t1 = t0 - alpha * 2 * e.mean(), t1 - alpha * 2 * (e * bmi).mean()
        if not np.isfinite(t1) or abs(t1) > 1e150: return dict(t0=None, t1=None, J=None, blew=True)
    j = mse(t0, t1)
    if j > 1e6: return dict(t0=None, t1=None, J=float("%.2g" % j), blew=True)
    return dict(t0=r(t0, 2), t1=r(t1, 3), J=r(j, 1), blew=False)
raw = dict(big=gd_raw(0.02, 200), mid=gd_raw(0.002, 200), small=gd_raw(0.001, 200))
with np.errstate(over="ignore", invalid="ignore"):
    t0, t1 = 0.0, 0.0
    for k in range(1, 11):
        e = (t0 + t1 * bmi) - y; t0, t1 = t0 - 0.02 * 2 * e.mean(), t1 - 0.02 * 2 * (e * bmi).mean()
    raw["big10"] = dict(J=float("%.3g" % mse(t0, t1)))
assert raw["big"]["blew"] and raw["mid"]["blew"] and not raw["small"]["blew"] and raw["small"]["J"] > 5 * N["L10"]["hist"][-1]["J"]
N["L10"]["raw"] = raw

# ---- L11: probability, PDF, likelihood, log ----
SAMPLE = np.random.RandomState(6).choice(len(YC), 10, replace=False)      # ten real tumours, 4 malignant
lab10 = YC[SAMPLE]; k10 = int(lab10.sum()); assert k10 == 4 and lab10.tolist() == [1, 1, 0, 0, 1, 0, 0, 1, 0, 0]
def lik(p, k=k10, n=10): return p ** k * (1 - p) ** (n - k)
ps = np.round(np.arange(0.05, 0.951, 0.05), 2)
N["L11"]["coin"] = dict(idx=SAMPLE.tolist(), labels=lab10.tolist(), radius=r(rad[SAMPLE], 2), k=k10, n=10,
                        L02=float("%.4g" % lik(0.2)), L04=float("%.4g" % lik(0.4)), L07=float("%.4g" % lik(0.7)),
                        logL04=r(np.log(lik(0.4)), 3), logL02=r(np.log(lik(0.2)), 3),
                        log04=r(np.log(0.4), 3), log06=r(np.log(0.6), 3), mean_nll=r(-np.log(lik(0.4)) / 10, 3),
                        curve=[[float(p), float("%.4g" % lik(p)), r(np.log(lik(p)), 3)] for p in ps])
assert max(N["L11"]["coin"]["curve"], key=lambda c: c[1])[0] == 0.4 and max(N["L11"]["coin"]["curve"], key=lambda c: c[2])[0] == 0.4
# all 569 tumours, coin model at its best p: a tiny number; float32 hits 0.0
pall = float(YC.mean()); each = np.where(YC == 1, pall, 1 - pall)
c32 = np.cumprod(each.astype(np.float32)); z32 = int(np.argmax(c32 == 0) + 1)
log10_all = float(np.log10(each).sum())
steps_n = [10, 50, 100, 569]
N["L11"]["tiny"] = dict(p=r(pall, 3), n_mal=int(YC.sum()), log10_all=r(log10_all, 1), f32_zero_at=z32,
                        prod64=float("%.3g" % np.prod(each)), logsum=r(np.log(each).sum(), 1),
                        by_n=[[n_, r(np.log10(np.where(YC[:n_] == 1, pall, 1 - pall)).sum(), 1)] for n_ in steps_n])
assert float(np.prod(each.astype(np.float32))) == 0.0 and np.prod(each) > 0
# 1,000 real digit images: a model that knows only how common each digit is
DG = load_digits(); share = np.bincount(DG.target) / len(DG.target); q = share[DG.target[:1000]]
z64 = int(np.argmax(np.cumprod(q) == 0) + 1)
N["L11"]["digits"] = dict(n=1000, prod=float(np.prod(q)), logsum=r(np.log(q).sum(), 1), zero_at=z64, share_min=r(share.min(), 3),
                          share_max=r(share.max(), 3))
assert N["L11"]["digits"]["prod"] == 0.0
# PDF, probability (area) and likelihood on benign tumour radius
benign = rad[YC == 0]; mu_b, sd_b = float(benign.mean()), float(benign.std())
lo, hi = 11.0, 13.0
area_p = float(norm.cdf(hi, mu_b, sd_b) - norm.cdf(lo, mu_b, sd_b)); share_p = float(((benign >= lo) & (benign <= hi)).mean())
five = rad[SAMPLE][lab10 == 0][:5]
mus = np.round(np.arange(10.0, 15.01, 0.05), 2)
likmu = np.array([np.prod(norm.pdf(five, m_, sd_b)) for m_ in mus])
N["L11"]["pdf"] = dict(n=int(len(benign)), mu=r(mu_b, 2), sd=r(sd_b, 2), h12=r(norm.pdf(12.0, mu_b, sd_b), 3),
                       hpeak=r(norm.pdf(mu_b, mu_b, sd_b), 3), hpeak10=r(10 * norm.pdf(mu_b, mu_b, sd_b), 2),
                       lo=lo, hi=hi, area=r(area_p, 3), share=r(share_p, 3), five=r(five, 2), five_mean=r(five.mean(), 2),
                       mu_best=float(mus[np.argmax(likmu)]), lik_best=float("%.3g" % likmu.max()),
                       lik_at=[[float(m_), float("%.3g" % np.prod(norm.pdf(five, m_, sd_b)))] for m_ in (11.0, 12.0, 13.0)])
assert abs(N["L11"]["pdf"]["mu_best"] - five.mean()) <= 0.026
# error vs loss for classification: 0-1 error and log loss on five real tumours (radius model)
pm = m1.predict_proba(rad.reshape(-1, 1))[:, 1]
def pick(label, target):
    c = np.where(YC == label)[0]; return int(c[np.argmin(np.abs(pm[c] - target))])
rows5 = [pick(1, 0.97), pick(0, 0.05), pick(1, 0.6), pick(0, 0.6), pick(1, 0.1)]
t5 = []
for i in rows5:
    pp = float(pm[i]); yy = int(YC[i]); cls = int(pp >= 0.5)
    t5.append(dict(idx=i, radius=r(rad[i], 2), y=yy, p=r(pp, 3), cls=cls, err01=int(cls != yy),
                   loss=r(-np.log(pp) if yy else -np.log(1 - pp), 3)))
N["L11"]["err_loss"] = dict(rows=t5, err_rate=r(np.mean([t["err01"] for t in t5]), 3), mean_loss=r(np.mean([t["loss"] for t in t5]), 3),
                            all_err=r(1 - acc1, 3), all_loss=r(float(np.mean(-np.log(np.where(YC == 1, pm, 1 - pm)))), 3))
# when logistic regression fails: iris "versicolor or not" (the yes-class sits in the middle band)
yv = (I.target == 1).astype(int); XP = I.data[:, 2:]
accs = {"logistic": [], "tree": [], "svm": []}
for s_ in range(20):
    a, b, c, d = train_test_split(XP, yv, test_size=0.3, random_state=s_, stratify=yv)
    accs["logistic"].append(LogisticRegression().fit(a, c).score(b, d))
    accs["tree"].append(DecisionTreeClassifier(max_depth=3, random_state=0).fit(a, c).score(b, d))
    accs["svm"].append(SVC().fit(a, c).score(b, d))
full_lr = LogisticRegression().fit(XP, yv)
N["L11"]["versi"] = dict(splits=20, test=45, mean={k: r(np.mean(v), 3) for k, v in accs.items()},
                         lo={k: r(np.min(v), 3) for k, v in accs.items()}, hi={k: r(np.max(v), 3) for k, v in accs.items()},
                         base=r(1 - yv.mean(), 3), lr_b=r(full_lr.intercept_[0], 3), lr_w=r(full_lr.coef_[0], 3),
                         X=r(XP, 2), y=yv.tolist())
assert N["L11"]["versi"]["mean"]["logistic"] < N["L11"]["versi"]["base"] < N["L11"]["versi"]["mean"]["svm"] < N["L11"]["versi"]["mean"]["tree"]

# ---- L12: lasso (L1) vs ridge (L2) on the diabetes data ----
Zd = StandardScaler().fit_transform(D.data); yd = Y_ALL - Y_ALL.mean()
Z2 = Zd[:, [2, 3]]                                     # BMI and blood pressure, scaled
ols2 = LinearRegression(fit_intercept=False).fit(Z2, yd).coef_
LA, RA = 30.0, 400.0
la2 = Lasso(alpha=LA, fit_intercept=False).fit(Z2, yd).coef_; ri2 = Ridge(alpha=RA, fit_intercept=False).fit(Z2, yd).coef_
assert la2[1] == 0.0 and la2[0] > 0 and ri2[0] > 0 and ri2[1] > 0
def mse2(w): return float(((Z2 @ w - yd) ** 2).mean())
N["L12"]["shape"] = dict(ols=r(ols2, 2), lasso=r(la2, 2), ridge=r(ri2, 2), la_alpha=LA, ri_alpha=RA,
                         J_ols=r(mse2(ols2), 1), J_la=r(mse2(la2), 1), J_ri=r(mse2(ri2), 1),
                         l1=r(np.abs(la2).sum(), 2), l2=r(np.sqrt((ri2 ** 2).sum()), 2))
alphas_l = np.logspace(-1.5, 1.7, 70)
al_, co_l, _ = lasso_path(Zd, yd, alphas=alphas_l)
alphas_r = np.logspace(0, 5, 70)
co_r = np.array([Ridge(alpha=a_, fit_intercept=False).fit(Zd, yd).coef_ for a_ in alphas_r]).T
MARK_L, MARK_R = 5.0, 3000.0
lm = Lasso(alpha=MARK_L, fit_intercept=False).fit(Zd, yd).coef_; rm = Ridge(alpha=MARK_R, fit_intercept=False).fit(Zd, yd).coef_
N["L12"]["paths"] = dict(names=list(D.feature_names), la_alphas=r(al_, 4), la=r(co_l, 2), ri_alphas=r(alphas_r, 3), ri=r(co_r, 2),
                         mark_l=MARK_L, mark_r=MARK_R, zeros_l=int((lm == 0).sum()), zeros_r=int((rm == 0).sum()),
                         kept_l=[str(D.feature_names[j]) for j in np.where(lm != 0)[0]], wl=r(lm, 1), wr=r(rm, 1))
assert N["L12"]["paths"]["zeros_r"] == 0 and N["L12"]["paths"]["zeros_l"] >= 4
# fails -> instead: C far too small vs a sensible C (same split as the Python slide)
N["L12"]["fix"] = dict(bad_C=0.001, bad_acc=N["L12"]["dead"]["acc"], bad_nz=0, good_C=0.1, good_acc=N["L12"]["l1l2"]["acc_l1"],
                       good_nz=N["L12"]["l1l2"]["nz_l1"])

# ---- L13: one tree is unstable; many trees vote (random forest, preview) ----
tr_, rf_, roots = [], [], []
for s_ in range(20):
    a, b, c, d = train_test_split(XC, C.target, test_size=0.25, random_state=s_, stratify=C.target)
    t = DecisionTreeClassifier(criterion="entropy", random_state=0).fit(a, c); tr_.append(t.score(b, d))
    roots.append(str(C.feature_names[t.tree_.feature[0]]))
    rf_.append(RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1).fit(a, c).score(b, d))
N["L13"]["forest"] = dict(splits=20, test=143, tree=r(tr_, 3), rf=r(rf_, 3), tree_mean=r(np.mean(tr_), 3), rf_mean=r(np.mean(rf_), 3),
                          tree_lo=r(min(tr_), 3), tree_hi=r(max(tr_), 3), rf_lo=r(min(rf_), 3), rf_hi=r(max(rf_), 3),
                          roots=sorted(set(roots)), n_roots=len(set(roots)), rf_wins=int(sum(np.array(rf_) > np.array(tr_))))
assert N["L13"]["forest"]["rf_mean"] > N["L13"]["forest"]["tree_mean"]

# ---- L14: a slanted border made of many features: a straight line wins (real data) ----
pt_, lr_ = [], []
for s_ in range(20):
    a, b, c, d = train_test_split(XC, C.target, test_size=0.25, random_state=s_, stratify=C.target)
    pt_.append(DecisionTreeClassifier(ccp_alpha=0.01, random_state=0).fit(a, c).score(b, d))
    sc_ = StandardScaler().fit(a); lr_.append(LogisticRegression().fit(sc_.transform(a), c).score(sc_.transform(b), d))
N["L14"]["vsline"] = dict(splits=20, tree=r(pt_, 3), line=r(lr_, 3), tree_mean=r(np.mean(pt_), 3), line_mean=r(np.mean(lr_), 3),
                          line_wins=int(sum(np.array(lr_) > np.array(pt_))), ties=int(sum(np.array(lr_) == np.array(pt_))))
assert N["L14"]["vsline"]["line_mean"] > N["L14"]["vsline"]["tree_mean"]

json.dump(N, open(os.path.join(HERE, "numbers_a.json"), "w"), indent=1)
for k in ["L9", "L10", "L11", "L12", "L13", "L14"]:
    print(f"== {k} python output ==\n{N[k]['py']['out']}")
print("L9 guess MSE", N["L9"]["guess"]["mse"], "best6", N["L9"]["best6"], N["L9"]["best6_mse"], "three", N["L9"]["three"])
print("L9 full", N["L9"]["full"], "two", N["L9"]["two"], "typo", N["L9"]["typo"])
print("L10 hist", N["L10"]["hist"], "ne", N["L10"]["ne"], "J0", N["L10"]["J0"])
print("L10 lr ends", {k: (v[0], v[1], v[-1]) for k, v in N["L10"]["lr"].items()})
print("L11", {k: N["L11"][k] for k in ["th0", "th1", "boundary", "ex", "acc", "two", "ll3", "lin01"]})
print("L12 fits", N["L12"]["fits"], "l1l2", N["L12"]["l1l2"]["nz_l2"], N["L12"]["l1l2"]["nz_l1"], N["L12"]["l1l2"]["kept_l1"], N["L12"]["dead"], N["L12"]["ovr"])
print("ring", N["L11"]["ring"]["acc"], "stair", N["L14"]["stair"]["leaves"], N["L14"]["stair"]["acc_tree"], N["L14"]["stair"]["acc_line"])
print("L14 cands", [(c["feature"], c["value"], c["weighted"], c["gain"]) for c in N["L14"]["cands"]])
print("L14 depth", N["L14"]["depth"]); print("L14 full/pruned", N["L14"]["full"], N["L14"]["pruned"]); print("ccp", N["L14"]["ccp"])
print("v2 L9", N["L9"]["traintest"], {k: v for k, v in N["L9"]["curved"].items() if k not in ("x", "y")})
print("v2 L10 three_c", N["L10"]["three_c"], "raw", N["L10"]["raw"], "0.04 end", N["L10"]["path_0.04"][-1], "0.002 end", N["L10"]["path_0.002"][-1])
print("v2 L11 coin", {k: v for k, v in N["L11"]["coin"].items() if k != "curve"}, "tiny", N["L11"]["tiny"], "digits", N["L11"]["digits"])
print("v2 L11 pdf", N["L11"]["pdf"]); print("v2 L11 err_loss", N["L11"]["err_loss"])
print("v2 L11 versi", {k: v for k, v in N["L11"]["versi"].items() if k not in ("X", "y")})
print("v2 L12 shape", N["L12"]["shape"], "paths", {k: N["L12"]["paths"][k] for k in ("zeros_l", "zeros_r", "kept_l", "wl", "wr")})
print("v2 L13 forest", {k: v for k, v in N["L13"]["forest"].items() if k not in ("tree", "rf")})
print("v2 L14 vsline", {k: v for k, v in N["L14"]["vsline"].items() if k not in ("tree", "line")})
