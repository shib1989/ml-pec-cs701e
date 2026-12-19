"""make_numbers_b.py — every number used on Unit 2 slides, Lectures 15-20 (KNN, SVM, Bayes, Naive Bayes),
and the real output of each Python slide.

Writes numbers_b.json next to this file. make_figs_b.py, make_slides_b.js and the two animation scripts read it,
so no number is typed by hand. Hand-worked numbers are asserted here.
Data: scikit-learn iris, wine, breast cancer (UCI, CC BY 4.0); make_circles (generated);
small example tables (a commuter's notebook, UPI alarm, 6 SMS) are clearly labelled as example numbers.
Run: python3 make_numbers_b.py   (CPU, under a minute)
"""
import io, json, os, contextlib, textwrap
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

HERE = os.path.dirname(os.path.abspath(__file__))
PYDIR = os.path.join(HERE, "py_b"); os.makedirs(PYDIR, exist_ok=True)
N = {}
def r(x, k=2):
    if isinstance(x, (list, tuple, np.ndarray)): return [r(v, k) for v in x]
    return round(float(x), k)
def close(a, b, tol=0.006): assert abs(a - b) <= tol, (a, b)

def run(name, code):
    """Write a Python slide's code to py_b/<name>.py, run it exactly as shown, keep what it prints."""
    code = textwrap.dedent(code).strip("\n")
    open(os.path.join(PYDIR, name + ".py"), "w").write(code + "\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf): exec(code, {"__name__": "__main__"})
    return {"code": code, "out": buf.getvalue().rstrip("\n")}

IX, IY = load_iris(return_X_y=True)
NAMES = ["setosa", "versicolor", "virginica"]

# =============== L15: KNN on 12 real iris flowers (petal length, petal width), the animation's numbers ===============
TR = [52, 57, 60, 66, 74, 81, 107, 122, 126, 129, 132, 143]      # 6 versicolor + 6 virginica, fixed rows of iris
QI = 146                                                       # the new flower (row 147 of the file), truly virginica
P = IX[TR][:, 2:]; LAB = IY[TR]; Q = IX[QI, 2:]
assert (LAB == 1).sum() == 6 and (LAB == 2).sum() == 6 and IY[QI] == 2
D = np.sqrt(((P - Q) ** 2).sum(1)); ORD = np.argsort(D)
assert np.diff(D[ORD]).min() > 0.02                            # no ties in the sorted list
def vote(k, order=ORD):
    v = np.bincount(LAB[order[:k]], minlength=3); return v.tolist(), int(v.argmax())
VOTES = {k: vote(k) for k in (1, 3, 5, 7)}
assert [VOTES[k][1] for k in (1, 3, 5, 7)] == [2, 1, 2, 2]      # k=3 is wrong (versicolor), k=5 right (virginica)
n1 = ORD[0]; dx, dy = P[n1] - Q
close(np.hypot(dx, dy), D[n1], 1e-9)
# other distances between the new flower and its 2nd neighbour
n2 = ORD[1]; ax_, ay_ = np.abs(P[n2] - Q)
MET = dict(dx=r(ax_, 1), dy=r(ay_, 1), manhattan=r(ax_ + ay_), euclid=r(np.hypot(ax_, ay_)),
           mink3=r((ax_ ** 3 + ay_ ** 3) ** (1 / 3)), cheb=r(max(ax_, ay_)))
DM = np.abs(P - Q).sum(1); ORDM = np.argsort(DM, kind="stable")
N["L15"] = dict(train_rows=TR, q_row=QI, points=r(P, 1), labels=LAB.tolist(), q=r(Q, 1), dist=r(D),
                order=ORD.tolist(), votes={str(k): v for k, v in VOTES.items()},
                first=dict(pt=r(P[n1], 1), dx=r(dx, 1), dy=r(dy, 1), d=r(D[n1])), metrics=MET,
                second_pt=r(P[n2], 1), manhattan_dist=r(DM), manhattan_votes={str(k): vote(k, ORDM)[0] for k in (3, 5)})
# choosing k with a held-out part (Lecture 5's split): iris, all 4 features, 70/30
Xtr, Xho, ytr, yho = train_test_split(IX, IY, test_size=0.3, random_state=0, stratify=IY)
KS = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51, 75, 101]
ACC = [KNeighborsClassifier(k).fit(Xtr, ytr).score(Xho, yho) for k in KS]
N["L15"]["choose_k"] = dict(ks=KS, acc=r(ACC, 3), n_train=len(ytr), n_hold=len(yho))
N["L15"]["py"] = run("l15_choose_k", '''
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

X, y = load_iris(return_X_y=True)                  # 150 flowers, 4 measurements
Xtr, Xho, ytr, yho = train_test_split(X, y, test_size=0.3,
                                      random_state=0, stratify=y)
for k in [1, 5, 15, 51, 101]:                       # try a few k values
    knn = KNeighborsClassifier(n_neighbors=k)       # Euclidean by default
    knn.fit(Xtr, ytr)
    print("k =", k, " held-out accuracy =", round(knn.score(Xho, yho), 3))
''')
for k, line in zip([1, 5, 15, 51, 101], N["L15"]["py"]["out"].split("\n")):
    close(float(line.split("=")[-1]), ACC[KS.index(k)], 1e-3)

# =============== L16: curse of dimensionality, weighted KNN, scaling ===============
rng = np.random.default_rng(0)
CURSE = []
for d in [2, 10, 100, 1000]:
    Pts = rng.random((1000, d)); q = rng.random(d); dd = np.sqrt(((Pts - q) ** 2).sum(1))
    CURSE.append(dict(d=d, near=r(dd.min(), 2), far=r(dd.max(), 2), ratio=r(dd.max() / dd.min(), 2)))
NOISE = []
for nn in [0, 10, 50, 200]:
    g = np.random.default_rng(0)
    Z = np.hstack([IX, g.random((150, nn)) * np.ptp(IX, 0).mean()]) if nn else IX
    a, b, c, d_ = train_test_split(Z, IY, test_size=0.3, random_state=0, stratify=IY)
    NOISE.append(dict(extra=nn, acc=r(KNeighborsClassifier(5).fit(a, c).score(b, d_), 3)))
assert NOISE[0]["acc"] > NOISE[-1]["acc"]
# weighted KNN on the L15 flower: weight = 1 / distance
def wvote(k):
    w = {1: 0.0, 2: 0.0}
    for j in ORD[:k]: w[int(LAB[j])] += 1 / D[j]
    return r(w[1]), r(w[2])
W3, W5 = wvote(3), wvote(5)
assert W3[1] > W3[0]                                     # weighted k=3 fixes the plain k=3 mistake
# scaling on wine
WX, WY = load_wine(return_X_y=True)
wa, wb, wc, wd = train_test_split(WX, WY, test_size=0.3, random_state=0, stratify=WY)
sc = StandardScaler().fit(wa)
raw = KNeighborsClassifier(5).fit(wa, wc).score(wb, wd); scl = KNeighborsClassifier(5).fit(sc.transform(wa), wc).score(sc.transform(wb), wd)
# one wine, z-scores for alcohol (col 0) and proline (col 12)
w0 = WX[0]; z = (w0 - sc.mean_) / sc.scale_
# how much each feature adds to the distance between two real wines (row 0 and row 59, different classes)
A0, A1 = WX[0], WX[59]
rawsq = (A0 - A1) ** 2; zsq = ((A0 - A1) / sc.scale_) ** 2
N["L16"] = dict(curse=CURSE, noise=NOISE, w3=W3, w5=W5, wine_raw=r(raw, 3), wine_scaled=r(scl, 3),
                wine_range=dict(alcohol=[r(WX[:, 0].min()), r(WX[:, 0].max())], proline=[r(WX[:, 12].min(), 0), r(WX[:, 12].max(), 0)]),
                z=dict(alcohol=r(w0[0]), alcohol_mean=r(sc.mean_[0]), alcohol_sd=r(sc.scale_[0]), alcohol_z=r(z[0]),
                       proline=r(w0[12], 0), proline_mean=r(sc.mean_[12], 1), proline_sd=r(sc.scale_[12], 1), proline_z=r(z[12])),
                share_raw_proline=r(rawsq[12] / rawsq.sum() * 100, 1), share_z_proline=r(zsq[12] / zsq.sum() * 100, 1),
                pair_rows=[0, 59], pair_classes=[int(WY[0]), int(WY[59])])
N["L16"]["py"] = run("l16_scaling", '''
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

X, y = load_wine(return_X_y=True)                  # 178 wines, 13 measurements
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
knn = KNeighborsClassifier(n_neighbors=5)
print("raw     :", round(knn.fit(Xtr, ytr).score(Xte, yte), 3))
sc = StandardScaler().fit(Xtr)                     # learn mean and sd on TRAIN only
knn_w = KNeighborsClassifier(n_neighbors=5, weights="distance")
for name, model in [("scaled  :", knn), ("weighted:", knn_w)]:
    model.fit(sc.transform(Xtr), ytr)
    print(name, round(model.score(sc.transform(Xte), yte), 3))
''')
o16 = N["L16"]["py"]["out"].split("\n")
close(float(o16[0].split()[-1]), raw, 1e-3); close(float(o16[1].split()[-1]), scl, 1e-3)
N["L16"]["wine_weighted"] = float(o16[2].split()[-1])

# =============== L17: hard-margin SVM, iris setosa vs versicolor, sepal length and width (all 100 flowers) ===============
m = IY < 2
A = IX[m][:, :2]; T = np.where(IY[m] == 0, -1, 1)               # setosa = -1, versicolor = +1
def line_width(w, b):
    w = np.asarray(w, float); dist = (A @ w + b) / np.linalg.norm(w)
    return bool((np.sign(dist) == T).all()), float(2 * np.abs(dist).min())
CAND = []
for ang in [40, 58, 45]:                                     # three hand-drawn separating lines (direction angle)
    w = np.array([np.sin(np.radians(ang)), -np.cos(np.radians(ang))]); p = A @ w
    lo, hi = p[T == -1].max(), p[T == 1].min(); b = -(lo + hi) / 2
    ok, wd = line_width(w, b); assert ok
    CAND.append(dict(angle=ang, w=r(w, 3), b=r(b, 3), width=r(wd, 3)))
hard = SVC(kernel="linear", C=1e6).fit(A, T)
w, b = hard.coef_[0], hard.intercept_[0]; width = 2 / np.linalg.norm(w)
ok, wd2 = line_width(w, b); assert ok; close(wd2, width, 1e-3)
assert all(c["width"] < width for c in CAND)
SV = A[hard.support_]; SVT = T[hard.support_]; mg = SVT * (SV @ w + b)
assert np.allclose(mg, 1, atol=1e-3)
allm = T * (A @ w + b); assert allm.min() > 1 - 1e-3
# a far flower: setosa (5.0, 3.6) and its distance to the line
far = np.array([5.0, 3.6]); far_d = abs(far @ w + b) / np.linalg.norm(w)
# soft margin preview / L18: same data, smaller C
SOFT = []
for C in [1000, 10, 1, 0.1]:
    s = SVC(kernel="linear", C=C).fit(A, T); ws, bs = s.coef_[0], s.intercept_[0]; mm = T * (A @ ws + bs)
    SOFT.append(dict(C=C, w=r(ws, 3), b=r(bs, 3), width=r(2 / np.linalg.norm(ws), 2), inside=int((mm < 1 - 1e-6).sum()),
                     wrong=int((mm < 0).sum()), n_sv=int(s.n_support_.sum())))
s1 = SVC(kernel="linear", C=1).fit(A, T); w1, b1 = s1.coef_[0], s1.intercept_[0]
odd = np.array([4.5, 2.3]); odd_m = -1 * (odd @ w1 + b1); xi = max(0.0, 1 - odd_m)
# the odd setosa flower is inside the C = 1 street but on its own (correct) side
assert 0 < odd_m < 1
# not separable: versicolor vs virginica, same two features
m2 = IY > 0; A2 = IX[m2][:, :2]; T2 = np.where(IY[m2] == 1, -1, 1)
h2 = SVC(kernel="linear", C=1000).fit(A2, T2)                   # the best a line can do here
N["L17"] = dict(cand=CAND, w=r(w, 2), b=r(b, 2), width=r(width, 2), sv=r(SV, 1), sv_t=SVT.tolist(),
                sv_margin=r(mg, 3), n=len(T), n_unique=len(set(map(tuple, A))), far=r(far, 1), far_d=r(far_d, 2),
                vv_train_acc=r(h2.score(A2, T2), 2), vv_wrong=int((h2.predict(A2) != T2).sum()))
# hand check of the margin for the support vector (4.5, 2.3) with 2-decimal w and b
wr, br = np.round(w, 2), np.round(b, 2)
N["L17"]["hand"] = dict(x=[4.5, 2.3], s=r(wr @ [4.5, 2.3] + br, 2))
N["L17"]["py"] = run("l17_svm", '''
import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC

X, y = load_iris(return_X_y=True)
keep = y < 2                                   # setosa (0) and versicolor (1)
X2 = X[keep][:, :2]                            # sepal length, sepal width (cm)
y2 = np.where(y[keep] == 0, -1, 1)             # labels -1 and +1
svm = SVC(kernel="linear", C=1e6).fit(X2, y2)  # huge C: no point may cross
w, b = svm.coef_[0], svm.intercept_[0]
print("w =", w.round(2), " b =", round(b, 2))
print("support vectors:", X2[svm.support_].tolist())
print("alpha_i * y_i  :", svm.dual_coef_[0].round(2))      # Lagrange multipliers
print("w from alphas  :", (svm.dual_coef_[0] @ svm.support_vectors_).round(2))
''')

# =============== L18: soft margin, kernels ===============
CHAI_X = [0.5, 1.0, 2.0, 2.5, 3.5, 4.0]; CHAI_Y = [0, 0, 1, 1, 0, 0]     # spoons of sugar; 1 = "just right"
for x_, y_ in zip(CHAI_X, CHAI_Y):
    s = x_ ** 2 - 4.5 * x_ + 4.5                                  # the line x² = 4.5x − 4.5 in (x, x²) space
    assert (s < 0) == (y_ == 1)
xa, za = np.array([1, 2]), np.array([3, 1])
phi = lambda v: np.array([v[0] ** 2, np.sqrt(2) * v[0] * v[1], v[1] ** 2])
close((xa @ za) ** 2, phi(xa) @ phi(za), 1e-9)
RBF = [dict(d=d, k=r(np.exp(-1.0 * d ** 2), 3)) for d in [0, 1, 2, 3]]
BX, BY = load_breast_cancer(return_X_y=True)
ba, bb, bc, bd = train_test_split(BX, BY, test_size=0.3, random_state=0, stratify=BY)
bs_ = StandardScaler().fit(ba); ba, bb = bs_.transform(ba), bs_.transform(bb)
GAM = []
for gmm in [0.01, 0.1, 1, 10]:
    s = SVC(kernel="rbf", gamma=gmm).fit(ba, bc); GAM.append(dict(gamma=gmm, train=r(s.score(ba, bc), 3), test=r(s.score(bb, bd), 3)))
N["L18"] = dict(soft=SOFT, odd=[4.5, 2.3], odd_margin=r(odd_m, 2), odd_xi=r(xi, 2), w1=r(w1, 2), b1=r(b1, 2),
                chai_x=CHAI_X, chai_y=CHAI_Y, chai_sq=[r(v ** 2, 2) for v in CHAI_X],
                poly=dict(x=xa.tolist(), z=za.tolist(), dot=int(xa @ za), k=int((xa @ za) ** 2), phix=r(phi(xa), 2), phiz=r(phi(za), 2)),
                rbf=RBF, gamma=GAM, n_cancer=len(BY))
N["L18"]["py"] = run("l18_rbf", '''
from sklearn.datasets import make_circles
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# 200 generated points: an inner ring and an outer ring
X, y = make_circles(n_samples=200, noise=0.1, factor=0.4, random_state=0)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
for kernel in ["linear", "poly", "rbf"]:
    svm = SVC(kernel=kernel, degree=2)         # degree is used by "poly" only
    svm.fit(Xtr, ytr)
    print(kernel.ljust(6), "test accuracy =", round(svm.score(Xte, yte), 3))
''')

# =============== L19: Bayes' theorem (example notebook) and real counting on iris ===============
DAYS, RAIN, LATE, BOTH = 60, 20, 18, 12                          # a commuter's notebook, example numbers
prior = LATE / DAYS; lik = BOTH / LATE; evid = RAIN / DAYS; post = lik * prior / evid
close(post, BOTH / RAIN, 1e-9)
lik_on = (RAIN - BOTH) / (DAYS - LATE)
# UPI alarm, example numbers: 1,00,000 payments, 100 fraud, alarm catches 99%, false alarm 5%
PAY, FR, HIT, FA = 100000, 100, 0.99, 0.05
tp = FR * HIT; fp = (PAY - FR) * FA; p_fraud = tp / (tp + fp)
N["L19"] = dict(days=DAYS, rain=RAIN, late=LATE, both=BOTH, prior=r(prior), lik=r(lik), evid=r(evid), post=r(post),
                post_on=r(1 - post), lik_on=r(lik_on), dry_late=r((LATE - BOTH) / (DAYS - RAIN)),
                upi=dict(pay=PAY, fraud=FR, tp=int(tp), fp=int(fp), post=r(p_fraud * 100, 1)))
N["L19"]["py"] = run("l19_bayes_count", '''
from sklearn.datasets import load_iris

df = load_iris(as_frame=True).frame            # 150 real flowers
df["long"] = df["petal length (cm)"] > 5       # what we see: a long petal
virg = df["target"] == 2                       # the class: virginica
prior = virg.mean()                            # P(virginica)
lik = df[virg]["long"].mean()                  # P(long | virginica)
evid = df["long"].mean()                       # P(long)
print("prior", round(prior, 3), " likelihood", round(lik, 3), " evidence", round(evid, 3))
print("Bayes rule :", round(lik * prior / evid, 3))
print("by counting:", round(virg[df["long"]].mean(), 3))
''')
o19 = N["L19"]["py"]["out"].split("\n"); close(float(o19[1].split()[-1]), float(o19[2].split()[-1]), 1e-9)

# =============== L20: Naive Bayes ===============
mm_ = IY > 0; GA = IX[mm_][:, 2:]; GT = IY[mm_]
GN = {}
for c in (1, 2):
    mu = GA[GT == c].mean(0); sd = GA[GT == c].std(0)
    pdf = np.exp(-(Q - mu) ** 2 / (2 * sd ** 2)) / np.sqrt(2 * np.pi * sd ** 2)
    GN[NAMES[c]] = dict(mean=r(mu, 2), sd=r(sd, 2), pdf=r(pdf, 3), prod=r(np.prod(pdf), 4), score=float(0.5 * np.prod(pdf)))
pv = GN["virginica"]["score"] / (GN["virginica"]["score"] + GN["versicolor"]["score"])
g = GaussianNB().fit(GA, GT); close(g.predict_proba([Q])[0][1], pv, 1e-3)
for k in GN: GN[k]["score"] = r(GN[k]["score"], 4)
SMS = ["free recharge offer", "win free data", "free offer call now", "class notes tomorrow", "call me tomorrow", "send class notes"]
SL = [1, 1, 1, 0, 0, 0]; NEW = "free offer tomorrow"
cv = CountVectorizer(); M = cv.fit_transform(SMS); vocab = cv.get_feature_names_out().tolist(); V = len(vocab)
cnt = {c: np.asarray(M[np.array(SL) == c].sum(0)).ravel() for c in (0, 1)}
tot = {c: int(cnt[c].sum()) for c in (0, 1)}
hand = {}
for c in (0, 1):
    ps = [(cnt[c][vocab.index(wd)] + 1) / (tot[c] + V) for wd in NEW.split()]
    hand[c] = dict(counts=[int(cnt[c][vocab.index(wd)]) for wd in NEW.split()], probs=r(ps, 4), score=0.5 * np.prod(ps))
p_spam = hand[1]["score"] / (hand[1]["score"] + hand[0]["score"])
mnb = MultinomialNB(alpha=1).fit(M, SL); close(mnb.predict_proba(cv.transform([NEW]))[0][1], p_spam, 1e-6)
N["L20"] = dict(q=r(Q, 1), gauss=GN, p_virg=r(pv, 4), sms=SMS, sms_labels=SL, new=NEW, vocab=vocab, V=V, total=tot,
                spam=dict(counts=hand[1]["counts"], probs=hand[1]["probs"], score=float(f"{hand[1]['score']:.3g}")),
                ham=dict(counts=hand[0]["counts"], probs=hand[0]["probs"], score=float(f"{hand[0]['score']:.3g}")),
                p_spam=r(p_spam, 3), counts={"spam": cnt[1].tolist(), "ham": cnt[0].tolist()})
N["L20"]["py_text"] = run("l20_text_nb", '''
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

sms = ["free recharge offer", "win free data", "free offer call now",
       "class notes tomorrow", "call me tomorrow", "send class notes"]
label = [1, 1, 1, 0, 0, 0]                    # 1 = spam, 0 = not spam (example SMS)
cv = CountVectorizer()                        # count each word in each SMS
X = cv.fit_transform(sms)
nb = MultinomialNB(alpha=1).fit(X, label)     # alpha = 1: add one to every count
new = cv.transform(["free offer tomorrow"])
print("P(not spam), P(spam) =", nb.predict_proba(new).round(3))
print("answer:", "spam" if nb.predict(new)[0] == 1 else "not spam")
''')
N["L20"]["py_gauss"] = run("l20_gauss_nb", '''
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

X, y = load_wine(return_X_y=True)             # 178 wines, 13 measurements, 3 classes
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
nb = GaussianNB().fit(Xtr, ytr)               # one bell curve per feature per class
print("class priors :", nb.class_prior_.round(2))
print("alcohol means:", nb.theta_[:, 0].round(2))
print("test accuracy:", round(nb.score(Xte, yte), 3))
''')

# =============== extra numbers (added 19 Dec): hand checks used on slides and in the SVM animation ===============
nw = float(np.linalg.norm(w)); N["L17"]["norm_w"] = r(nw, 2)
close(2 / nw, N["L17"]["width"], 0.006)
N["L17"]["sv_scores"] = r(SV @ w + b, 2)                         # f(x) at each support vector: -1 or +1
N["L17"]["far_f"] = r(far @ w + b, 2)                            # f(5.0, 3.6) < 0 -> setosa
assert far @ w + b < 0
# drop 20 flowers that are NOT support vectors: the line stays the same
keep_idx = np.setdiff1d(np.arange(len(T)), hard.support_)
rng2 = np.random.default_rng(1); drop = rng2.choice(keep_idx, 20, replace=False)
mask = np.ones(len(T), bool); mask[drop] = False
h3 = SVC(kernel="linear", C=1e6).fit(A[mask], T[mask])
assert np.allclose(h3.coef_[0], w, atol=1e-3) and abs(h3.intercept_[0] - b) < 1e-3
N["L17"]["drop_test"] = dict(dropped=20, w=r(h3.coef_[0], 2), b=r(h3.intercept_[0], 2), rows=sorted(int(i) for i in drop))
# hand working shown on slides uses w and b rounded to 2 decimals
wr2, br2 = np.round(w, 2), round(float(b), 2)
N["L17"]["hand_far"] = dict(t1=r(wr2[0] * far[0], 2), t2=r(wr2[1] * far[1], 2), s=r(wr2 @ far + br2, 2))
N["L17"]["hand_sv"] = dict(t1=r(wr2[0] * 4.5, 2), t2=r(wr2[1] * 2.3, 2), s=r(wr2 @ [4.5, 2.3] + br2, 2))
close(N["L17"]["hand_far"]["s"], float(far @ w + b), 0.06)
# soft margin: the odd setosa flower at C = 1
f_odd = float(odd @ w1 + b1)
N["L18"]["odd_f"] = r(f_odd, 2); N["L18"]["odd_margin3"] = r(odd_m, 3); N["L18"]["odd_xi3"] = r(xi, 3)
close(1 - odd_m, xi, 1e-12)
# where each C puts the odd flower
N["L18"]["odd_by_C"] = []
for C in [1000, 10, 1, 0.1]:
    s = SVC(kernel="linear", C=C).fit(A, T); m_ = float(-1 * (odd @ s.coef_[0] + s.intercept_[0]))
    N["L18"]["odd_by_C"].append(dict(C=C, margin=r(m_, 2), xi=r(max(0.0, 1 - m_), 2)))
# L19 MAP: compare the two unnormalised scores
s_late, s_on = lik * prior, lik_on * (1 - prior)
N["L19"]["map"] = dict(late=r(s_late, 3), on=r(s_on, 3), p_on=r(1 - prior, 2))
close(s_late / (s_late + s_on), post, 1e-9)
N["L19"]["upi"]["normal_ok"] = int(PAY - FR - fp)
# L20: zero count without smoothing, and Multinomial NB on real count-like data (digits: ink 0-16 per pixel)
raw_spam = [int(cnt[1][vocab.index(wd)]) / tot[1] for wd in NEW.split()]
N["L20"]["nosmooth_spam"] = dict(probs=r(raw_spam, 2), score=float(np.prod(raw_spam)))
assert np.prod(raw_spam) == 0
from sklearn.datasets import load_digits
DX, DY = load_digits(return_X_y=True)
da, db, dc, dd_ = train_test_split(DX, DY, test_size=0.3, random_state=0, stratify=DY)
N["L20"]["digits_mnb"] = r(MultinomialNB().fit(da, dc).score(db, dd_), 3)
N["L20"]["digits_gnb"] = r(GaussianNB().fit(da, dc).score(db, dd_), 3)
N["L20"]["n_digits"] = len(DY)

# hand-worked z-scores with the 2-decimal mean and sd shown on the slide (train part only)
zm = N["L16"]["z"]
N["L16"]["z_hand"] = dict(alcohol=r((zm["alcohol"] - zm["alcohol_mean"]) / zm["alcohol_sd"]), proline=r((zm["proline"] - zm["proline_mean"]) / zm["proline_sd"]))
close(N["L16"]["z_hand"]["alcohol"], zm["alcohol_z"], 0.02); close(N["L16"]["z_hand"]["proline"], zm["proline_z"], 0.02)
# k = 2 on the Lecture 15 flower: a tie
N["L15"]["votes2"] = vote(2)[0]; assert N["L15"]["votes2"] == [0, 1, 1]
assert KNeighborsClassifier(2).fit(P, LAB).predict([Q])[0] == 1          # scikit-learn breaks the tie: versicolor (wrong)

# =============== v2 numbers (added 19 Dec): Lagrange, two SVM error types, PDF/likelihood, "which model when" ===============
import time, warnings
from threadpoolctl import threadpool_limits
from math import log as ln
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.datasets import make_moons, make_classification
warnings.filterwarnings("ignore")
V2 = {}

# ---- L15: KNN is slow at question time (synthetic data, so we can grow it); brute force = "measure every point" ----
SPEED = []
for n in [1000, 10000, 100000]:
    Xs, ys = make_classification(n_samples=n + 1000, n_features=20, n_informative=10, random_state=0)
    Xa_, ya_, Xq_, yq_ = Xs[:n], ys[:n], Xs[n:], ys[n:]
    row = dict(n=n, distances=n * 1000)
    for nm, mdl in [("knn", KNeighborsClassifier(5, algorithm="brute")), ("tree", DecisionTreeClassifier(random_state=0))]:
        mdl.fit(Xa_, ya_); ts = []
        with threadpool_limits(1):                                  # one CPU core, best of 7 runs (the timing is for this computer)
            for _ in range(7):
                t0 = time.perf_counter(); mdl.predict(Xq_); ts.append(time.perf_counter() - t0)
        row[nm + "_ms"] = r(min(ts) * 1000, 1); row[nm + "_acc"] = r(mdl.score(Xq_, yq_), 3)
    SPEED.append(row)
assert SPEED[-1]["knn_ms"] > 20 * SPEED[-1]["tree_ms"] and SPEED[-1]["knn_ms"] > 5 * SPEED[0]["knn_ms"]
V2["L15"] = dict(speed=SPEED)

# ---- L16: useless columns: KNN against a decision tree on the same splits ----
NOISE2 = []
for nn in [0, 10, 50, 200]:
    g = np.random.default_rng(0)
    Z = np.hstack([IX, g.random((150, nn)) * np.ptp(IX, 0).mean()]) if nn else IX
    a, b_, c, d_ = train_test_split(Z, IY, test_size=0.3, random_state=0, stratify=IY)
    NOISE2.append(dict(extra=nn, knn=r(KNeighborsClassifier(5).fit(a, c).score(b_, d_), 3),
                       tree=r(DecisionTreeClassifier(random_state=0).fit(a, c).score(b_, d_), 3)))
assert [x["knn"] for x in NOISE2] == [x["acc"] for x in N["L16"]["noise"]]
assert NOISE2[-1]["tree"] > NOISE2[-1]["knn"] + 0.2
V2["L16"] = dict(noise=NOISE2)

# ---- L17: Lagrange multiplier. (a) warm-up: minimise x² + y² subject to x + y = 2 ----
lam = 2.0; xs_ = ys_ = lam / 2; assert xs_ + ys_ == 2
grad_f = [2 * xs_, 2 * ys_]; grad_g = [1, 1]; assert grad_f[0] / grad_g[0] == lam == grad_f[1] / grad_g[1]
fmin = xs_ ** 2 + ys_ ** 2
price = dict(c=2.2, fmin=r(2.2 ** 2 / 2, 2), change=r(2.2 ** 2 / 2 - fmin, 2), predicted=r(lam * 0.2, 2))
V2["L17"] = dict(toy=dict(x=xs_, y=ys_, lam=lam, f=fmin, grad_f=grad_f, grad_g=grad_g, price=price))
# (b) a tiny hard-margin SVM with 3 real iris flowers (rows 10, 54, 5 of the file): worked by hand, checked by scikit-learn
TROWS = [9, 53, 4]
TP = IX[TROWS][:, :2]; TT = np.array([-1, 1, -1]); assert list(IY[TROWS]) == [0, 1, 0]
assert TP.tolist() == [[4.9, 3.1], [5.5, 2.3], [5.0, 3.6]]
dvec = TP[1] - TP[0]; dd2 = float(dvec @ dvec); close(dd2, 1.0, 1e-9)          # B - A = (0.6, -0.8), length 1
alpha = 2 / dd2; w_t = alpha * dvec; b_t = 1 - w_t @ TP[1]                      # dual: max 2α - ½α²|d|²  ->  α = 2/|d|²
f_t = TP @ w_t + b_t; yf_t = TT * f_t
assert np.allclose(yf_t[:2], 1) and yf_t[2] > 1                               # A, B on the edges; C outside: α_C = 0
dual_val = 2 * alpha - 0.5 * alpha ** 2 * dd2; primal_val = 0.5 * float(w_t @ w_t); close(dual_val, primal_val, 1e-9)
sk = SVC(kernel="linear", C=1e6).fit(TP, TT)
assert sk.support_.tolist() == [0, 1] and np.allclose(sk.dual_coef_[0], [-alpha, alpha], atol=1e-4)
assert np.allclose(sk.coef_[0], w_t, atol=1e-4) and abs(sk.intercept_[0] - b_t) < 1e-4
V2["L17"]["tiny"] = dict(rows=[i + 1 for i in TROWS], pts=r(TP, 1), y=TT.tolist(), d=r(dvec, 1), d2=r(dd2, 2), alpha=[r(alpha), r(alpha), 0.0],
                         w=r(w_t, 2), b=r(b_t, 2), f=r(f_t, 2), width=r(2 / np.linalg.norm(w_t), 2), half_w2=r(primal_val, 2), dual=r(dual_val, 2),
                         wA=r(w_t @ TP[0], 2), wB=r(w_t @ TP[1], 2),
                         sk=dict(dual_coef=r(sk.dual_coef_[0], 2), coef=r(sk.coef_[0], 2), b=r(sk.intercept_[0], 2), support=sk.support_.tolist()))
# (c) the 100 flowers of Lecture 17: α > 0 only for the 4 support vectors; w = Σ α_i y_i x_i
AL = hard.dual_coef_[0]; assert np.allclose(AL @ hard.support_vectors_, w, atol=1e-6) and abs(AL.sum()) < 0.05
V2["L17"]["full"] = dict(sv=r(hard.support_vectors_, 1), alpha=r(np.abs(AL), 2), ay=r(AL, 2), sum_ay=r(AL.sum(), 2),
                         w_from_alpha=r(AL @ hard.support_vectors_, 2), n_zero=len(T) - len(AL))
assert [abs(v) for v in V2["L17"]["full"]["ay"]] == V2["L17"]["full"]["alpha"]

# ---- L18: the two error types of a soft-margin SVM, iris versicolor (-1) vs virginica (+1), petal length and width ----
mv = IY > 0; VA = IX[mv][:, 2:]; VT = np.where(IY[mv] == 1, -1, 1)
TYPES = []
for C in [0.1, 1, 10]:
    s_ = SVC(kernel="linear", C=C).fit(VA, VT); yf = VT * s_.decision_function(VA); xi_ = np.maximum(0, 1 - yf)
    TYPES.append(dict(C=C, width=r(2 / np.linalg.norm(s_.coef_[0]), 2), outside=int((yf >= 1 - 1e-6).sum()),
                      inside=int(((yf < 1 - 1e-6) & (yf >= 0)).sum()), wrong=int((yf < 0).sum()), sum_xi=r(xi_.sum(), 1),
                      hinge=r(xi_.mean(), 3), err01=r((yf < 0).mean(), 3), w=r(s_.coef_[0], 2), b=r(s_.intercept_[0], 2)))
    assert TYPES[-1]["outside"] + TYPES[-1]["inside"] + TYPES[-1]["wrong"] == 100
s1v = SVC(kernel="linear", C=1).fit(VA, VT); yf1 = VT * s1v.decision_function(VA)
# three real flowers, one of each type (C = 1), shown with their own numbers
def pick(mask, target):
    idx = np.where(mask)[0]; return int(idx[np.argmin(np.abs(yf1[idx] - target))])
ex = [pick(yf1 >= 1 - 1e-6, 1.6), pick((yf1 < 1 - 1e-6) & (yf1 >= 0), 0.5), pick(yf1 < 0, -0.6)]
EX = []
for i in ex:
    fx = float(s1v.decision_function(VA[i:i + 1])[0])
    EX.append(dict(row=int(np.where(mv)[0][i]) + 1, x=r(VA[i], 1), y=int(VT[i]), f=r(fx, 2), yf=r(VT[i] * fx, 2),
                   xi=r(max(0.0, 1 - VT[i] * fx), 2), err=int(VT[i] * fx < 0)))
assert EX[0]["xi"] == 0 and 0 < EX[1]["xi"] <= 1 and EX[2]["xi"] > 1
V2["L18"] = dict(types=TYPES, examples=EX, n_unique=len(np.unique(VA, axis=0)))

# ---- L19: PDF, probability, likelihood on real data: petal length of the 50 virginica flowers ----
PL = IX[IY == 2, 2]; mu_hat, sd_hat = PL.mean(), PL.std()            # sd as GaussianNB computes it (divide by n)
h50 = norm.pdf(5.0, mu_hat, sd_hat); area = norm.cdf(6.0, mu_hat, sd_hat) - norm.cdf(5.0, mu_hat, sd_hat)
share = float(((PL >= 5.0) & (PL <= 6.0)).mean())
MUS = np.round(np.arange(5.0, 6.101, 0.05), 2)
LIK = [float(np.prod(norm.pdf(PL, m_, sd_hat))) for m_ in MUS]; LOGL = [float(np.sum(norm.logpdf(PL, m_, sd_hat))) for m_ in MUS]
best = MUS[int(np.argmax(LIK))]; assert best == MUS[int(np.argmax(LOGL))] and abs(best - mu_hat) <= 0.025
grid = np.linspace(5.0, 6.1, 1101); lg = [np.sum(norm.logpdf(PL, m_, sd_hat)) for m_ in grid]; close(grid[int(np.argmax(lg))], mu_hat, 0.002)
L_best = float(np.prod(norm.pdf(PL, mu_hat, sd_hat))); logL_best = float(np.sum(norm.logpdf(PL, mu_hat, sd_hat)))
assert np.prod(np.tile(norm.pdf(PL, mu_hat, sd_hat), 20)) == 0.0          # 1,000 such heights (the 50 repeated 20 times) underflow to 0.0
close(np.log(L_best), logL_best, 1e-6)
# 3 virginica flowers by hand (first three of the file), at two candidate means
X3 = PL[:3]
def lik3(m_): return [float(norm.pdf(v, m_, sd_hat)) for v in X3]
V2["L19"] = dict(mean=r(mu_hat, 2), sd=r(sd_hat, 2), h50=r(h50, 3), area=r(area, 3), share=r(share, 2), n=len(PL),
                 mus=MUS.tolist(), lik=LIK, logl=r(LOGL, 1), best=float(best), L_best=float(f"{L_best:.3g}"), logL_best=r(logL_best, 1),
                 x3=r(X3, 1), h3_55=r(lik3(5.55), 3), h3_50=r(lik3(5.0), 3), p3_55=float(f"{np.prod(lik3(5.55)):.3g}"), p3_50=float(f"{np.prod(lik3(5.0)):.3g}"))
assert h50 > 0 and area < 1
# MAP with logs: the commuter's notebook
lp = dict(late=r(ln(prior), 3), lik_late=r(ln(lik), 3), on=r(ln(1 - prior), 3), lik_on=r(ln(lik_on), 3))
lp["sum_late"] = r(ln(prior) + ln(lik), 3); lp["sum_on"] = r(ln(1 - prior) + ln(lik_on), 3)
assert lp["sum_late"] > lp["sum_on"]; close(np.exp(ln(prior) + ln(lik)), s_late, 1e-12)
V2["L19"]["map_log"] = lp
# when exact Bayes by counting fails: breast cancer, each feature turned into a yes/no clue (above the training median)
CB_X, CB_Y = load_breast_cancer(return_X_y=True)
ca, cb, cya, cyb = train_test_split(CB_X, CB_Y, test_size=0.3, random_state=0, stratify=CB_Y)
med = np.median(ca, 0); Ba, Bb = (ca > med).astype(int), (cb > med).astype(int)
COUNT = []
for k in [2, 4, 8, 12, 16, 20, 30]:
    table = {}
    for row_, t in zip(Ba[:, :k], cya): table.setdefault(tuple(row_), []).append(int(t))
    common = int(np.bincount(cya).argmax()); seen = ok = 0
    for row_, t in zip(Bb[:, :k], cyb):
        v = table.get(tuple(row_))
        if v: seen += 1; m_ = np.mean(v); pred = common if m_ == 0.5 else int(m_ > 0.5)
        else: pred = common                                   # never seen: fall back on the prior
        ok += pred == t
    COUNT.append(dict(k=k, seen=seen, n_test=len(cyb), count_acc=r(ok / len(cyb), 3), nb_acc=r(BernoulliNB().fit(Ba[:, :k], cya).score(Bb[:, :k], cyb), 3),
                      patterns=2 ** k))
assert COUNT[-1]["nb_acc"] > COUNT[-1]["count_acc"] + 0.1 and COUNT[-1]["seen"] < 40
V2["L19"]["count"] = COUNT

# ---- L20: which model when (real experiments) ----
DX, DY = load_digits(return_X_y=True)
da, db, dc, dd_ = train_test_split(DX, DY, test_size=0.3, random_state=0, stratify=DY)
def sub(n, rep):
    if n >= len(dc): return da, dc
    Xs_, _, ys_, _ = train_test_split(da, dc, train_size=n, stratify=dc, random_state=rep); return Xs_, ys_
LRp = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
FEW = []
for n in [10, 20, 30, 50, 100, 200, 500, len(dc)]:
    reps = 20 if n < len(dc) else 1; nb_, lr_ = [], []
    for rep in range(reps):
        Xs_, ys_ = sub(n, rep); nb_.append(MultinomialNB().fit(Xs_, ys_).score(db, dd_)); lr_.append(LRp().fit(Xs_, ys_).score(db, dd_))
    FEW.append(dict(n=n, nb=r(np.mean(nb_), 3), lr=r(np.mean(lr_), 3)))
assert FEW[0]["nb"] > FEW[0]["lr"] and FEW[-1]["lr"] > FEW[-1]["nb"]
GROW = []
for n in [50, 100, 200, 400, 800, len(dc)]:
    reps = 5 if n < len(dc) else 1; acc_ = {"nb": [], "svm": [], "mlp": []}
    for rep in range(reps):
        Xs_, ys_ = sub(n, rep)
        acc_["nb"].append(MultinomialNB().fit(Xs_, ys_).score(db, dd_)); acc_["svm"].append(SVC().fit(Xs_, ys_).score(db, dd_))
        acc_["mlp"].append(MLPClassifier((64,), max_iter=2000, random_state=0).fit(Xs_, ys_).score(db, dd_))
    GROW.append(dict(n=n, **{k: r(np.mean(v), 3) for k, v in acc_.items()}))
assert GROW[-1]["mlp"] - GROW[0]["mlp"] > GROW[-1]["svm"] - GROW[0]["svm"]
MODELS = {"Naive Bayes": lambda: GaussianNB(), "Logistic": LRp, "Tree (depth 4)": lambda: DecisionTreeClassifier(max_depth=4, random_state=0),
          "KNN": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)), "SVM (RBF)": lambda: make_pipeline(StandardScaler(), SVC()),
          "MLP": lambda: make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=2000, random_state=0))}
g0 = np.random.default_rng(0); IXN = np.hstack([IX, g0.random((150, 200)) * np.ptp(IX, 0).mean()])
MX, MY = make_moons(n_samples=300, noise=0.2, random_state=0)
DSETS = [("iris", IX, IY), ("wine", WX, WY), ("breast cancer", BX, BY), ("digits", DX, DY), ("two moons*", MX, MY), ("iris + 200 random", IXN, IY)]
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
GRIDACC = [[r(cross_val_score(mk(), X_, y_, cv=cv5).mean(), 3) for mk in MODELS.values()] for _, X_, y_ in DSETS]
V2["L20"] = dict(few=FEW, grow=GROW, models=list(MODELS), datasets=[d[0] for d in DSETS], sizes=[len(d[2]) for d in DSETS],
                 feats=[d[1].shape[1] for d in DSETS], grid=GRIDACC, n_train=len(dc), n_test=len(dd_))
N["v2"] = V2
for k_, v_ in V2.items(): print("v2", k_, json.dumps(v_)[:900])

json.dump(N, open(os.path.join(HERE, "numbers_b.json"), "w"), indent=1, ensure_ascii=False)
for k in N: print(k, {kk: (vv if not isinstance(vv, dict) or "code" not in vv else "...") for kk, vv in N[k].items() if kk not in ("points",)})
for k in ["L15", "L16", "L17", "L18", "L19"]:
    print("----", k); print(N[k]["py"]["out"])
print("---- L20"); print(N["L20"]["py_text"]["out"]); print(N["L20"]["py_gauss"]["out"])
