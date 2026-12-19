"""make_figs_v2.py — v2 pictures for Unit 3: one "It fails here → use this instead" picture per lecture (L21-L29).
Same style as make_figs.py (1920x1080, hook line on top, formal term small). Numbers from v2_numbers.json.
Run: python3 v2_numbers.py && python3 make_figs_v2.py [21 22 ...]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/project-files/course-materials/machine-learning-v2/shared")
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

S.setup()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "v2_numbers.json")))
ONLY = sys.argv[1:]
GREY_M = "#9CA3AF"
POS = LinearSegmentedColormap.from_list("pos", [S.NAVY, "#7C8DB0", "#D1D5DB"])   # position along a curve: dark → light
def want(lec): return not ONLY or str(lec) in ONLY
def fig(title, sub, lec):
    assert len(title) <= 84 and len(sub) <= 135, (len(title), len(sub), title)
    f = plt.figure(figsize=S.FIGSIZE); S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 3 · Lecture {lec} · SKF"); return f
def save(f, name): S.save(f, os.path.join(OUT, name)); print("wrote", name)
def tag(f, x, y, text, bad, w=0.42):
    """panel header: red = where it fails, navy = what to use instead"""
    f.add_artist(FancyBboxPatch((x, y), w, 0.06, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure,
                                fc=S.RED if bad else S.NAVY, ec="none"))
    f.text(x + 0.015, y + 0.03, text, color="white", fontsize=19, fontweight="bold", va="center")
def strip(f, text):
    assert len(text) <= 90, (len(text), text)
    f.add_artist(FancyBboxPatch((0.03, 0.065), 0.94, 0.075, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure,
                                fc=S.LIGHT, ec="none"))
    f.text(0.045, 0.1025, text, fontsize=18, color=S.NAVY, va="center", fontweight="bold")
def bars(a, labels, vals, cols, ylab, lo=0.5, fmt="{:.3f}"):
    a.bar(range(len(vals)), vals, color=cols, width=0.6)
    for i, v in enumerate(vals): a.text(i, v + (1 - lo) * 0.02, fmt.format(v), ha="center", fontsize=22, fontweight="bold", color=cols[i])
    a.set_xticks(range(len(vals))); a.set_xticklabels(labels, fontsize=16); a.set_ylim(lo, 1.0); a.set_ylabel(ylab)

# ---------- L21: one random start vs k-means++ with 10 restarts (real iris, 150 flowers)
if want(21):
    L = N["L21"]
    f = fig(f"{L['stuck']} of {L['runs']} single random starts get stuck; k-means++ with 10 starts never does",
            "local minimum: K-Means only improves the start it is given  ·  real iris data, all 150 flowers, 4 measurements, K = 3", 21)
    for j, (key, txt_, bad) in enumerate([("J1", "fails: 1 random start, run 50 times", True), ("J10", "use instead: k-means++ with n_init = 10, run 50 times", False)]):
        tag(f, 0.05 + j * 0.47, 0.76, txt_.replace(", run 50 times", ""), bad)
        a = f.add_axes((0.07 + j * 0.47, 0.25, 0.40, 0.44))
        J = np.array(L[key]); rs = np.random.default_rng(j); yy = rs.uniform(-0.3, 0.3, len(J))
        a.scatter(J, yy, s=120, color=[S.RED if v > L["best"] + 1 else S.NAVY for v in J], alpha=0.85, edgecolor="white")
        a.set_xlim(70, 155); a.set_ylim(-1, 1); a.set_yticks([]); a.set_xlabel("WCSS of the final teams (lower is better)")
        a.axvline(L["best"], color=S.NAVY, ls="--", lw=1.5)
        n_bad = int(np.sum(J > L["best"] + 1))
        a.text(0.02, 0.88, f"{L['runs'] - n_bad} runs at the best WCSS {L['best']:.2f}", transform=a.transAxes, fontsize=18, color=S.NAVY, fontweight="bold")
        if n_bad: a.text(0.98, 0.08, f"{n_bad} runs stuck, up to {max(J):.2f}", transform=a.transAxes, ha="right", fontsize=18, color=S.RED, fontweight="bold")
        else: a.text(0.98, 0.08, "0 runs stuck", transform=a.transAxes, ha="right", fontsize=18, color=S.NAVY, fontweight="bold")
    strip(f, "Fix: start well (k-means++) and keep the best of many starts: write n_init=10.")
    save(f, "3-21-fails-use-instead.png")

# ---------- L22: moons, K-Means vs single linkage
if want(22):
    L = N["L22"]; X = np.array(L["X"])
    f = fig(f"Bent moons: K-Means gets {100*L['km_acc']:.1f}% right, single linkage gets {100*L['sl_acc']:.0f}%",
            "non-convex clusters: K-Means draws a straight cut  ·  SYNTHETIC data (make_moons, 300 points)  ·  single linkage: Lecture 23", 22)
    for j, (key, txt_, bad) in enumerate([("km", f"fails: K-Means, K = 2 ({100*L['km_acc']:.1f}% right)", True),
                                          ("sl", f"use instead: single linkage ({100*L['sl_acc']:.0f}% right)", False)]):
        tag(f, 0.05 + j * 0.47, 0.76, txt_, bad)
        a = f.add_axes((0.07 + j * 0.47, 0.18, 0.40, 0.54))
        lab = np.array(L[key])
        if np.mean(lab == np.array(L["y"])) < 0.5: lab = 1 - lab
        a.scatter(X[:, 0], X[:, 1], s=60, c=[S.NAVY if v == 0 else GREY_M for v in lab], edgecolor="white", lw=0.5)
        wrong = lab != np.array(L["y"])
        a.scatter(X[wrong, 0], X[wrong, 1], s=110, facecolor="none", edgecolor=S.RED, lw=2.2)
        a.set_xticks([]); a.set_yticks([])
    f.text(0.07, 0.12, "colour = the team the method chose;  red ring = put in the wrong moon", fontsize=17, color=S.NAVY)
    save(f, "3-22-fails-use-instead.png")

# ---------- L23: hierarchical time vs K-Means time
if want(23):
    L = N["L23"]; n = np.array(L["n"])
    f = fig(f"At {n[-1]:,} points the family tree takes {L['hier'][-1]:.1f} s; K-Means takes {L['km'][-1]:.2f} s",
            f"the tree needs all pair distances ({L['pairs_16000']:,} pairs at 16,000 points)  ·  SYNTHETIC 4-blob data; our computer's times", 23)
    a = f.add_axes((0.08, 0.20, 0.50, 0.56))
    a.plot(n, L["hier"], "-o", color=S.RED, lw=3.5, ms=11, label="hierarchical (Ward)")
    a.plot(n, L["km"], "-o", color=S.NAVY, lw=3.5, ms=11, label="K-Means")
    for i_, (x_, v) in enumerate(zip(n, L["hier"])): a.text(x_ - 300 if i_ else x_, v + (0.3 if i_ else 0.6), f"{v:.2f} s", ha="right" if i_ else "center", fontsize=17, color=S.RED, fontweight="bold")
    a.set_xticks(n); a.set_xticklabels([f"{v:,}" for v in n]); a.set_xlabel("number of points"); a.set_ylabel("seconds to cluster")
    a.legend(fontsize=17, frameon=False, loc="upper left"); a.set_ylim(0, max(L["hier"]) * 1.2)
    f.text(0.64, 0.70, "Doubling the points:", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.64, 0.64, f"hierarchical time × about {L['hier'][-1] / L['hier'][-2]:.0f}", fontsize=19, color=S.RED)
    f.text(0.64, 0.59, "K-Means time: hardly moves", fontsize=19, color=S.NAVY)
    f.text(0.64, 0.47, "Same quality (ARI, 1 = perfect):", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.64, 0.41, f"hierarchical {L['hier_ari'][-1]:.2f}  ·  K-Means {L['km_ari'][-1]:.2f}", fontsize=19, color=S.NAVY)
    f.text(0.64, 0.22, "Use the tree for a few thousand\nrows or fewer; K-Means for more.", fontsize=19, color=S.NAVY, linespacing=1.4)
    save(f, "3-23-fails-use-instead.png")

# ---------- L24: KNN with 300 useless columns
if want(24):
    L = N["L24"]
    f = fig(f"{L['n_noise']} useless columns drop KNN to {L['noisy']:.3f}; selecting {L['k']} columns first gives {L['select']:.3f}",
            f"curse of dimensionality  ·  real breast cancer data (569 patients, 30 measurements) + {L['n_noise']} random columns  ·  5-fold CV", 24)
    a = f.add_axes((0.10, 0.18, 0.55, 0.58))
    bars(a, ["30 real columns", f"30 real + {L['n_noise']} random", f"same, keep best {L['k']}\n(SelectKBest, F-score)"],
         [L["real"], L["noisy"], L["select"]], [S.NAVY, S.RED, S.NAVY], "accuracy (KNN, k = 5)", lo=0.8)
    f.text(0.70, 0.66, "Why it fails", fontsize=21, color=S.RED, fontweight="bold")
    f.text(0.70, 0.55, f"{L['n_noise']} random columns add\nrandom distance to every pair", fontsize=18, color=S.INK if hasattr(S, 'INK') else S.NAVY, linespacing=1.35)
    f.text(0.70, 0.42, "What wins", fontsize=21, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.31, "selection (today) keeps the\ncolumns that carry the label", fontsize=18, color=S.NAVY, linespacing=1.35)
    save(f, "3-24-fails-use-instead.png")

# ---------- L25: curved shape, PCA vs a non-linear method
if want(25):
    L = N["L25"]; X = np.array(L["X"]); t = np.array(L["t"]); zp = np.array(L["zp"]); zi = np.array(L["zi"])
    if np.corrcoef(zi, t)[0, 1] < 0: zi = -zi
    f = fig(f"PCA's straight line folds a curve: order kept {L['rho_pca']:.2f}; a non-linear method: {L['rho_nl']:.2f}",
            "PCA finds straight directions only  ·  SYNTHETIC curve, 200 points  ·  order kept: rank correlation with place on the curve", 25)
    a = f.add_axes((0.05, 0.22, 0.30, 0.50))
    a.scatter(X[:, 0], X[:, 1], c=t, cmap=POS, s=70, edgecolor="white", lw=0.4)
    m = np.array(L["mean"]); d = np.array(L["pc1_dir"])
    a.plot([m[0] - 1.4 * d[0], m[0] + 1.4 * d[0]], [m[1] - 1.4 * d[1], m[1] + 1.4 * d[1]], color=S.RED, lw=3)
    a.text(m[0] + 1.2 * d[0], m[1] + 1.2 * d[1] + 0.12, "PC1", color=S.RED, fontsize=18, fontweight="bold")
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title("input: a curved band (dark = start)", fontsize=18, color=S.NAVY)
    for j, (z, txt_, bad, rho) in enumerate([(zp, "fails: PCA, 1 component", True, L["rho_pca"]), (zi, "use instead: a non-linear method", False, L["rho_nl"])]):
        y0 = 0.70 - j * 0.29
        tag(f, 0.41, y0, txt_, bad, w=0.37)
        f.text(0.96, y0 + 0.03, f"order kept: {rho:.2f}", ha="right", va="center", fontsize=20, fontweight="bold", color=S.RED if bad else S.NAVY)
        a = f.add_axes((0.42, y0 - 0.15, 0.54, 0.12))
        a.scatter(z, np.random.default_rng(1).uniform(-1, 1, len(z)), c=t, cmap=POS, s=55, edgecolor="white", lw=0.3)
        a.set_yticks([]); a.set_xticks([]); a.set_ylim(-1.6, 1.6)
        for sp in ("left", "bottom"): a.spines[sp].set_visible(False)
        a.axhline(-1.5, color=S.GREY, lw=1.5)
        f.text(0.42, y0 - 0.185, "the 1-D score, low → high", fontsize=15, color=S.GREY)
    f.text(0.05, 0.12, "PCA: both ends of the curve get the same scores, so dark and light points mix.", fontsize=17, color=S.RED)
    f.text(0.05, 0.08, "Non-linear method: dark to light stays in order. (Such methods are beyond our syllabus.)", fontsize=17, color=S.NAVY)
    save(f, "3-25-fails-use-instead.png")

# ---------- L26: label in a small-spread direction
if want(26):
    L = N["L26"]
    f = fig(f"PCA keeps the big spread and loses the label: {L['pca1']:.2f}; picking the column: {L['sel1']:.2f}",
            f"PCA never looks at the label  ·  SYNTHETIC: {L['n']} rows, 3 alike columns + 1 label column  ·  5-fold CV accuracy", 26)
    a = f.add_axes((0.07, 0.20, 0.36, 0.52))
    a.bar(range(1, 5), L["ratio"], color=[S.RED, GREY_M, GREY_M, GREY_M], width=0.6)
    for i, v in enumerate(L["ratio"]): a.text(i + 1, v + 0.015, f"{100*v:.1f}%", ha="center", fontsize=18, fontweight="bold", color=S.NAVY)
    a.set_xticks(range(1, 5)); a.set_xticklabels(["PC1", "PC2", "PC3", "PC4"]); a.set_ylabel("share of spread")
    a.set_ylim(0, 0.9); a.set_title("PC1 holds the spread of the 3 alike columns", fontsize=17, color=S.NAVY, pad=12)
    a = f.add_axes((0.55, 0.20, 0.40, 0.52))
    bars(a, ["PCA → 1 component", "select 1 column\n(F-score, Lecture 24)"], [L["pca1"], L["sel1"]], [S.RED, S.NAVY], "accuracy (logistic regression)", lo=0.4)
    a.axhline(0.5, color=S.GREY, ls="--", lw=1.5); a.text(-0.45, 0.51, "coin toss", fontsize=15, color=S.GREY, ha="left", va="bottom")
    save(f, "3-26-fails-use-instead.png")

# ---------- L27: one deep tree vs bagging over 30 splits
if want(27):
    L = N["L27"]
    f = fig(f"One deep tree swings from {L['tree_min']:.3f} to {L['tree_max']:.3f}; bagging is higher and steadier",
            f"high variance (wobble when training rows change)  ·  real breast cancer data, {L['splits']} random 70/30 splits", 27)
    a = f.add_axes((0.15, 0.24, 0.80, 0.50))
    for j, (key, col, name) in enumerate([("tree", S.RED, "one deep tree"), ("bag", S.NAVY, "bagging, 100 trees")]):
        v = np.array(L[key]); yy = j + np.random.default_rng(j).uniform(-0.18, 0.18, len(v))
        a.scatter(v, yy, s=140, color=col, alpha=0.85, edgecolor="white")
        a.plot([L[key + "_mean"]] * 2, [j - 0.32, j + 0.32], color=col, lw=4)
        a.text(L[key + "_mean"], j + 0.38, f"mean {L[key + '_mean']:.3f}", ha="center", fontsize=18, color=col, fontweight="bold")
    a.set_yticks([0, 1]); a.set_yticklabels(["one deep tree", "bagging,\n100 trees"], fontsize=17); a.set_ylim(-0.6, 1.7)
    a.set_xlabel("test accuracy on one split (each dot = one split)")
    strip(f, f"Bias–variance: bagging cuts VARIANCE. It beat one tree on {L['bag_wins']} of {L['splits']} splits.")
    save(f, "3-27-fails-use-instead.png")

# ---------- L28: bagging vs random forest on digits
if want(28):
    L = N["L28"]
    f = fig(f"Bagged trees think alike ({100*L['agree_bag']:.1f}% agree); forest trees differ ({100*L['agree_rf']:.1f}%) and win",
            f"correlated trees cut variance less  ·  real handwritten digits ({L['n']:,} images), {L['splits']} random 70/30 splits", 28)
    a = f.add_axes((0.08, 0.24, 0.38, 0.48))
    bars(a, ["bagging", "random forest"], [L["agree_bag"], L["agree_rf"]], [S.RED, S.NAVY], "two trees give the same answer", lo=0.4)
    a.set_title("how often two trees agree (lower = more different)", fontsize=16, color=S.NAVY)
    a = f.add_axes((0.57, 0.24, 0.38, 0.48))
    bars(a, ["bagging", "random forest"], [L["bag_mean"], L["rf_mean"]], [S.RED, S.NAVY], "mean test accuracy", lo=0.9)
    a.set_title(f"forest wins on {L['rf_wins']} of {L['splits']} splits", fontsize=16, color=S.NAVY)
    strip(f, "Bias–variance: averaging cuts variance most when trees DIFFER. Random columns do that.")
    save(f, "3-28-fails-use-instead.png")

# ---------- L29: bias vs variance: which ensemble when
if want(29):
    L = N["L29"]; C = L["clean"]; Z = L["noisy"]
    f = fig("Bagging and boosting fail in opposite places",
            f"real breast cancer data, mean of {L['splits']} random 70/30 splits  ·  right: {int(100*L['flip'])}% of TRAINING labels flipped on purpose", 29)
    tag(f, 0.05, 0.76, "too simple (stumps): bagging fails", True)
    a = f.add_axes((0.09, 0.29, 0.38, 0.42))
    bars(a, ["1 stump", "bagging\n200 stumps", "AdaBoost\n200 stumps"], [C["stump"], C["bag"], C["ada"]], [GREY_M, S.RED, S.NAVY], "test accuracy", lo=0.8)
    tag(f, 0.53, 0.76, "noisy labels: boosting fails", True)
    a = f.add_axes((0.58, 0.29, 0.38, 0.42))
    bars(a, ["gradient\nboosting", "AdaBoost", "random\nforest"], [Z["gb"], Z["ada"], Z["rf"]], [S.RED, S.RED, S.NAVY], "test accuracy (clean test labels)", lo=0.8)
    strip(f, "Too simple (bias): boosting wins.  Noisy labels (variance): bagging / forest wins.")
    save(f, "3-29-fails-use-instead.png")
