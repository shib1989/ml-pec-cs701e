"""make_u1_figs.py — pictures for Machine Learning (PEC-CS701E) Unit 1 (Lectures 1-8), 1920x1080, SKF style.

Each picture: hook line on top (plain words, big), formal terms small underneath. Every number comes from
u1_numbers.json (made by u1_numbers.py). Real data: scikit-learn iris, breast cancer, diabetes, digits;
statsmodels co2. Teaching examples (10 SMS, umbrella rules, noisy sine curve, darts, circles, diagonal) are
labelled "example" on the picture.
Run: python3 u1_numbers.py && python3 make_u1_figs.py
"""
import json, os
import numpy as np
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from sklearn.datasets import load_iris, load_diabetes, load_digits, make_circles
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

S.setup()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "u1_numbers.json")))
AMBER, TEAL = "#D97706", "#0F766E"
KIND = {0: TEAL, 1: S.NAVY, 2: AMBER}          # setosa, versicolor, virginica
NAMES = ["setosa", "versicolor", "virginica"]
IX, IY = load_iris(return_X_y=True)


def fig(title, sub, lec):
    f = plt.figure(figsize=S.FIGSIZE)
    S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 1 · Lecture {lec} · SKF")
    return f


def save(f, name): S.save(f, os.path.join(OUT, name)); print("wrote", name)


def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=20, bold=True):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", transform=f.transFigure, fc=fc, ec="none"))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


def arrow(f, x1, y1, x2, y2, col=S.RED, lw=4):
    f.add_artist(FancyArrowPatch((x1, y1), (x2, y2), transform=f.transFigure, arrowstyle="-|>", mutation_scale=34, lw=lw, color=col))


def legend_nr(f, y=0.08, x=0.05, ok="navy ring: right", bad="red ring: wrong"):
    f.text(x, y, "●", color=S.NAVY, fontsize=18, va="center"); f.text(x + 0.02, y, ok, fontsize=16, color=S.NAVY, va="center")
    f.text(x + 0.22, y, "●", color=S.RED, fontsize=18, va="center"); f.text(x + 0.24, y, bad, fontsize=16, color=S.RED, va="center")


def kind_legend(ax, kinds=(0, 1, 2), loc="upper left"):
    for k in kinds: ax.scatter([], [], s=120, color=KIND[k], label=NAMES[k])
    ax.legend(loc=loc, fontsize=15, frameon=False)


# ============================ L1 ============================
L = N["L1"]
f = fig("Rules by hand, or rules learned from examples", "rule-based programming vs machine learning (data-driven)", 1)
for row, (y, lab, ins, mid, out, col) in enumerate([(0.56, "Old way", ["rules (you write)", "data"], "program", "answers", S.GREY),
                                                   (0.20, "Machine learning", ["data", "answers (examples)"], "learning", "rules (a model)", S.RED)]):
    f.text(0.05, y + 0.25, lab, fontsize=24, fontweight="bold", color=col)
    box(f, 0.05, y + 0.11, 0.22, 0.1, ins[0], fc=S.NAVY_T, tc=S.NAVY)
    box(f, 0.05, y - 0.01, 0.22, 0.1, ins[1], fc=S.NAVY_T, tc=S.NAVY)
    arrow(f, 0.29, y + 0.1, 0.38, y + 0.1)
    box(f, 0.40, y + 0.03, 0.2, 0.14, mid, fc=S.NAVY, fs=24)
    arrow(f, 0.62, y + 0.1, 0.71, y + 0.1)
    box(f, 0.73, y + 0.03, 0.22, 0.14, out, fc=S.RED if row else S.LIGHT, tc="white" if row else S.NAVY, fs=22)
f.text(0.05, 0.10, "Spam example: old way = you type 'if FREE then spam'; ML = show 10,000 marked SMS, the rule comes out.",
       fontsize=17, color=S.NAVY)
save(f, "1-1-rules-vs-learning.png")

f = fig("The whole subject in one line: data → model → answer → check → scale",
        "Machine Learning (PEC-CS701E): five units, one chain", 1)
steps = [("Data", "examples with\nnumbers", "Unit 1", "what ML is,\ntrain vs test"),
         ("Learn a model", "find the rule\nfrom the data", "Units 2, 4", "lines, trees, KNN,\nSVM, Bayes, neural nets"),
         ("Predict / group", "answer for a\nnew example", "Units 2, 3", "predict; group,\nshrink, combine"),
         ("Check", "is it right on\nnew data?", "Units 4, 5", "theory; accuracy,\ncross-validation"),
         ("Scale up", "millions of rows,\nmany machines", "Unit 5", "online and\ndistributed learning")]
for i, (h, d, u, w) in enumerate(steps):
    x = 0.04 + i * 0.19
    box(f, x, 0.52, 0.16, 0.17, h.replace(" / ", " /\n").replace("Learn a model", "Learn\na model"), fc=S.RED if i == 1 else S.NAVY, fs=21)
    f.text(x + 0.08, 0.47, d, ha="center", va="top", fontsize=16, color=S.NAVY)
    box(f, x, 0.25, 0.16, 0.07, u, fc=S.NAVY_T, tc=S.NAVY, fs=18)
    f.text(x + 0.08, 0.235, w, ha="center", va="top", fontsize=15, color=S.GREY)
    if i < 4: arrow(f, x + 0.163, 0.605, x + 0.187, 0.605, lw=3)
f.text(0.04, 0.76, f"Example:  100 flowers  →  rule 'petal > {L['best_t']} cm = virginica'  →  new flower: 'virginica'  →  "
       f"{100 - L['best_wrong']} of 100 right", fontsize=17, color=S.NAVY, fontweight="bold")
save(f, "1-1-nutshell.png")

f = fig("In 10 example SMS, 'click' and 'free' come mostly in spam", "features from text: count each word in spam and in normal messages (example messages, made up for teaching)", 1)
for i, (m, l) in enumerate(L["sms"]):
    y = 0.79 - i * 0.068
    f.text(0.04, y, "spam" if l else "normal", fontsize=15, color="white", fontweight="bold", va="center",
           bbox=dict(boxstyle="round,pad=0.25", fc=S.RED if l else S.NAVY, ec="none"))
    f.text(0.115, y, m, fontsize=16, color=S.NAVY, va="center")
ax = f.add_axes((0.60, 0.16, 0.36, 0.62))
wds = L["words"]; xs = np.arange(len(wds))
ax.bar(xs - 0.2, [L["word_counts"][w][0] for w in wds], 0.4, color=S.RED, label="in 5 spam")
ax.bar(xs + 0.2, [L["word_counts"][w][1] for w in wds], 0.4, color=S.NAVY, label="in 5 normal")
ax.set_xticks(xs, [f"'{w}'" for w in wds], fontsize=16); ax.set_ylabel("messages with the word"); ax.set_yticks(range(6))
ax.legend(fontsize=15, frameon=False)
save(f, "1-1-spam-words.png")

f = fig(f"Try every cut: petal length {L['best_t']} cm makes the fewest mistakes ({L['best_wrong']} of 100)",
        "learning = search: the computer tries many rules and keeps the one with the fewest mistakes on the data", 1)
ax = f.add_axes((0.07, 0.52, 0.88, 0.26))
rng = np.random.default_rng(0)
for k, vals, yv in [(1, L["pl_vers"], 0.3), (2, L["pl_virg"], -0.3)]:
    ax.scatter(vals, yv + rng.uniform(-0.15, 0.15, len(vals)), s=70, color=KIND[k], alpha=0.85, label=f"50 {NAMES[k]}")
ax.axvline(L["best_t"], color=S.RED, lw=3); ax.text(L["best_t"] + 0.03, 0.95, f"best cut {L['best_t']} cm", color=S.RED, fontsize=16, fontweight="bold")
ax.set_yticks([]); ax.set_xlim(2.9, 7.1); ax.set_ylim(-0.7, 1.2); ax.set_xlabel("petal length (cm)")
ax.legend(loc="upper left", fontsize=15, frameon=False, ncol=2)
ax2 = f.add_axes((0.07, 0.14, 0.88, 0.26))
cols = [S.RED if t == L["best_t"] else S.NAVY_T for t in L["thresholds"]]
ax2.bar(range(len(L["thresholds"])), L["wrong"], color=cols)
for i, w in enumerate(L["wrong"]): ax2.text(i, w + 0.5, str(w), ha="center", fontsize=16, color=S.NAVY)
ax2.set_xticks(range(len(L["thresholds"])), [f"{t}" for t in L["thresholds"]]); ax2.set_ylabel("mistakes"); ax2.set_xlabel("cut tried (cm)")
ax2.set_ylim(0, max(L["wrong"]) + 5)
save(f, "1-1-threshold-search.png")

f = fig("Three ways to learn: with answers, without answers, by reward", "supervised · unsupervised · reinforcement learning", 1)
ax = f.add_axes((0.05, 0.2, 0.27, 0.5))
for k in range(3): ax.scatter(IX[IY == k, 2], IX[IY == k, 3], s=40, color=KIND[k], label=NAMES[k])
ax.set_title("supervised: names given", fontsize=18); ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)")
ax.legend(fontsize=14, frameon=False, loc="upper left")
ax = f.add_axes((0.38, 0.2, 0.27, 0.5))
ax.scatter(IX[:, 2], IX[:, 3], s=40, color=S.GREY)
ax.set_title("unsupervised: no names", fontsize=18); ax.set_xlabel("petal length (cm)")
ax.text(1.2, 2.3, "find groups\nby itself", fontsize=17, color=S.NAVY, va="top")
ax = f.add_axes((0.71, 0.2, 0.25, 0.5)); ax.set_xlim(0, 4); ax.set_ylim(0, 4); ax.set_aspect("equal"); ax.axis("off")
for i in range(4):
    for j in range(4): ax.add_patch(Rectangle((i, j), 1, 1, fc="white", ec=S.GREY, lw=1.5))
ax.add_patch(Rectangle((3, 3), 1, 1, fc=S.NAVY_T, ec=S.GREY)); ax.text(3.5, 3.78, "+10", ha="center", va="center", fontsize=18, color=S.NAVY, fontweight="bold")
ax.add_patch(Rectangle((2, 1), 1, 1, fc=S.RED_T, ec=S.GREY)); ax.text(2.5, 1.5, "−10", ha="center", va="center", fontsize=18, color=S.RED, fontweight="bold")
path = [(0.5, 0.5), (0.5, 1.5), (1.5, 1.5), (1.5, 2.5), (2.5, 2.5), (2.5, 3.3), (3.4, 3.3)]
ax.plot(*zip(*path), color=S.NAVY, lw=3, marker="o", ms=8)
ax.set_title("reinforcement: learn by reward", fontsize=18, color=S.NAVY, fontweight="bold")
ax.text(0, -0.35, "a game agent tries moves;\n+10 = goal, −10 = trap", fontsize=15, color=S.GREY, va="top")
save(f, "1-1-ml-types.png")

f = fig(f"Learned from 6 flowers, the cut makes {L['few_wrong']} mistakes on {L['n_rest']} new ones; from 100, only {L['full_wrong_on_rest']}",
        "too little data: the learned rule fits the few examples it saw and fails on new ones", 1)
for row, (lab, t, col, txtm) in enumerate([(f"learned from 6 flowers: cut at {L['few_t']} cm", L["few_t"], S.RED, f"{L['few_wrong']} mistakes"),
                                           (f"learned from all 100: cut at {L['best_t']} cm", L["best_t"], S.NAVY, f"{L['full_wrong_on_rest']} mistakes")]):
    ax = f.add_axes((0.13, 0.50 - row * 0.33, 0.58, 0.22))
    rng = np.random.default_rng(1)
    ax.scatter(L["pl_vers"], 0.25 + rng.uniform(-0.12, 0.12, 50), s=55, color=KIND[1], alpha=0.35)
    ax.scatter(L["pl_virg"], -0.25 + rng.uniform(-0.12, 0.12, 50), s=55, color=KIND[2], alpha=0.35)
    if row == 0:
        ax.scatter(L["few_vers"], [0.25] * 3, s=240, color=KIND[1], edgecolor="black", lw=2, zorder=3)
        ax.scatter(L["few_virg"], [-0.25] * 3, s=240, color=KIND[2], edgecolor="black", lw=2, zorder=3)
    ax.axvline(t, color=col, lw=4); ax.set_yticks([0.25, -0.25], ["versicolor", "virginica"]); ax.set_xlim(2.9, 7.1)
    ax.set_title(lab, fontsize=18, color=col, loc="left")
    if row == 1: ax.set_xlabel("petal length (cm)")
    else: ax.set_xticklabels([])
    f.text(0.75, 0.62 - row * 0.33, txtm, fontsize=30, fontweight="bold", color=col)
    f.text(0.75, 0.57 - row * 0.33, f"on the same {L['n_rest']} new flowers", fontsize=16, color=S.GREY)
f.text(0.75, 0.10, "big dots with black ring =\nthe 6 flowers it learned from", fontsize=15, color=S.GREY)
save(f, "1-1-failure-few-flowers.png")

# ============================ L2 ============================
L = N["L2"]
f = fig("Flowers of one kind sit together", "classification: each flower has features (petal length, width) and a label (its kind); 150 real flowers", 2)
ax = f.add_axes((0.08, 0.17, 0.62, 0.64))
for k in range(3): ax.scatter(IX[IY == k, 2], IX[IY == k, 3], s=70, color=KIND[k], label=f"{NAMES[k]} (50)", alpha=0.85)
ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)"); ax.legend(loc="upper left", fontsize=15, frameon=False)
f.text(0.74, 0.62, "features", fontsize=22, fontweight="bold", color=S.NAVY); f.text(0.74, 0.57, "the inputs: 2 numbers", fontsize=17, color=S.GREY)
f.text(0.74, 0.44, "label", fontsize=22, fontweight="bold", color=S.NAVY); f.text(0.74, 0.39, "the answer: the kind", fontsize=17, color=S.GREY)
f.text(0.74, 0.26, "setosa sits alone;\nthe other two touch", fontsize=18, color=S.NAVY)
save(f, "1-2-iris-scatter.png")

k_ = IY > 0; PL, PW, NM = IX[k_, 2], IX[k_, 3], IY[k_]
f = fig(f"A tilted border makes fewer mistakes: {L['line_wrong']} instead of {N['L1']['best_wrong']}",
        "decision boundary: the line where the answer changes from one class to the other (100 real flowers)", 2)
for j, (title_, guess, draw) in enumerate([(f"cut: petal length > {N['L1']['best_t']}", PL > N["L1"]["best_t"], "v"),
                                          (f"tilted line: length + width > {L['line_c']}", PL + PW > L["line_c"], "t")]):
    ax = f.add_axes((0.07 + j * 0.47, 0.22, 0.40, 0.55))
    wrong = guess != (NM == 2)
    for k in (1, 2): ax.scatter(PL[NM == k], PW[NM == k], s=70, color=KIND[k], alpha=0.8)
    ax.scatter(PL[wrong], PW[wrong], s=260, facecolor="none", edgecolor=S.RED, lw=3)
    xx = np.linspace(2.8, 7.1, 10)
    if draw == "v": ax.axvline(N["L1"]["best_t"], color=S.NAVY, lw=3)
    else: ax.plot(xx, L["line_c"] - xx, color=S.NAVY, lw=3)
    ax.set_xlim(2.8, 7.1); ax.set_ylim(0.9, 2.6); ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)")
    ax.set_title(f"{title_}: {int(wrong.sum())} wrong", fontsize=18, color=S.NAVY)
    if j == 0: kind_legend(ax, (1, 2))
f.text(0.05, 0.075, "red ring = wrong side of the border", fontsize=16, color=S.RED)
f.text(0.40, 0.075, "navy line = the decision boundary", fontsize=16, color=S.NAVY)
save(f, "1-2-boundary.png")

SL = IX[k_, 0]
f = fig(f"Sepal length alone: the two kinds overlap; the best cut still gets {L['sepal_best_wrong']} of 100 wrong",
        "overlapping classes: no border can be perfect when the features do not separate the classes", 2)
ax = f.add_axes((0.08, 0.17, 0.86, 0.6))
bins = np.arange(4.85, 8.0, 0.2)
ax.hist(SL[NM == 1], bins=bins, color=KIND[1], alpha=0.75, label="versicolor")
ax.hist(SL[NM == 2], bins=bins, color=KIND[2], alpha=0.6, label="virginica")
ax.axvline(L["sepal_best_t"], color=S.RED, lw=3); ax.text(L["sepal_best_t"] + 0.04, 11.5, f"best cut {L['sepal_best_t']} cm", color=S.RED, fontsize=17, fontweight="bold")
ax.set_xlabel("sepal length (cm)"); ax.set_ylabel("number of flowers"); ax.legend(fontsize=16, frameon=False, loc="upper right")
save(f, "1-2-overlap.png")

# ============================ L3 ============================
L = N["L3"]
DX, DY = load_diabetes(return_X_y=True, scaled=False); BMI = DX[:, 2]
f = fig(f"Higher BMI, higher score: the line predicts {L['pred30']:.0f} for BMI 30",
        "regression: the answer is a number (disease progression score one year later; 442 real patients)", 3)
ax = f.add_axes((0.08, 0.17, 0.62, 0.64))
ax.scatter(BMI, DY, s=40, color=S.NAVY, alpha=0.5)
xx = np.linspace(BMI.min(), BMI.max(), 10); ax.plot(xx, L["a"] + L["b"] * xx, color=S.RED, lw=4)
ax.scatter([30], [L["pred30"]], s=300, color=S.RED, zorder=4, edgecolor="white", lw=2)
ax.annotate(f"BMI 30 → {L['pred30']:.0f}", (30, L["pred30"]), (31.5, 60), fontsize=18, color=S.RED, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=2))
ax.set_xlabel("body mass index, BMI (input x)"); ax.set_ylabel("progression score (output y)")
f.text(0.74, 0.66, "the line", fontsize=22, fontweight="bold", color=S.NAVY)
f.text(0.74, 0.60, f"y = {L['a']} + {L['b']}x", fontsize=19, color=S.RED, family="monospace")
f.text(0.74, 0.47, "average miss", fontsize=22, fontweight="bold", color=S.NAVY)
f.text(0.74, 0.41, f"{L['mae']} points", fontsize=20, color=S.NAVY)
f.text(0.74, 0.36, f"(scores run {L['ymin']} to {L['ymax']})", fontsize=16, color=S.GREY)
save(f, "1-3-diabetes-line.png")

f = fig("Same 442 patients, two questions: 'how much?' or 'high or low?'",
        "regression gives a number; classification gives a class (here: score above the middle value, " + f"{L['median']})", 3)
ax = f.add_axes((0.07, 0.24, 0.40, 0.51))
ax.scatter(BMI, DY, s=30, color=S.NAVY, alpha=0.5); ax.plot(xx, L["a"] + L["b"] * xx, color=S.RED, lw=4)
ax.set_title("regression: predict the score", fontsize=18); ax.set_xlabel("BMI"); ax.set_ylabel("progression score")
ax = f.add_axes((0.55, 0.24, 0.40, 0.51))
hi = DY > L["median"]
ax.scatter(BMI[hi], DY[hi], s=30, color=AMBER, alpha=0.7, label="high"); ax.scatter(BMI[~hi], DY[~hi], s=30, color=TEAL, alpha=0.7, label="low")
ax.axvline(L["bmi_t"], color=S.NAVY, lw=3); ax.set_title(f"classification: high or low? cut BMI {L['bmi_t']}", fontsize=18)
ax.set_xlabel("BMI"); ax.legend(fontsize=15, frameon=False, loc="upper left")
f.text(0.55, 0.075, f"the cut names {L['bmi_acc']}% of patients right", fontsize=17, color=S.NAVY, fontweight="bold")
f.text(0.07, 0.075, f"the line misses by {L['mae']} points on average", fontsize=17, color=S.NAVY, fontweight="bold")
save(f, "1-3-two-questions.png")

y = np.array(L["co2_y"]); t = np.arange(len(y)) / 12 + 1990
f = fig(f"A straight line misses CO2's yearly up-and-down by {L['co2_mae']} ppm on average",
        "when regression fails: the model's shape (a straight line) cannot follow a curved pattern (Mauna Loa CO2, 1990-1994, monthly)", 3)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
ax.plot(t, y, color=S.NAVY, lw=3, marker="o", ms=6, label="measured CO2 (real)")
ax.plot(t, L["co2_line"][0] + L["co2_line"][1] * (t - 1990), color=S.RED, lw=4, label="best straight line")
ax.set_xlabel("year"); ax.set_ylabel("CO2 in air (ppm)"); ax.legend(fontsize=16, frameon=False, loc="upper left")
save(f, "1-3-co2-line-fails.png")

# ============================ L4 ============================
L = N["L4"]
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(IX)
f = fig(f"No names given, K-Means still finds 3 groups; {L['agree']} of 150 flowers match the real kinds",
        "clustering: group similar examples with no labels (K-Means, Lecture 21; all 4 measurements used)", 4)
ax = f.add_axes((0.07, 0.15, 0.40, 0.6)); ax.scatter(IX[:, 2], IX[:, 3], s=50, color=S.GREY)
ax.set_title("what the computer gets: no names", fontsize=18); ax.set_xlabel("petal length (cm)"); ax.set_ylabel("petal width (cm)")
ax = f.add_axes((0.55, 0.15, 0.40, 0.6))
GC = [S.NAVY, TEAL, AMBER]
for g in range(3): ax.scatter(IX[km.labels_ == g, 2], IX[km.labels_ == g, 3], s=50, color=GC[g], label=f"group {g} ({L['sizes'][g]})")
ax.set_title("what it finds: 3 groups", fontsize=18); ax.set_xlabel("petal length (cm)"); ax.legend(fontsize=15, frameon=False, loc="upper left")
save(f, "1-4-clusters.png")

DGX, DGY = load_digits(return_X_y=True)
Z = PCA(2, random_state=0).fit_transform(DGX)
f = fig("64 pixel numbers squeezed to 2: the digits 0, 1, 4 and 6 still form their own groups",
        f"dimensionality reduction: keep a few numbers per example (PCA, Lecture 25); 1,797 real 8×8 digit images", 4)
ax = f.add_axes((0.07, 0.17, 0.58, 0.64))
for d, c in zip([0, 1, 4, 6], [S.NAVY, AMBER, TEAL, S.GREY]):
    m = DGY == d; ax.scatter(Z[m, 0], Z[m, 1], s=40, color=c, alpha=0.7, label=f"digit {d}")
ax.set_xlabel("new number 1"); ax.set_ylabel("new number 2"); ax.legend(fontsize=15, frameon=False, loc="upper right")
for j, idx in enumerate([0, 1, 4]):
    a = f.add_axes((0.70 + j * 0.095, 0.55, 0.08, 0.15)); a.imshow(DGX[idx].reshape(8, 8), cmap="gray_r"); a.set_xticks([]); a.set_yticks([])
f.text(0.70, 0.73, "each image = 8 × 8 = 64 numbers", fontsize=16, color=S.NAVY)
f.text(0.70, 0.45, "64 numbers in  →  2 numbers out", fontsize=17, color=S.NAVY, fontweight="bold")
f.text(0.70, 0.40, f"the 2 keep {L['pca_var']}% of the spread", fontsize=16, color=S.GREY)
save(f, "1-4-digits-2d.png")

f = fig("Petal lengths pile up in two hills; no flower between 2 and 3 cm",
        "density estimation: how common is each value? (histogram of 150 real petal lengths, 0.5 cm bins)", 4)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
e = L["hist_edges"]; c = L["hist_counts"]
ax.bar(e[:-1], c, width=0.48, align="edge", color=S.NAVY)
for x0, v in zip(e[:-1], c): ax.text(x0 + 0.24, v + 0.5, str(v), ha="center", fontsize=16, color=S.NAVY)
ax.set_xticks(e); ax.set_xlabel("petal length (cm)"); ax.set_ylabel("number of flowers"); ax.set_ylim(0, max(c) + 4)
ax.annotate("rare = unusual", (2.5, 1), (2.2, 15), fontsize=18, color=S.RED, fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=2))
save(f, "1-4-density.png")

U = np.random.default_rng(0).uniform(0, 10, (200, 2))
ku = KMeans(3, n_init=10, random_state=0).fit(U)
f = fig("K-Means 'finds' 3 groups even in pure random dots", "failure: clustering always returns groups; it never says 'there are no groups here' (200 random points, example)", 4)
ax = f.add_axes((0.25, 0.16, 0.5, 0.64))
for g in range(3): ax.scatter(U[ku.labels_ == g, 0], U[ku.labels_ == g, 1], s=60, color=GC[g], label=f"group {g} ({L['noise_sizes'][g]})")
ax.set_xlabel("x (random)"); ax.set_ylabel("y (random)"); ax.legend(fontsize=15, frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1))
save(f, "1-4-noise-clusters.png")

# ============================ L5 ============================
L = N["L5"]; C = N["curve"]
f = fig(f"Hide 1 in 5 patients: learn on {L['n_train']}, test on {L['n_test']} never seen",
        f"train-test split: {L['n']} real patients (breast cancer data), 80% training set, 20% test set", 5)
ax = f.add_axes((0.06, 0.45, 0.88, 0.18)); ax.axis("off"); ax.set_xlim(0, L["n"]); ax.set_ylim(0, 1)
ax.add_patch(Rectangle((0, 0), L["n_train"], 1, fc=S.NAVY)); ax.add_patch(Rectangle((L["n_train"], 0), L["n_test"], 1, fc=AMBER))
ax.text(L["n_train"] / 2, 0.5, f"training set: {L['n_train']} patients", ha="center", va="center", fontsize=24, color="white", fontweight="bold")
ax.text(L["n_train"] + L["n_test"] / 2, 0.5, f"test: {L['n_test']}", ha="center", va="center", fontsize=22, color="white", fontweight="bold")
f.text(0.06, 0.33, "the model learns from these", fontsize=18, color=S.NAVY)
f.text(0.70, 0.33, "locked away until the end", fontsize=18, color=AMBER)
f.text(0.06, 0.20, f"{L['n']} × 0.8 = {L['n'] * 0.8:.1f}  →  {L['n_train']} train,  {L['n_test']} test", fontsize=20, color=S.NAVY, family="monospace")
save(f, "1-5-split.png")

xtr, ytr, xte, yte = map(np.array, (C["xtr"], C["ytr"], C["xte"], C["yte"]))
xx = np.linspace(0, 1, 400)
def pc(d, x): return np.vander(2 * x - 1, d + 1, increasing=True) @ np.array(C["coef"][str(d)])
# v2 (19 Dec): three fits side by side with plain names on top and the two errors drawn as bars under each fit
f = fig("Same 15 points, three models: too simple, just fit, too wiggly",
        "underfitting · good fit · overfitting (example curve: y = sin(2πx) + noise; 15 training points, 15 test points)", 5)
CAP = 1.0
for j, (d, big, small_, col) in enumerate([(1, "UNDERFIT", "too simple: a straight line (degree 1)", S.RED),
                                           (3, "JUST FIT", "follows the wave (degree 3)", S.NAVY),
                                           (12, "OVERFIT", "memorises the noise (degree 12)", S.RED)]):
    x0 = 0.06 + j * 0.315
    f.text(x0, 0.80, big, fontsize=24, fontweight="bold", color=col)
    f.text(x0, 0.765, small_, fontsize=14, color=S.GREY)
    ax = f.add_axes((x0, 0.40, 0.27, 0.34))
    ax.scatter(xtr, ytr, s=60, color=S.NAVY, zorder=3, label="training point"); ax.scatter(xte, yte, s=60, facecolor="white", edgecolor=AMBER, lw=2, zorder=3, label="test point")
    ax.plot(xx, pc(d, xx), color=col, lw=3); ax.set_ylim(-2, 2); ax.set_xticks([0, 0.5, 1]); ax.tick_params(labelsize=13)
    if j == 0: ax.legend(fontsize=13, frameon=False, loc="lower left"); ax.set_ylabel("y")
    bx = f.add_axes((x0 + 0.06, 0.13, 0.21, 0.17)); tr_, te_ = C["train_err"][d - 1], C["test_err"][d - 1]
    bx.barh([1, 0], [min(tr_, CAP), min(te_, CAP)], color=[S.NAVY, AMBER], height=0.6)
    bx.set_xlim(0, CAP * 1.25); bx.set_yticks([1, 0], ["train miss", "test miss"], fontsize=15); bx.tick_params(axis="x", labelsize=12)
    for yy, v in ((1, tr_), (0, te_)):
        lab = f"{v:.2f}" + ("  (off the scale)" if v > CAP else "")
        bx.text(min(v, CAP) + 0.03 if v <= CAP else 0.05, yy, lab, va="center", fontsize=16, fontweight="bold",
                color=(S.NAVY if yy else AMBER) if v <= CAP else "white")
    for sp in ("top", "right"): bx.spines[sp].set_visible(False)
f.text(0.06, 0.06, "miss = average distance from the true y (lower is better)", fontsize=14, color=S.GREY)
save(f, "1-5-three-fits.png")

# v2: the U-shaped test error curve over degree 1 to 12, with the three zones named
dd = np.arange(1, 13); bd = C["best_deg"]
f = fig(f"Test error falls, then rises: a U. Lowest at degree {bd}",
        "underfitting → good fit → overfitting as the model gets more flexible (example curve, 15 training and 15 test points)", 5)
ax = f.add_axes((0.08, 0.15, 0.86, 0.63)); TOP = 1.0
ax.axvspan(0.5, 2.5, color=S.RED_T, alpha=0.45); ax.axvspan(2.5, 8.5, color=S.NAVY_T, alpha=0.35); ax.axvspan(8.5, 12.5, color=S.RED_T, alpha=0.45)
for x_, t_, c_ in ((1.5, "UNDERFIT\ntoo simple", S.RED), (5.5, "JUST FIT", S.NAVY), (11, "OVERFIT\nmemorises", S.RED)):
    ax.text(x_, 0.93 if x_ < 10 else 0.6, t_, ha="center", va="top", fontsize=20, fontweight="bold", color=c_)
te = np.array(C["test_err"]); tr = np.array(C["train_err"])
ax.plot(dd, tr, color=S.NAVY, lw=4, marker="o", ms=10, label="training miss (seen points)")
ax.plot(dd, np.minimum(te, TOP), color=AMBER, lw=4, marker="s", ms=10, label="test miss (new points)")
for d_, v in zip(dd, te):
    if v > TOP:
        ax.annotate(f"{v:.1f}", xy=(d_, TOP * 0.985), xytext=(d_, TOP * 0.74), ha="center", fontsize=16, color=AMBER, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2.5))
ax.scatter([bd], [te[bd - 1]], s=420, facecolor="none", edgecolor=S.NAVY, lw=3, zorder=5)
ax.annotate(f"lowest test miss {te[bd - 1]:.3f}", xy=(bd, te[bd - 1]), xytext=(bd - 0.3, 0.45), fontsize=17, color=S.NAVY, fontweight="bold",
            arrowprops=dict(arrowstyle="-|>", color=S.NAVY, lw=2))
ax.set_xlim(0.5, 12.5); ax.set_ylim(0, TOP); ax.set_xticks(dd); ax.set_xlabel("polynomial degree (more flexible →)"); ax.set_ylabel("average miss")
ax.legend(fontsize=16, frameon=False, loc="upper center", bbox_to_anchor=(0.42, 0.80))
save(f, "1-5-u-curve.png")

f = fig(f"Training score climbs to 100%; test score stops near {max(L['te_acc'])}% after depth {L['best_depth']}",
        "overfitting on real data: decision trees of growing depth, breast cancer data, average of 10 random splits", 5)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
ax.plot(L["depths"], L["tr_acc"], color=S.NAVY, lw=4, marker="o", ms=9, label="training accuracy (seen patients)")
ax.plot(L["depths"], L["te_acc"], color=AMBER, lw=4, marker="s", ms=9, label="test accuracy (new patients)")
ax.fill_between(L["depths"], L["te_acc"], L["tr_acc"], color=S.RED_T, alpha=0.6)
ax.text(9, 97, "gap = memorising", fontsize=18, color=S.RED, fontweight="bold")
ax.set_xlabel("tree depth (how many yes/no questions in a row)"); ax.set_ylabel("accuracy (%)"); ax.set_xticks(L["depths"])
ax.legend(fontsize=16, frameon=False, loc="lower right"); ax.set_ylim(89, 101)
save(f, "1-5-depth-curve.png")

f = fig(f"More training patients: test score rises from {L['lc_te'][0]}% to {L['lc_te'][-1]}%; the gap shrinks",
        "learning curve: a fully grown tree trained on more and more patients, breast cancer data, average of 10 random splits", 5)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
ax.plot(L["sizes"], L["lc_tr"], color=S.NAVY, lw=4, marker="o", ms=9, label="training accuracy")
ax.plot(L["sizes"], L["lc_te"], color=AMBER, lw=4, marker="s", ms=9, label="test accuracy")
ax.fill_between(L["sizes"], L["lc_te"], L["lc_tr"], color=S.RED_T, alpha=0.6)
for s_, v in zip(L["sizes"], L["lc_te"]):
    if s_ != 40: ax.text(s_, v - 0.9, f"{v}", ha="center", fontsize=15, color=AMBER)
ax.set_xlabel("number of training patients"); ax.set_ylabel("accuracy (%)"); ax.set_xticks(L["sizes"])
ax.legend(fontsize=16, frameon=False, loc="upper center", ncol=2); ax.set_ylim(87, 103.5)
save(f, "1-5-learning-curve.png")

# v2: dartboard in plain words, each board with its aim error and spread (picture, not data)
DS = L["dart_stats"]
f = fig("Bias = the darts land off the centre; variance = the darts scatter",
        "bias–variance as a dartboard (a picture, not data): centre = the true answer; each dart = one model trained on different data", 5)
for j, (key, top, mid, col) in enumerate([("lb_lv", "On target, steady", "just fit", S.NAVY), ("lb_hv", "On target on average,\nbut scattered", "overfit (high variance)", S.RED),
                                          ("hb_lv", "Steady, but\noff target", "underfit (high bias)", S.RED), ("hb_hv", "Off target AND\nscattered", "worst of both", S.RED)]):
    ax = f.add_axes((0.04 + j * 0.24, 0.30, 0.20, 0.38)); ax.set_aspect("equal"); ax.axis("off")
    for rad, c in [(1.0, S.LIGHT), (0.66, "white"), (0.33, S.LIGHT), (0.1, S.NAVY_T)]: ax.add_patch(Circle((0, 0), rad, fc=c, ec=S.GREY, lw=1.5))
    d = np.array(L["darts"][key]); ax.scatter(d[:, 0], d[:, 1], s=110, color=col, edgecolor="white", lw=1.5, zorder=3)
    c_ = d.mean(0); ax.scatter([c_[0]], [c_[1]], marker="x", s=220, color=S.NAVY if col == S.NAVY else S.RED, lw=4, zorder=4)
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-1.1, 1.1)
    f.text(0.14 + j * 0.24, 0.775, top, ha="center", va="top", fontsize=19, color=col, fontweight="bold", linespacing=1.15)
    f.text(0.14 + j * 0.24, 0.27, mid, ha="center", va="top", fontsize=16, color=col)
    f.text(0.14 + j * 0.24, 0.185, f"aim off {DS[key]['aim']:.2f}\nspread  {DS[key]['spread']:.2f}", ha="center", va="top", fontsize=15, color=S.NAVY, family="monospace", linespacing=1.3)
f.text(0.04, 0.06, "×  = centre of the darts.   aim off = bias (how far × is from the bull's-eye).   spread = variance (how far darts sit from ×).",
       fontsize=15, color=S.NAVY)
save(f, "1-5-dartboard.png")

# the interactive, drawn with the same numbers (degree 3 shown)
f = fig("Try it: drag the degree, watch train and test error", "1-5-overfit-underfit-interactive.html (opens in any browser, no internet); example curve y = sin(2πx) + noise", 5)
f.add_artist(FancyBboxPatch((0.05, 0.1), 0.9, 0.7, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure, fc="#F9FAFB", ec=S.LIGHT, lw=2, zorder=-10))
f.text(0.08, 0.74, "Polynomial degree: 3", fontsize=20, fontweight="bold", color=S.NAVY)
ax = f.add_axes((0.08, 0.68, 0.35, 0.03)); ax.axis("off"); ax.set_xlim(1, 12); ax.set_ylim(0, 1)
ax.plot([1, 12], [0.5, 0.5], color=S.GREY, lw=4); ax.scatter([3], [0.5], s=300, color=S.RED, zorder=3)
ax = f.add_axes((0.08, 0.16, 0.5, 0.46))
ax.scatter(xtr, ytr, s=60, color=S.NAVY, zorder=3, label="training"); ax.scatter(xte, yte, s=60, facecolor="white", edgecolor=AMBER, lw=2, zorder=3, label="test")
ax.plot(xx, pc(3, xx), color=S.RED, lw=3); ax.set_ylim(-2, 2); ax.legend(fontsize=14, frameon=False, loc="lower left"); ax.set_xlabel("x"); ax.set_ylabel("y")
ax = f.add_axes((0.66, 0.16, 0.26, 0.46))
dd = np.arange(1, 13)
ax.plot(dd, C["train_err"], color=S.NAVY, lw=3, marker="o", label="train error"); ax.plot(dd, C["test_err"], color=AMBER, lw=3, marker="s", label="test error")
ax.set_yscale("log"); ax.axvline(3, color=S.RED, lw=2); ax.set_xlabel("degree"); ax.set_ylabel("average miss (log scale)"); ax.legend(fontsize=14, frameon=False)
f.text(0.66, 0.70, f"train {C['train_err'][2]:.3f}   test {C['test_err'][2]:.3f}", fontsize=18, color=S.NAVY, fontweight="bold")
save(f, "1-5-interactive.png")

f = fig(f"Same tree, 20 different random splits: test score from {L['split_min']}% to {L['split_max']}%",
        "failure: with small data, one random split can be lucky or unlucky (breast cancer data, fully grown tree)", 5)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
sc = L["split_scores"]
ax.scatter(range(20), sc, s=160, color=[S.RED if v in (min(sc), max(sc)) else S.NAVY for v in sc], zorder=3)
ax.axhline(np.mean(sc), color=S.GREY, lw=2, ls="--"); ax.text(13.0, np.mean(sc) - 0.45, f"mean {np.mean(sc):.1f}%", fontsize=16, color=S.GREY, ha="left")
ax.set_xticks(range(20), [str(i) for i in range(20)]); ax.set_xlabel("random_state of the split"); ax.set_ylabel("test accuracy (%)")
save(f, "1-5-split-seeds.png")

# ============================ L6 ============================
L = N["L6"]
f = fig("A hypothesis space is a menu: every straight line is one choice", "hypothesis space H = all models of one shape; learning picks one h from it (example curve from Lecture 5)", 6)
rng = np.random.default_rng(2)
ax = f.add_axes((0.07, 0.21, 0.40, 0.54))
ax.scatter(xtr, ytr, s=70, color=S.NAVY, zorder=3)
for _ in range(14):
    a, b = rng.uniform(-1, 1), rng.uniform(-3, 3); ax.plot(xx, a + b * (2 * xx - 1), color=S.GREY, lw=1.5, alpha=0.6)
ax.plot(xx, pc(1, xx), color=S.RED, lw=4); ax.set_ylim(-2, 2); ax.set_title("H1: straight lines  y = a + b·x", fontsize=18); ax.set_xlabel("x"); ax.set_ylabel("y")
ax = f.add_axes((0.55, 0.21, 0.40, 0.54))
ax.scatter(xtr, ytr, s=70, color=S.NAVY, zorder=3)
for _ in range(14):
    w = rng.normal(0, 1.5, 4); ax.plot(xx, np.vander(2 * xx - 1, 4, increasing=True) @ w, color=S.GREY, lw=1.5, alpha=0.6)
ax.plot(xx, pc(3, xx), color=S.RED, lw=4); ax.set_ylim(-2, 2); ax.set_title("H3: cubic curves  y = a + b·x + c·x² + d·x³", fontsize=18); ax.set_xlabel("x")
f.text(0.07, 0.06, "grey = a few members of the menu      red = the one learning picks (fewest misses on training points)", fontsize=16, color=S.NAVY)
save(f, "1-6-many-lines.png")

f = fig("Bigger menu: training error keeps falling; test error blows up after degree 9",
        "model complexity: polynomial degree 1 to 12 on the example curve (15 training, 15 test points)", 6)
ax = f.add_axes((0.08, 0.17, 0.86, 0.61))
ax.plot(dd, C["train_err"], color=S.NAVY, lw=4, marker="o", ms=9, label="training error")
ax.plot(dd, C["test_err"], color=AMBER, lw=4, marker="s", ms=9, label="test error")
ax.set_yscale("log"); ax.set_xticks(dd); ax.set_xlabel("degree of the polynomial (bigger = bigger hypothesis space)"); ax.set_ylabel("average miss (log scale)")
best = int(np.argmin(C["test_err"])) + 1
ax.axvline(best, color=S.GREY, ls="--", lw=2); ax.text(best + 0.1, 3, f"lowest test error: degree {best}", fontsize=16, color=S.GREY)
ax.legend(fontsize=16, frameon=False, loc="upper left")
save(f, "1-6-degree-errors.png")

f = fig("16 possible umbrella rules; only 2 agree with all 3 days we saw",
        "version space = the rules in the hypothesis space that fit every training example (example: inputs cloudy? monsoon month?)", 6)
lab_in = ["not cloudy,\nnot monsoon", "not cloudy,\nmonsoon", "cloudy,\nnot monsoon", "cloudy,\nmonsoon"]
seen = {(a, b): v for a, b, v in L["seen"]}
okset = [tuple(o) for o in L["ok"]]
for i, rl in enumerate(L["rules"]):
    col_, row_ = i % 8, i // 8
    x0, y0 = 0.04 + col_ * 0.118, 0.50 - row_ * 0.31
    keep = tuple(rl) in okset
    f.add_artist(FancyBboxPatch((x0, y0), 0.105, 0.28, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure,
                                fc="white", ec=S.NAVY if keep else S.RED, lw=5 if keep else 1.5))
    f.text(x0 + 0.052, y0 + 0.25, f"rule {i + 1}", ha="center", fontsize=15, color=S.NAVY if keep else S.GREY, fontweight="bold")
    for j, inp in enumerate(L["inputs"]):
        v = rl[j]; clash = tuple(inp) in seen and seen[tuple(inp)] != v
        f.text(x0 + 0.052, y0 + 0.19 - j * 0.05, ("yes" if v else "no"), ha="center", fontsize=16,
               color=S.RED if clash else S.NAVY, fontweight="bold" if clash else "normal")
f.text(0.04, 0.125, "each card, top to bottom: neither / monsoon only / cloudy only / cloudy + monsoon",
       fontsize=15, color=S.GREY)
f.text(0.04, 0.075, "days seen: cloudy+monsoon → yes; neither → no; cloudy only → yes.   navy card = kept; red = clash",
       fontsize=15, color=S.NAVY)
save(f, "1-6-version-space.png")

f = fig("No straight line splits these 4 points: the version space is empty",
        "when the true rule is not in the hypothesis space (XOR: 'yes' when exactly one input is 1)", 6)
ax = f.add_axes((0.25, 0.16, 0.5, 0.62))
P4 = [(0, 0, 0), (1, 1, 0), (0, 1, 1), (1, 0, 1)]
for x_, y_, v in P4: ax.scatter(x_, y_, s=900, color=AMBER if v else S.NAVY, zorder=3); ax.text(x_ + 0.08, y_ + 0.08, "yes" if v else "no", fontsize=20, color=AMBER if v else S.NAVY, fontweight="bold")
for a, b in [(1.6, -1.0), (0.5, 0), (-0.4, 1.0)]:
    xl = np.linspace(-0.3, 1.3, 10); ax.plot(xl, a + b * xl, color=S.RED, lw=2, ls="--")
ax.set_xlim(-0.3, 1.4); ax.set_ylim(-0.3, 1.4); ax.set_xlabel("input 1"); ax.set_ylabel("input 2"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
f.text(0.78, 0.5, "every red line\nleaves a 'yes'\nand a 'no'\non the same side", fontsize=18, color=S.RED)
save(f, "1-6-xor.png")

# ============================ L7 ============================
L = N["L7"]
XS = IX[:, :2]
a_, b_, c_, d_ = train_test_split(XS, IY, test_size=0.3, random_state=0, stratify=IY)
gx, gy = np.meshgrid(np.linspace(4, 8.2, 300), np.linspace(1.8, 4.6, 300)); G = np.c_[gx.ravel(), gy.ravel()]
from matplotlib.colors import ListedColormap
cmap = ListedColormap(["#B7DCD6", S.NAVY_T, "#F6D9B0"])
f = fig("Same 105 flowers, three learners, three different borders", "inductive bias: the shape each learner assumes (iris sepal length and width; training flowers shown)", 7)
for j, (key, m, lab) in enumerate([("knn", KNeighborsClassifier(5), "KNN, k = 5: 'near means alike'"),
                                   ("tree", DecisionTreeClassifier(max_depth=3, random_state=0), "tree: straight cuts on one axis"),
                                   ("linear", LogisticRegression(max_iter=1000), "linear: straight lines")]):
    m.fit(a_, c_); ax = f.add_axes((0.05 + j * 0.32, 0.25, 0.28, 0.47))
    ax.contourf(gx, gy, m.predict(G).reshape(gx.shape), levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap)
    for k in range(3): ax.scatter(a_[c_ == k, 0], a_[c_ == k, 1], s=30, color=KIND[k], edgecolor="white", lw=0.5)
    ax.set_title(lab, fontsize=17); ax.set_xlabel("sepal length (cm)")
    if j == 0: ax.set_ylabel("sepal width (cm)")
    f.text(0.05 + j * 0.32, 0.075, f"test accuracy {L['acc'][key]}%", fontsize=18, color=S.NAVY, fontweight="bold")
f.text(0.05, 0.80, "colours: teal = setosa · navy = versicolor · amber = virginica", fontsize=15, color=S.NAVY)
save(f, "1-7-three-learners.png")

sg = np.random.default_rng(1); SX = sg.uniform(0, 1, (300, 2)); SY = (SX[:, 1] > SX[:, 0]).astype(int)
gx2, gy2 = np.meshgrid(np.linspace(0, 1, 300), np.linspace(0, 1, 300)); G2 = np.c_[gx2.ravel(), gy2.ravel()]
cm2 = ListedColormap([S.NAVY_T, "#F6D9B0"])
f = fig("A tree draws a diagonal border as a staircase", "axis-aligned splits: each tree question looks at one feature at a time (example: class = 'y above x', 200 training points)", 7)
for j, (m, lab, key) in enumerate([(DecisionTreeClassifier(max_depth=2, random_state=0), "tree, depth 2", L["stair"]["2"]),
                                   (DecisionTreeClassifier(max_depth=6, random_state=0), "tree, depth 6", L["stair"]["6"]),
                                   (LogisticRegression(), "linear", L["stair_lin"])]):
    m.fit(SX[:200], SY[:200]); ax = f.add_axes((0.06 + j * 0.32, 0.24, 0.26, 0.50)); ax.set_aspect("equal")
    ax.contourf(gx2, gy2, m.predict(G2).reshape(gx2.shape), levels=[-0.5, 0.5, 1.5], cmap=cm2)
    ax.scatter(SX[:200, 0], SX[:200, 1], s=14, c=[AMBER if v else S.NAVY for v in SY[:200]])
    ax.plot([0, 1], [0, 1], color=S.RED, lw=2, ls="--"); ax.set_title(lab, fontsize=18); ax.set_xlabel("x")
    f.text(0.06 + j * 0.32, 0.075, f"test accuracy {key}%", fontsize=18, color=S.NAVY, fontweight="bold")
f.text(0.06, 0.82, "red dashed line = the true border", fontsize=15, color=S.RED)
save(f, "1-7-staircase.png")

Xc, yc = make_circles(300, noise=0.1, factor=0.5, random_state=0)
ca_, cb_, cc_, cd_ = train_test_split(Xc, yc, test_size=0.3, random_state=0)
gx3, gy3 = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-1.5, 1.5, 300)); G3 = np.c_[gx3.ravel(), gy3.ravel()]
f = fig(f"A straight-line learner cannot draw a ring: {L['circ_lin']}% vs KNN's {L['circ_knn']}%",
        "wrong inductive bias: the true border is a circle, outside the linear model's hypothesis space (example: 300 generated points)", 7)
for j, (m, lab, acc) in enumerate([(LogisticRegression(), "linear model", L["circ_lin"]), (KNeighborsClassifier(5), "KNN, k = 5", L["circ_knn"])]):
    m.fit(ca_, cc_); ax = f.add_axes((0.12 + j * 0.42, 0.15, 0.34, 0.6)); ax.set_aspect("equal")
    ax.contourf(gx3, gy3, m.predict(G3).reshape(gx3.shape), levels=[-0.5, 0.5, 1.5], cmap=cm2)
    ax.scatter(ca_[:, 0], ca_[:, 1], s=22, c=[AMBER if v else S.NAVY for v in cc_])
    ax.set_title(f"{lab}: test accuracy {acc}%", fontsize=18, color=S.RED if j == 0 else S.NAVY)
save(f, "1-7-circles.png")

# ============================ L8 ============================
L = N["L8"]
f = fig("Look first: petals separate the 3 kinds better than sepals", "explore the data before any model (150 real iris flowers, 4 measurements each)", 8)
for j, (c0, c1, xl, yl) in enumerate([(0, 1, "sepal length (cm)", "sepal width (cm)"), (2, 3, "petal length (cm)", "petal width (cm)")]):
    ax = f.add_axes((0.07 + j * 0.47, 0.15, 0.40, 0.6))
    for k in range(3): ax.scatter(IX[IY == k, c0], IX[IY == k, c1], s=50, color=KIND[k], label=NAMES[k], alpha=0.85)
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(["sepals: kinds mixed", "petals: kinds apart"][j], fontsize=18, color=S.RED if j == 0 else S.NAVY)
    if j == 0: ax.legend(loc="upper right", fontsize=15, frameon=False)
save(f, "1-8-iris-look.png")

cm = np.array(L["cm"])
f = fig(f"{L['right']} of {L['n_test']} test flowers named right; one virginica called versicolor",
        "confusion table: rows = real kind, columns = the model's guess (KNN, k = 5; preview of Lecture 42)", 8)
ax = f.add_axes((0.25, 0.16, 0.5, 0.62))
for i in range(3):
    for j in range(3):
        v = cm[i, j]; col = S.NAVY if i == j else (S.RED if v else "white")
        ax.add_patch(Rectangle((j, 2 - i), 1, 1, fc=col if v else "white", ec=S.GREY, lw=2))
        ax.text(j + 0.5, 2.5 - i, str(v), ha="center", va="center", fontsize=34, fontweight="bold", color="white" if v else S.GREY)
ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_xticks([0.5, 1.5, 2.5], NAMES, fontsize=17); ax.set_yticks([2.5, 1.5, 0.5], NAMES, fontsize=17)
ax.set_xlabel("model's guess"); ax.set_ylabel("real kind"); ax.tick_params(length=0)
f.text(0.78, 0.5, "navy = right\nred = wrong", fontsize=18, color=S.NAVY)
save(f, "1-8-confusion.png")

f = fig("Unit 1 in one line: from 'what is ML' to your first model", "Lectures 1-8, CO1", 8)
ch = [("1", "What is ML", "rules learned\nfrom data"), ("2", "Classify", "name a\nclass"), ("3", "Regress", "predict a\nnumber"),
      ("4", "Unsupervised", "group, shrink,\nhow common"), ("5", "Train / test", "check on\nnew data"), ("6", "Hypothesis\nspace", "the menu\nof models"),
      ("7", "Inductive\nbias", "each learner's\nhabit"), ("8", "sklearn", "load, split,\nfit, score")]
for i, (n, h, d) in enumerate(ch):
    x = 0.03 + i * 0.12
    f.add_artist(Circle((x + 0.05, 0.66), 0.035, transform=f.transFigure, fc=S.RED if i == 7 else S.NAVY))
    f.text(x + 0.05, 0.66, n, ha="center", va="center", fontsize=24, color="white", fontweight="bold")
    f.text(x + 0.05, 0.56, h, ha="center", va="top", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(x + 0.05, 0.40, d, ha="center", va="top", fontsize=14, color=S.GREY)
    if i < 7: arrow(f, x + 0.088, 0.66, x + 0.132, 0.66, col=S.GREY, lw=2)
f.text(0.03, 0.18, "Next: Unit 2 opens the model box: linear regression, logistic regression, trees, KNN, SVM, Bayes.", fontsize=18, color=S.NAVY)
save(f, "1-8-unit-chain.png")
