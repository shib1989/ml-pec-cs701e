"""make_figs.py — pictures for Machine Learning (PEC-CS701E) Unit 5 (Lectures 40-46), 1920x1080, SKF style.

Each picture: a hook line on top (plain words, big) and the formal term small under it. Every number comes from
u5_numbers.json (made by make_numbers.py). Real data: scikit-learn digits, diabetes, breast cancer, iris.
Run: python3 make_numbers.py && python3 make_figs.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
from sklearn.datasets import load_digits, load_diabetes, load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score

S.setup()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "u5_numbers.json")))
GREY_M = "#9CA3AF"
ONLY = sys.argv[1:]          # optional: only these lectures, e.g. python3 make_figs.py 42


def fig(title, sub, lec):
    f = plt.figure(figsize=S.FIGSIZE)
    S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 5 · Lecture {lec} · SKF")
    return f


def save(f, name):
    S.save(f, os.path.join(OUT, name)); print("wrote", name)


def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=20, ec=None, bold=True, lw=2):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure,
                                fc=fc, ec=ec or fc, lw=lw))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
           fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(f, p1, p2, color=S.NAVY, lw=4, text=None, fs=17, dy=0.035):
    f.add_artist(FancyArrowPatch(p1, p2, transform=f.transFigure, arrowstyle="-|>", mutation_scale=32, lw=lw, color=color))
    if text:
        f.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + dy, text, ha="center", fontsize=fs, color=color, fontweight="bold")


def want(lec):
    return not ONLY or str(lec) in ONLY


def head(f, x, y, text, color=S.NAVY, fs=19, ha="left"):
    f.text(x, y, text, fontsize=fs, color=color, fontweight="bold", ha=ha)


# ============================== L40 online learning ==============================
dg = load_digits(); Xd = dg.data / 16.0; yd = dg.target
Xs, Xt, ys, yt = train_test_split(Xd, yd, test_size=0.3, stratify=yd, random_state=0)
L = N["L40"]
assert len(Xs) == L["stream"]["n_stream"] and len(Xt) == L["stream"]["n_test"]
acc = L["stream"]["acc"]; nb = L["stream"]["n_batches"]

if want(40):
    # --- definition: one batch in, an updated model out
    f = fig("New data keeps coming: the model learns a little from each batch",
            "online learning (learn as data arrives): partial_fit on one batch, then wait for the next", 40)
    head(f, 0.04, 0.78, "input: batch 1 = the next 50 images")
    for k in range(10):
        a = f.add_axes((0.04 + (k % 5) * 0.062, 0.52 - (k // 5) * 0.115, 0.055, 0.10))
        a.imshow(Xs[k].reshape(8, 8), cmap="gray_r", vmin=0, vmax=1); a.set_xticks([]); a.set_yticks([])
    f.text(0.04, 0.25, f"…and {L['stream']['batch'] - 10} more digits in this batch", fontsize=17, color=S.GREY)
    f.text(0.04, 0.19, f"then batch 2, batch 3, … batch {nb}", fontsize=17, color=S.GREY)
    arrow(f, (0.37, 0.48), (0.44, 0.48))
    box(f, 0.45, 0.39, 0.15, 0.18, "learn a little\n(partial_fit)", fs=19)
    arrow(f, (0.61, 0.48), (0.67, 0.48))
    a = f.add_axes((0.75, 0.22, 0.22, 0.46))
    xb = np.arange(1, nb + 1)
    a.plot(xb, acc, color=S.NAVY, lw=3); a.scatter([1, nb], [acc[0], acc[-1]], s=120, color=[S.RED, S.NAVY], zorder=3)
    a.text(1.5, acc[0] - 0.03, f"{acc[0]:.3f}", color=S.RED, fontsize=17, fontweight="bold", va="top")
    a.text(nb, acc[-1] - 0.06, f"{acc[-1]:.3f}", color=S.NAVY, fontsize=17, fontweight="bold", ha="right")
    a.set_ylim(0.5, 1.0); a.set_xlabel("batches seen"); a.set_ylabel("test accuracy")
    f.text(0.70, 0.75, "output: a better model\nafter each batch", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.04, 0.085, f"Real data: scikit-learn digits, {L['stream']['n_stream']:,} training images sent 50 at a time; "
           f"{L['stream']['n_test']} kept for testing.", fontsize=16, color=S.NAVY)
    save(f, "5-40-definition.png")

    # --- three paths: batch, mini-batch, SGD on the real diabetes (bmi) line
    dia = load_diabetes(); x = dia.data[:, 2]; yv = dia.target
    x = (x - x.mean()) / x.std(); yv = (yv - yv.mean()) / yv.std()
    W, B = np.meshgrid(np.linspace(-1.2, 1.2, 200), np.linspace(-0.6, 1.7, 200))
    Z = np.mean((W[..., None] * x + B[..., None] - yv) ** 2, axis=-1) / 2
    f = fig("Same hill, three ways down: all rows, 32 rows, or 1 row per step",
            "batch · mini-batch · stochastic gradient descent (SGD), on real diabetes data: 442 patients, BMI → disease score", 40)
    info = [("batch", "all 442 rows per step", "smooth, but slow per step", S.NAVY),
            ("mini", "32 rows per step", "a little wobbly", S.NAVY_M),
            ("sgd", "1 row per step", "zig-zag, very cheap", S.RED)]
    for j, (k, rows, how, col) in enumerate(info):
        a = f.add_axes((0.08 + j * 0.31, 0.29, 0.25, 0.44))
        a.contour(W, B, Z, levels=12, colors=GREY_M, linewidths=1)
        P = np.array(L["paths"][k])
        a.plot(P[:, 0], P[:, 1], "-o", color=col, lw=2.5, ms=5)
        a.scatter(*L["opt"], marker="*", s=500, color=S.NAVY, zorder=4, edgecolor="white")
        a.scatter(P[0, 0], P[0, 1], s=120, color=S.GREY, zorder=4)
        a.set_xlim(-1.2, 1.2); a.set_ylim(-0.6, 1.7)
        a.set_xlabel("w (slope)"); a.set_ylabel("b (intercept)" if j == 0 else "")
        a.set_title(["Batch", "Mini-batch", "SGD"][j] + ": " + rows, fontsize=17, color=col, loc="left")
        f.text(0.06 + j * 0.32, 0.135, f"loss after 25 steps: {L['loss_end'][k]:.3f}", fontsize=17, color=col, fontweight="bold")
        f.text(0.06 + j * 0.32, 0.085, how, fontsize=16, color=S.GREY)
    f.text(0.06, 0.80, f"★ = best line (loss {L['loss_opt']:.3f}).  Grey dot = start.  Both numbers scaled.", fontsize=16, color=S.NAVY)
    save(f, "5-40-three-paths.png")

    # --- stream accuracy vs all-at-once
    f = fig(f"After {nb} batches the stream model reaches {acc[-1]:.3f}; all-at-once gets {L['stream']['full_acc']:.3f}",
            "incremental learning with SGDClassifier.partial_fit; each image is seen once", 40)
    a = f.add_axes((0.08, 0.16, 0.86, 0.62))
    xb = np.arange(1, nb + 1) * L["stream"]["batch"]
    a.plot(xb, acc, "-o", color=S.NAVY, lw=3, ms=7, label="stream: 50 images at a time")
    a.axhline(L["stream"]["full_acc"], color=S.GREY, ls="--", lw=2.5, label="all 1,257 images at once")
    for k in (0, 5, nb - 1):
        a.annotate(f"batch {k + 1}: {acc[k]:.3f}", (xb[k], acc[k]), xytext=((15 if k < nb - 1 else -170), -38 if k == 0 else -45), textcoords="offset points",
                   fontsize=17, color=S.RED if k == 0 else S.NAVY, fontweight="bold")
    a.set_ylim(0.5, 1.0); a.set_xlabel("images seen so far"); a.set_ylabel("accuracy on 540 test images")
    a.legend(loc="lower right", fontsize=16, frameon=False)
    save(f, "5-40-stream-accuracy.png")

    # --- simulated concept drift
    D = L["drift"]; xb = np.arange(1, nb + 1)
    f = fig(f"The rule changed at batch {D['at'] + 1}: the frozen model falls to {D['frozen'][-1]:.3f}, the online one recovers",
            "concept drift (the meaning of the data changes); SIMULATED on real digits by changing the question", 40)
    a = f.add_axes((0.08, 0.16, 0.86, 0.58))
    a.axvspan(D["at"] + 0.5, nb + 0.5, color=S.RED_T, alpha=0.5, lw=0)
    a.plot(xb, D["live"], "-o", color=S.NAVY, lw=3, ms=7, label="online: keeps learning")
    a.plot(xb[D["at"] - 1:], D["frozen"][D["at"] - 1:], "-o", color=S.RED, lw=3, ms=7, label=f"frozen after batch {D['at']}")
    a.text(1.0, 0.95, "question A: is the digit 5 or more?", fontsize=18, color=S.NAVY, fontweight="bold")
    a.text(D["at"] + 1.2, 0.95, "question B: is the digit even?", fontsize=18, color=S.RED, fontweight="bold")
    a.set_ylim(0.25, 1.02); a.set_xlim(0.5, nb + 0.5); a.set_xlabel("batch number (50 images each)"); a.set_ylabel("test accuracy")
    a.legend(loc="lower left", fontsize=16, frameon=False)
    save(f, "5-40-drift.png")

    # --- failure: the stream sorted by digit
    Sd = L["sorted"]; tc = np.bincount(yt, minlength=10)
    assert tc.sum() == 540 and sum(Sd["pred_counts"]) == 540
    f = fig(f"Feed the digits in order (all 0s, then all 1s…): accuracy {Sd['acc']:.3f}, not {Sd['shuffled_acc']:.3f}",
            "catastrophic forgetting (new data wipes out old learning): the stream must be shuffled", 40)
    a = f.add_axes((0.08, 0.16, 0.86, 0.60))
    d = np.arange(10)
    a.bar(d - 0.2, tc, 0.4, color=GREY_M, label="true count in the test set")
    a.bar(d + 0.2, Sd["pred_counts"], 0.4, color=[S.RED if v > 1.5 * t else S.NAVY for v, t in zip(Sd["pred_counts"], tc)],
          label="how often the sorted-stream model says it")
    for i, v in enumerate(Sd["pred_counts"]):
        a.text(i + 0.2, v + 2, str(v), ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
    a.set_xticks(d); a.set_xlabel("digit"); a.set_ylabel("number of test images")
    a.legend(loc="upper left", fontsize=16, frameon=False)
    a.text(9, Sd["pred_counts"][9] + 14, "last seen,\nsaid most", ha="center", fontsize=16, color=S.RED, fontweight="bold")
    save(f, "5-40-failure-sorted.png")

# ============================== L41 distributed learning ==============================
L = N["L41"]; mr = L["mr"]
if want(41):
    # --- definition: split, work, combine
    f = fig("Too big for one machine? Split the work, then combine the answers",
            "distributed learning: several machines (workers) share one learning job", 41)
    box(f, 0.03, 0.42, 0.17, 0.22, "6 patients'\nmean radius\n" + ", ".join(f"{v:g}" for v in mr["rad"][:3]) + ",\n"
        + ", ".join(f"{v:g}" for v in mr["rad"][3:]), fc=S.LIGHT, tc=S.NAVY, fs=15)
    f.text(0.03, 0.67, "input: the data", fontsize=18, color=S.NAVY, fontweight="bold")
    for i, wv in enumerate(mr["workers"]):
        y = 0.62 - i * 0.17
        arrow(f, (0.21, 0.53), (0.31, y + 0.06), lw=3)
        box(f, 0.32, y, 0.30, 0.12, f"worker {i + 1}: " + " + ".join(f"{v:g}" for v in wv), fc=S.NAVY, fs=16)
        arrow(f, (0.63, y + 0.06), (0.69, 0.53), lw=3)
    box(f, 0.70, 0.44, 0.12, 0.18, "combine", fs=19, fc=S.RED)
    arrow(f, (0.83, 0.53), (0.86, 0.53), lw=3)
    box(f, 0.865, 0.42, 0.115, 0.22, f"one answer:\nmean\n{mr['mean']:.2f}", fc=S.LIGHT, tc=S.NAVY, fs=17)
    f.text(0.03, 0.12, "Real data: the first 6 patients of the Breast Cancer Wisconsin set (mean radius, in the data's units).",
           fontsize=16, color=S.NAVY)
    save(f, "5-41-definition.png")

    # --- data parallel vs model parallel
    f = fig("Two ways to share the work: split the data, or split the model",
            "data parallelism  ·  model parallelism", 41)
    head(f, 0.04, 0.77, "Data parallel: copy the model, share the rows", fs=19)
    for i in range(3):
        y = 0.58 - i * 0.15
        box(f, 0.04, y, 0.12, 0.10, f"rows part {i + 1}", fc=S.LIGHT, tc=S.NAVY, fs=16)
        arrow(f, (0.165, y + 0.05), (0.20, y + 0.05), lw=3)
        box(f, 0.205, y, 0.13, 0.10, "full model\ncopy", fc=S.NAVY, fs=15)
        arrow(f, (0.34, y + 0.05), (0.38, 0.43), lw=2.5)
    box(f, 0.385, 0.37, 0.10, 0.12, "average\nthe\ngradients", fc=S.RED, fs=14)
    f.text(0.04, 0.17, "Good when: the data is huge,\nthe model fits on one machine.", fontsize=17, color=S.NAVY)
    f.add_artist(plt.Line2D([0.52, 0.52], [0.12, 0.80], color=S.LIGHT, lw=3, transform=f.transFigure))
    head(f, 0.55, 0.77, "Model parallel: cut the model, pass the batch along", fs=19)
    box(f, 0.55, 0.43, 0.10, 0.12, "one\nbatch", fc=S.LIGHT, tc=S.NAVY, fs=16)
    for i in range(3):
        x = 0.68 + i * 0.105
        arrow(f, (x - 0.025, 0.49), (x - 0.003, 0.49), lw=3)
        box(f, x, 0.40, 0.085, 0.18, f"layers\n{['1–4', '5–8', '9–12'][i]}\nmachine {i + 1}", fc=S.NAVY, fs=14)
    f.text(0.55, 0.17, "Good when: the model is too big\nfor one machine's memory.", fontsize=17, color=S.NAVY)
    save(f, "5-41-data-vs-model-parallel.png")

    # --- MapReduce for a mean, with the trap
    f = fig(f"Map sends (sum, count); reduce adds them: {mr['S']:.2f} ÷ {mr['C']} = {mr['mean']:.2f}",
            "MapReduce: map = each worker summarises its own rows; reduce = combine the summaries", 41)
    head(f, 0.05, 0.77, "MAP (each worker)"); head(f, 0.42, 0.77, "REDUCE (one machine)"); head(f, 0.74, 0.77, "RESULT")
    for i, (wv, m) in enumerate(zip(mr["workers"], mr["maps"])):
        y = 0.60 - i * 0.15
        box(f, 0.05, y, 0.30, 0.11, f"worker {i + 1}  →  ({m[0]:.2f}, {m[1]})", fc=S.NAVY, fs=18)
        arrow(f, (0.36, y + 0.055), (0.42, 0.47), lw=2.5)
    box(f, 0.43, 0.38, 0.26, 0.18, f"sum = {mr['S']:.2f}\ncount = {mr['C']}", fc=S.RED, fs=20)
    arrow(f, (0.70, 0.47), (0.74, 0.47), lw=3)
    box(f, 0.75, 0.38, 0.21, 0.18, f"mean = {mr['mean']:.2f}", fc=S.LIGHT, tc=S.NAVY, fs=22)
    wm = mr["worker_means"]
    f.text(0.05, 0.17, f"Trap: averaging the workers' means, ({wm[0]:.2f} + {wm[1]:.2f} + {wm[2]:.2f}) ÷ 3 = {mr['mean_of_means']:.2f}, is WRONG.",
           fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.05, 0.115, "Workers hold 1, 2 and 3 rows. Send sums and counts, never ready-made means.", fontsize=17, color=S.NAVY)
    save(f, "5-41-mapreduce-mean.png")

    # --- federated learning (simulated phones)
    F = L["fed"]
    f = fig(f"5 phones train at home, share only the model: {F['acc'][-1]:.3f}, same as all data in one place",
            "federated learning (the data never leaves the phone); SIMULATED with 5 parts of the real digits set", 41)
    head(f, 0.04, 0.77, "images on each phone", fs=17)
    for i in range(5):
        y = 0.66 - i * 0.115
        box(f, 0.04, y, 0.15, 0.085, f"phone {i + 1}: {F['rows_per_phone'][i]}", fc=S.LIGHT, tc=S.NAVY, fs=16)
        arrow(f, (0.195, y + 0.042), (0.245, 0.45), lw=2, color=S.NAVY_M)
    box(f, 0.25, 0.38, 0.12, 0.15, "server:\naverage the\nmodels", fc=S.RED, fs=15)
    f.text(0.04, 0.10, "Phones send model numbers,\nnot photos. 10 rounds.", fontsize=17, color=S.NAVY)
    a = f.add_axes((0.50, 0.18, 0.47, 0.56))
    r = np.arange(1, F["rounds"] + 1)
    a.plot(r, F["acc"], "-o", color=S.NAVY, lw=3, ms=8, label="federated (5 phones)")
    a.axhline(F["central"], color=S.GREY, ls="--", lw=2.5, label=f"all data on one server: {F['central']:.3f}")
    a.axhline(F["alone"], color=S.RED, ls=":", lw=3, label=f"one phone alone: {F['alone']:.3f}")
    a.set_ylim(0.88, 0.97); a.set_xlabel("round"); a.set_ylabel("test accuracy"); a.set_xticks(r)
    a.legend(loc="lower right", fontsize=15, frameon=False)
    save(f, "5-41-federated.png")

# ============================== L42 metrics ==============================
L = N["L42"]; sc = np.array(L["scores"]); lab = np.array(L["labels"])


def matrix(f, x, y, w, h, tp, fn, fp, tn, fs=34, words=True):
    """2x2 confusion matrix in figure coords: rows = truth (malignant, benign), columns = model says."""
    cw, ch = w / 2, h / 2
    cells = [(0, 0, tp, "caught\n(TP, true positive)", True), (0, 1, fn, "missed\n(FN, false negative)", False),
             (1, 0, fp, "false alarm\n(FP, false positive)", False), (1, 1, tn, "rightly cleared\n(TN, true negative)", True)]
    for r, c, v, word, ok in cells:
        cx, cy = x + c * cw, y + (1 - r) * ch
        f.add_artist(Rectangle((cx, cy), cw, ch, transform=f.transFigure, fc=S.NAVY if ok else S.RED_T, ec="white", lw=4))
        tc = "white" if ok else S.RED
        f.text(cx + cw / 2, cy + ch * (0.62 if words else 0.5), str(v), ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        if words:
            f.text(cx + cw / 2, cy + ch * 0.25, word, ha="center", va="center", fontsize=15, color=tc, linespacing=1.15)
    f.text(x + cw / 2, y + h + 0.015, "says malignant", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(x + 1.5 * cw, y + h + 0.015, "says benign", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(x - 0.012, y + 1.5 * ch, "truly\nmalignant", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(x - 0.012, y + 0.5 * ch, "truly\nbenign", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")


if want(42):
    # --- definition: answers in, matrix out
    f = fig("Put every answer in one of four boxes: that is the confusion matrix",
            "confusion matrix: counts of (truth, model's answer) pairs; every metric today is built from it", 42)
    head(f, 0.04, 0.78, "input: truth and answer for each test patient")
    rows = [("patient", "score", "model says", "truth")]
    for k in range(6):
        rows.append((str(k + 1), f"{sc[k]:.2f}", "malignant" if sc[k] >= 0.5 else "benign", "malignant" if lab[k] else "benign"))
    for i, r in enumerate(rows):
        for j, t in enumerate(r):
            wrong = i > 0 and r[2] != r[3]
            f.text([0.05, 0.12, 0.20, 0.33][j], 0.70 - i * 0.075, t, fontsize=17, fontweight="bold" if i == 0 else "normal",
                   color=S.RED if (wrong and j >= 2) else S.NAVY)
    f.text(0.05, 0.12, "…143 test patients in all. Score ≥ 0.5 → 'malignant'.", fontsize=16, color=S.GREY)
    arrow(f, (0.45, 0.45), (0.52, 0.45), text="count")
    matrix(f, 0.62, 0.20, 0.34, 0.52, L["tp"], L["fn"], L["fp"], L["tn"])
    f.text(0.79, 0.80, "output: the confusion matrix", ha="center", fontsize=18, color=S.NAVY, fontweight="bold")
    save(f, "5-42-definition.png")

    # --- the matrix with formulas
    f = fig(f"The quick 2-measurement screen: {L['tp']} caught, {L['fn']} missed, {L['fp']} false alarms",
            f"Breast Cancer Wisconsin test set, {L['n_test']} patients ({L['pos_test']} malignant); threshold 0.5", 42)
    matrix(f, 0.13, 0.16, 0.38, 0.58, L["tp"], L["fn"], L["fp"], L["tn"], fs=40)
    lines = [("accuracy", f"({L['tp']} + {L['tn']}) ÷ {L['n_test']} = {L['acc']:.3f}", "all right answers"),
             ("precision", f"{L['tp']} ÷ ({L['tp']} + {L['fp']}) = {L['prec']:.3f}", "when it says malignant, is it?"),
             ("recall", f"{L['tp']} ÷ ({L['tp']} + {L['fn']}) = {L['rec']:.3f}", "of the malignant, how many caught?"),
             ("F1", f"2PR ÷ (P + R) = {L['f1']:.3f}", "one number for P and R")]
    for i, (n_, form, plain) in enumerate(lines):
        y = 0.68 - i * 0.14
        f.text(0.57, y, n_, fontsize=20, fontweight="bold", color=S.RED if n_ == "recall" else S.NAVY)
        f.text(0.69, y, form, fontsize=17, color=S.NAVY, family="DejaVu Sans Mono")
        f.text(0.57, y - 0.045, plain, fontsize=15, color=S.GREY)
    save(f, "5-42-confusion-matrix.png")

    # --- accuracy trap
    T = L["trap"]
    f = fig(f"A lazy model that always says 'benign' scores {T['lazy_acc']:.0%} accuracy and catches nobody",
            f"imbalanced data (one class is rare): {T['n']} real test patients, {T['pos']} malignant (rows dropped to make 1 in 10)", 42)
    for j, (name, a_, r_, col) in enumerate([("lazy model: always 'benign'", T["lazy_acc"], T["lazy_rec"], S.RED),
                                             ("the 2-measurement screen", T["model_acc"], T["model_rec"], S.NAVY)]):
        a = f.add_axes((0.08 + j * 0.47, 0.16, 0.38, 0.55))
        bars = a.bar(["accuracy", "recall"], [a_, r_], color=[GREY_M, col], width=0.55)
        for b, v in zip(bars, [a_, r_]):
            a.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", fontsize=24, fontweight="bold", color=S.NAVY)
        a.set_ylim(0, 1.12); a.set_title(name, fontsize=19, color=col, loc="left"); a.tick_params(labelsize=17)
    f.text(0.08, 0.80, "Look at recall (malignant caught) whenever one class is rare.", fontsize=18, color=S.NAVY, fontweight="bold")
    save(f, "5-42-accuracy-trap.png")

    # --- threshold trade-off
    f = fig("Lower the threshold: catch more cancers, raise more false alarms",
            "decision threshold (score needed to say 'malignant'): the precision–recall trade-off", 42)
    a = f.add_axes((0.07, 0.24, 0.52, 0.52))
    bins = np.linspace(0, 1, 21)
    a.hist(sc[lab == 0], bins, color=GREY_M, label="truly benign (90)")
    a.hist(sc[lab == 1], bins, color=S.NAVY, alpha=0.85, label="truly malignant (53)")
    for t, ls in ((0.3, ":"), (0.5, "-"), (0.7, "--")):
        a.axvline(t, color=S.RED, lw=3, ls=ls); a.text(t, a.get_ylim()[1] * 0.97, f" {t}", color=S.RED, fontsize=17, fontweight="bold", va="top")
    a.set_xlabel("model score (chance of malignant)"); a.set_ylabel("patients"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=15, frameon=False)
    hdr = ["t", "caught", "false\nalarms", "precision", "recall"]
    for j, h in enumerate(hdr):
        f.text(0.61 + j * 0.08, 0.67, h, fontsize=15, va="bottom", color=S.NAVY, fontweight="bold", ha="center" if j else "left")
    for i, t in enumerate(("0.3", "0.5", "0.7")):
        d = L["thr"][t]; y = 0.60 - i * 0.10
        vals = [t, str(d["tp"]), str(d["fp"]), f"{d['prec']:.3f}", f"{d['rec']:.3f}"]
        for j, v in enumerate(vals):
            f.text(0.61 + j * 0.08, y, v, fontsize=19, color=S.RED if j == 0 else S.NAVY, ha="center" if j else "left",
                   fontweight="bold" if j in (0, 4) else "normal")
    f.text(0.62, 0.24, "Cancer screening: we prefer high recall.\nA false alarm costs one more test;\na miss can cost a life.", fontsize=17, color=S.NAVY)
    save(f, "5-42-threshold.png")

    # --- ROC curve
    bc = load_breast_cancer(); Xc, yc = bc.data, 1 - bc.target
    Xtr, Xte, ytr, yte = train_test_split(Xc, yc, test_size=0.25, stratify=yc, random_state=0)
    assert yte.tolist() == L["labels"]
    mf = make_pipeline(StandardScaler(), LogisticRegression()).fit(Xtr, ytr); sf = mf.predict_proba(Xte)[:, 1]
    assert round(roc_auc_score(yte, sf), 3) == L["auc_full"]
    fr, tr_, _ = roc_curve(yte, sf)
    f = fig(f"ROC curve: 2 measurements give AUC {L['auc']:.3f}; all 30 give {L['auc_full']:.3f}",
            "ROC (receiver operating characteristic): recall vs false-alarm rate at every threshold; AUC = area under it", 42)
    a = f.add_axes((0.30, 0.16, 0.42, 0.64))
    a.plot([0, 1], [0, 1], color=GREY_M, ls="--", lw=2, label="coin toss: AUC 0.5")
    a.plot(L["roc"]["fpr"], L["roc"]["tpr"], color=S.NAVY, lw=3.5, label=f"2 measurements: AUC {L['auc']:.3f}")
    a.plot(fr, tr_, color=S.NAVY_M, lw=2.5, ls="-.", label=f"30 measurements: AUC {L['auc_full']:.3f}")
    for t in ("0.3", "0.5", "0.7"):
        d = L["thr"][t]; a.scatter(d["fpr"], d["rec"], s=160, color=S.RED, zorder=4)
        a.annotate(f"t = {t}", (d["fpr"], d["rec"]), xytext=(12, -22), textcoords="offset points", fontsize=16, color=S.RED, fontweight="bold")
    a.set_xlabel("false-alarm rate = FP ÷ (FP + TN)"); a.set_ylabel("recall = TP ÷ (TP + FN)")
    a.set_xlim(0, 1); a.set_ylim(0, 1.02); a.set_aspect("equal"); a.legend(loc="lower right", fontsize=14, frameon=False)
    f.text(0.75, 0.55, "top-left corner\n= perfect", fontsize=17, color=S.NAVY, fontweight="bold")
    save(f, "5-42-roc.png")

    # --- AUC by hand on 8 patients
    E = L["eight"]; s8, y8 = E["scores"], E["labels"]
    f = fig(f"AUC by hand: {E['pairs_ok']} of 16 (malignant, benign) pairs are ranked right → AUC = {E['auc']:.3f}",
            "AUC = chance that a random malignant patient gets a higher score than a random benign one", 42)
    head(f, 0.05, 0.77, "8 real test patients, sorted by score (navy = malignant, grey = benign)", fs=18)
    for i, (v, l_) in enumerate(zip(s8, y8)):
        x = 0.08 + i * 0.11
        f.add_artist(Circle((x, 0.62), 0.035, transform=f.transFigure, fc=S.NAVY if l_ else GREY_M, ec="none"))
        f.text(x, 0.62, f"{v:.2f}", ha="center", va="center", fontsize=17, color="white", fontweight="bold")
        f.text(x, 0.55, "M" if l_ else "B", ha="center", fontsize=17, color=S.NAVY, fontweight="bold")
    P_ = [v for v, l_ in zip(s8, y8) if l_]; Q_ = [v for v, l_ in zip(s8, y8) if not l_]
    x0, y0 = 0.30, 0.10
    for j, q in enumerate(Q_):
        f.text(x0 + 0.06 + j * 0.07, y0 + 0.37, f"B {q:.2f}", ha="center", fontsize=15, color=S.GREY, fontweight="bold")
    for i, p_ in enumerate(P_):
        f.text(x0, y0 + 0.30 - i * 0.075, f"M {p_:.2f}", ha="right", va="center", fontsize=15, color=S.NAVY, fontweight="bold")
        for j, q in enumerate(Q_):
            ok = p_ > q
            f.text(x0 + 0.06 + j * 0.07, y0 + 0.30 - i * 0.075, "✓" if ok else "✗", ha="center", va="center", fontsize=24,
                   color=S.NAVY if ok else S.RED, fontweight="bold")
    f.text(0.66, 0.30, f"{E['pairs_ok']} ✓ out of 4 × 4 = 16\nAUC = {E['pairs_ok']} ÷ 16 = {E['auc']:.3f}", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.20, "✗ = a benign patient scored higher", fontsize=16, color=S.RED)
    save(f, "5-42-roc-hand.png")

    # --- picture of the interactive
    t = 0.5; d = L["thr"]["0.5"]
    f = fig("Try it: slide the threshold and watch the four boxes change",
            "file 5-42-threshold-interactive.html (opens in any browser, no internet); same 143 real test scores", 42)
    f.add_artist(Rectangle((0.04, 0.10), 0.92, 0.70, transform=f.transFigure, fc="none", ec=GREY_M, lw=2))
    f.text(0.06, 0.73, f"threshold t = {t:.2f}", fontsize=20, color=S.NAVY, fontweight="bold")
    f.add_artist(Rectangle((0.06, 0.665), 0.36, 0.012, transform=f.transFigure, fc=S.LIGHT, ec="none"))
    f.add_artist(Circle((0.06 + 0.36 * t, 0.671), 0.016, transform=f.transFigure, fc=S.RED, ec="none"))
    matrix(f, 0.14, 0.17, 0.28, 0.40, d["tp"], d["fn"], d["fp"], d["tn"], fs=30, words=False)
    for i, (k, v) in enumerate([("precision", d["prec"]), ("recall", d["rec"]), ("false-alarm rate", d["fpr"])]):
        f.text(0.46, 0.58 - i * 0.08, f"{k}: {v:.3f}", fontsize=19, color=S.NAVY, fontweight="bold")
    a = f.add_axes((0.76, 0.17, 0.18, 0.40))
    a.plot(L["roc"]["fpr"], L["roc"]["tpr"], color=S.NAVY, lw=3); a.scatter(d["fpr"], d["rec"], s=180, color=S.RED, zorder=4)
    a.set_xlabel("false-alarm rate", fontsize=15); a.set_ylabel("recall", fontsize=15); a.set_aspect("equal")
    a.set_title("ROC point", fontsize=16, color=S.NAVY)
    save(f, "5-42-threshold-interactive-preview.png")

# ============================== L43 cross-validation ==============================
L = N["L43"]
if want(43):
    K = L["k5"]
    # --- definition
    f = fig(f"Test on every part in turn: 5 scores, reported as {K['mean']:.3f} ± {K['std']:.3f}",
            "k-fold cross-validation: split into k parts (folds); each part is the test set once", 43)
    box(f, 0.03, 0.40, 0.17, 0.20, "input:\n569 patients\n(2-measurement\nscreen)", fc=S.LIGHT, tc=S.NAVY, fs=17)
    arrow(f, (0.21, 0.50), (0.26, 0.50))
    for i in range(5):
        y = 0.66 - i * 0.105
        for j in range(5):
            f.add_artist(Rectangle((0.27 + j * 0.075, y), 0.072, 0.075, transform=f.transFigure,
                                   fc=S.RED if i == j else S.NAVY_T, ec="white", lw=2))
        f.text(0.27 + 5 * 0.075 + 0.015, y + 0.037, f"run {i + 1}: {K['scores'][i]:.3f}", va="center", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.27, 0.775, "red = test part, light = train parts", fontsize=16, color=S.GREY)
    arrow(f, (0.80, 0.50), (0.84, 0.50))
    box(f, 0.845, 0.38, 0.135, 0.24, f"output:\n{K['mean']:.3f}\n± {K['std']:.3f}", fc=S.NAVY, fs=21)
    f.text(0.03, 0.10, f"Each part holds {K['fold_sizes'][0]} or {K['fold_sizes'][-1]} patients. Mean = average of the 5; ± = their spread (standard deviation).",
           fontsize=16, color=S.NAVY)
    save(f, "5-43-definition.png")

    # --- one split is luck
    sp = L["splits"]; v = np.array(sp["acc"])
    f = fig(f"One train/test split is luck: the same model scored {sp['min']:.3f} to {sp['max']:.3f}",
            "50 different random 75/25 splits of the same 569 real patients, same model each time", 43)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    vals, cnts = np.unique(v, return_counts=True)
    for val, c in zip(vals, cnts):
        for k in range(c):
            a.scatter(val, k + 1, s=260, color=S.RED if val in (sp["min"], sp["max"]) else S.NAVY, zorder=3)
    a.set_xlabel("test accuracy on one split"); a.set_ylabel("how many splits"); a.set_ylim(0, max(cnts) + 1.5)
    a.annotate(f"unlucky: {sp['min']:.3f}", (sp["min"], 1), xytext=(0, 30), textcoords="offset points", ha="center", fontsize=18, color=S.RED, fontweight="bold")
    a.annotate(f"lucky: {sp['max']:.3f}", (sp["max"], 1), xytext=(0, 30), textcoords="offset points", ha="center", fontsize=18, color=S.RED, fontweight="bold")
    save(f, "5-43-one-split-luck.png")

    # --- iris failure: sorted data, plain k-fold
    f = fig("Iris is stored sorted by flower: plain 3-fold tests on a flower it never saw → 0.0",
            "stratified k-fold (every fold keeps the class mix) fixes it: 0.96 in every fold", 43)
    cols3 = [S.NAVY, GREY_M, S.RED_M]; names = ["setosa", "versicolor", "virginica"]
    head(f, 0.05, 0.76, "Plain KFold(3), no shuffle", color=S.RED)
    for i in range(3):
        y = 0.62 - i * 0.13
        for j in range(3):
            f.add_artist(Rectangle((0.05 + j * 0.075, y), 0.073, 0.09, transform=f.transFigure, fc=cols3[j], ec=S.RED if i == j else "white",
                                   lw=6 if i == j else 1))
        f.text(0.29, y + 0.045, f"test = {names[i]} only → {L['iris_plain'][i]:.2f}", va="center", fontsize=17, color=S.RED, fontweight="bold")
    head(f, 0.60, 0.76, "StratifiedKFold(3, shuffle=True)")
    for i in range(3):
        y = 0.62 - i * 0.13; c = L["iris_strat_counts"][i]; x = 0.60
        for j in range(3):
            w = 0.26 * c[j] / 50
            f.add_artist(Rectangle((x, y), w, 0.09, transform=f.transFigure, fc=cols3[j], ec="white", lw=1)); x += w
        f.text(0.885, y + 0.045, f"{L['iris_strat'][i]:.2f}", va="center", fontsize=19, color=S.NAVY, fontweight="bold")
        f.text(0.60, y - 0.03, f"test part: {c[0]} + {c[1]} + {c[2]} flowers", fontsize=14, color=S.GREY)
    for j in range(3):
        f.add_artist(Rectangle((0.05 + j * 0.20, 0.14), 0.03, 0.04, transform=f.transFigure, fc=cols3[j], ec="none"))
        f.text(0.09 + j * 0.20, 0.16, names[j], va="center", fontsize=16, color=S.NAVY)
    save(f, "5-43-iris-failure.png")

    # --- nested CV
    Nn = L["nested"]
    f = fig(f"Tune inside, judge outside: nested CV says {Nn['nested_mean']:.3f}, not the hopeful {Nn['non_nested_best']:.3f}",
            "nested cross-validation: inner loop picks the setting, outer loop gives an honest score", 43)
    box(f, 0.04, 0.30, 0.42, 0.42, "", fc=S.LIGHT, tc=S.NAVY)
    head(f, 0.06, 0.66, "OUTER loop: 5 folds (judge)", color=S.NAVY)
    box(f, 0.07, 0.34, 0.36, 0.26, "INNER loop on the train part:\n5-fold CV for each of\n4 × 4 = 16 (C, γ) settings\n→ best setting", fc=S.NAVY, fs=17)
    arrow(f, (0.47, 0.51), (0.57, 0.51))
    f.text(0.52, 0.535, "score each\nouter test part", fontsize=14, color=S.NAVY, ha="center")
    f.text(0.59, 0.62, "5 honest scores:", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.59, 0.54, "  ".join(f"{v:.3f}" for v in Nn["nested_scores"]), fontsize=17, color=S.NAVY)
    f.text(0.59, 0.44, f"nested: {Nn['nested_mean']:.3f} ± {Nn['nested_std']:.3f}", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.59, 0.36, f"plain best-of-grid: {Nn['non_nested_best']:.3f} (too hopeful)", fontsize=18, color=S.RED, fontweight="bold")
    f.text(0.04, 0.17, f"Cost: 5 × (16 × 5 + 1) = {Nn['fits']} model fits. SVM on all 30 measurements, Breast Cancer Wisconsin.",
           fontsize=17, color=S.NAVY)
    save(f, "5-43-nested.png")

# ============================== L44 tuning ==============================
L = N["L44"]
if want(44):
    G = L["grid"]
    f = fig(f"Turn the knobs, score each setting with CV, keep the best: C = {G['best']['C']}, γ = {G['best']['gamma']}",
            "hyperparameter tuning: hyperparameter = a setting we choose before training (not learned from data)", 44)
    box(f, 0.03, 0.36, 0.22, 0.30, "input:\nSVM with 2 knobs\nC (how strict)\nγ (how far one\npoint reaches)", fc=S.LIGHT, tc=S.NAVY, fs=17)
    arrow(f, (0.26, 0.51), (0.32, 0.51))
    box(f, 0.33, 0.39, 0.25, 0.24, "try settings;\nscore each with\n5-fold CV on\n426 patients", fc=S.NAVY, fs=18)
    arrow(f, (0.59, 0.51), (0.65, 0.51))
    box(f, 0.66, 0.36, 0.30, 0.30, f"output:\nbest C = {G['best']['C']}, γ = {G['best']['gamma']}\nCV accuracy {G['best_score']:.3f}\nfinal test {G['test']:.3f}",
        fc=S.PINK if hasattr(S, "PINK") else "#FBE3E4", tc=S.NAVY, fs=18)
    f.text(0.03, 0.14, "Real data: Breast Cancer Wisconsin, all 30 measurements; 143 patients kept aside for the final test.", fontsize=16, color=S.NAVY)
    save(f, "5-44-definition.png")

    # --- grid heatmap
    H_ = np.array(G["heat"])
    f = fig(f"Grid search: 16 settings × 5 folds = {G['fits']} fits; best is C = {G['best']['C']}, γ = {G['best']['gamma']} ({G['best_score']:.3f})",
            "GridSearchCV tries every combination; γ = 1 is so local that the SVM just says 'benign' for everyone (0.627)", 44)
    a = f.add_axes((0.25, 0.16, 0.50, 0.64))
    a.imshow(H_, cmap="Blues", vmin=0.6, vmax=1.0, aspect="auto")
    for i in range(4):
        for j in range(4):
            v = H_[i, j]; best = (G["C"][i] == G["best"]["C"] and G["gamma"][j] == G["best"]["gamma"])
            a.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=22, fontweight="bold",
                   color=S.RED if v < 0.65 else ("white" if v > 0.85 else S.NAVY))
            if best: a.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=S.RED, lw=5))
    a.set_xticks(range(4)); a.set_xticklabels([str(g) for g in G["gamma"]]); a.set_yticks(range(4)); a.set_yticklabels([str(c) for c in G["C"]])
    a.set_xlabel("γ (gamma)"); a.set_ylabel("C"); a.spines[:].set_visible(False)
    save(f, "5-44-grid-heatmap.png")

    # --- three searches
    R_, O_ = L["random"], L["optuna"]
    f = fig(f"Same 16 tries: random wastes {L['waste']['random_last6']} of its last 6; Optuna wastes {L['waste']['optuna_last6']}",
            "random search vs Bayesian optimisation (Optuna, TPE): Optuna learns from earlier tries where to look next", 44)
    gx = [c for c in G["C"] for _ in G["gamma"]]; gy = [g for _ in G["C"] for g in G["gamma"]]
    gs = [v for row in G["heat"] for v in row]
    panels = [("Grid: fixed 4 × 4", gx, gy, gs, None), ("Random: 16 random tries", R_["C"], R_["gamma"], R_["score"], 10),
              ("Optuna: 10 random + 6 chosen", O_["C"], O_["gamma"], O_["score"], 10)]
    for j, (t_, cx, gy_, scs, cut) in enumerate(panels):
        a = f.add_axes((0.07 + j * 0.32, 0.25, 0.25, 0.46))
        for k, (c, g, s_) in enumerate(zip(cx, gy_, scs)):
            late = cut is not None and k >= cut
            a.scatter(c, g, s=260 if late else 150, marker="D" if late else "o", color=S.RED if s_ < 0.7 else S.NAVY,
                      edgecolor="black" if late else "none", zorder=3)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.005, 2000); a.set_ylim(5e-5, 20)
        a.set_xlabel("C"); a.set_ylabel("γ" if j == 0 else ""); a.set_title(t_, fontsize=16, color=S.NAVY, loc="left")
    f.text(0.07, 0.075, "navy = good setting (CV ≥ 0.70)    red = wasted (0.627, says 'benign' for all)    ◆ = tries 11–16",
           fontsize=16, color=S.NAVY)
    save(f, "5-44-three-searches.png")

# ============================== L45 model selection ==============================
L = N["L45"]
if want(45):
    lc, nbv, tr = L["lc"], L["lc_nb"], L["lc_tree"]
    f = fig(f"Three candidates on the digits: the SVM wins with {lc['val'][-1]:.3f} and a small gap",
            "model selection: pick one model using evidence (curves and tests), not one lucky number", 45)
    box(f, 0.03, 0.30, 0.25, 0.40, "input: 3 trained\ncandidates\n\nSVM\nNaive Bayes\ndecision tree", fc=S.LIGHT, tc=S.NAVY, fs=18)
    arrow(f, (0.29, 0.50), (0.35, 0.50))
    box(f, 0.36, 0.38, 0.22, 0.24, "compare:\nlearning curves\n+ a fair test", fc=S.NAVY, fs=18)
    arrow(f, (0.59, 0.50), (0.65, 0.50))
    vals = [("SVM", lc), ("Naive Bayes", nbv), ("decision tree", tr)]
    head(f, 0.66, 0.70, "output: choose the SVM")
    for i, (n_, d) in enumerate(vals):
        f.text(0.66, 0.60 - i * 0.08, f"{n_}: validation {d['val'][-1]:.3f}", fontsize=19, color=S.NAVY if i == 0 else S.GREY, fontweight="bold")
    f.text(0.03, 0.12, "Real data: scikit-learn digits (1,797 images), 5-fold CV at each training size.", fontsize=16, color=S.NAVY)
    save(f, "5-45-definition.png")

    f = fig("Learning curves: big gap = memorising; both low = too simple; close and high = good",
            "learning curve: training and validation accuracy as the training set grows (real digits, 5-fold CV)", 45)
    for j, (n_, d, verdict) in enumerate([("SVM (RBF)", lc, "good: high and close"), ("Naive Bayes", nbv, "too simple: both stop near 0.85"),
                                          ("decision tree (no limit)", tr, "memorising: train 1.0, val lower")]):
        a = f.add_axes((0.07 + j * 0.32, 0.27, 0.26, 0.46))
        a.plot(d["sizes"], d["train"], "-o", color=S.GREY, lw=2.5, label="training")
        a.plot(d["sizes"], d["val"], "-o", color=S.NAVY if j == 0 else S.RED, lw=3, label="validation")
        a.set_ylim(0.55, 1.02); a.set_xlabel("training images"); a.set_ylabel("accuracy" if j == 0 else "")
        a.set_title(n_, fontsize=18, color=S.NAVY, loc="left")
        if j == 0: a.legend(loc="lower right", fontsize=15, frameon=False)
        f.text(0.07 + j * 0.32, 0.09, verdict, fontsize=17, color=S.NAVY if j == 0 else S.RED, fontweight="bold")
    save(f, "5-45-learning-curves.png")

    V = L["vc"]
    f = fig(f"Validation curve: tree depth {V['best_depth']} is best; deeper trees only memorise",
            "validation curve: score vs ONE hyperparameter (max_depth); Breast Cancer Wisconsin, 5-fold CV", 45)
    a = f.add_axes((0.08, 0.16, 0.86, 0.60))
    a.plot(V["depth"], V["train"], "-o", color=S.GREY, lw=3, label="training")
    a.plot(V["depth"], V["val"], "-o", color=S.NAVY, lw=3.5, label="validation")
    bi = V["depth"].index(V["best_depth"])
    a.scatter(V["best_depth"], V["val"][bi], s=400, color=S.RED, zorder=4)
    a.annotate(f"best: depth {V['best_depth']}, {V['val'][bi]:.3f}", (V["best_depth"], V["val"][bi]), xytext=(20, -50), textcoords="offset points",
               fontsize=18, color=S.RED, fontweight="bold")
    a.text(9, 0.985, "train = 1.000: memorising", fontsize=17, color=S.GREY, ha="center")
    a.set_xticks(V["depth"]); a.set_xlabel("max_depth of the tree"); a.set_ylabel("accuracy"); a.set_ylim(0.88, 1.01)
    a.legend(loc="lower right", fontsize=16, frameon=False)
    save(f, "5-45-validation-curve.png")

    T = L["ttest"]
    f = fig(f"Same 5 folds, A wins every time: mean gap {T['dmean']:.3f}, t = {T['t']:.2f} > {T['tcrit']:.2f}, p = {T['p']:.3f}",
            "paired t-test: compare two models on the SAME folds; A = logistic regression, B = decision tree (depth 3)", 45)
    a = f.add_axes((0.07, 0.17, 0.45, 0.58))
    fo = np.arange(1, 6)
    for k in range(5): a.plot([k + 1, k + 1], [T["B"][k], T["A"][k]], color=GREY_M, lw=3)
    a.scatter(fo, T["A"], s=220, color=S.NAVY, zorder=3, label="A: logistic regression")
    a.scatter(fo, T["B"], s=220, color=S.RED, zorder=3, label="B: tree, depth 3")
    a.set_xticks(fo); a.set_xlabel("fold"); a.set_ylabel("accuracy"); a.set_ylim(0.88, 1.02); a.legend(loc="lower right", fontsize=15, frameon=False)
    rows = [("gaps d", "  ".join(f"{v:.3f}" for v in T["d"])), ("mean of d", f"{T['dmean']:.4f}"), ("spread of d (s)", f"{T['dsd']:.4f}"),
            ("t = mean ÷ (s ÷ √5)", f"{T['t']:.2f}"), ("5% line (4 df)", f"{T['tcrit']:.2f}")]
    for i, (k, v) in enumerate(rows):
        f.text(0.57, 0.68 - i * 0.09, k, fontsize=17, color=S.GREY)
        f.text(0.57, 0.64 - i * 0.09, v, fontsize=19, color=S.RED if i == 3 else S.NAVY, fontweight="bold")
    save(f, "5-45-paired-t.png")

    M = L["mcnemar"]
    f = fig(f"McNemar: only {M['only_a'] + M['only_b']} patients split the two models; too few to prove a winner (p = {M['p']:.3f})",
            f"McNemar's test: count where exactly one model is right; same {M['n']} test patients, A = logistic regression, B = tree", 45)
    cells = [(M["both"], "both right", S.NAVY_T, S.NAVY), (M["only_a"], "only A right", S.NAVY, "white"),
             (M["only_b"], "only B right", S.RED, "white"), (M["none"], "both wrong", S.NAVY_T, S.NAVY)]
    for k, (v, t_, fc, tc) in enumerate(cells):
        x = 0.10 + (k % 2) * 0.17; y = 0.45 - (k // 2) * 0.25
        f.add_artist(Rectangle((x, y), 0.165, 0.23, transform=f.transFigure, fc=fc, ec="white", lw=4))
        f.text(x + 0.082, y + 0.135, str(v), ha="center", fontsize=40, fontweight="bold", color=tc, va="center")
        f.text(x + 0.082, y + 0.04, t_, ha="center", fontsize=16, color=tc)
    f.text(0.10, 0.72, f"A right {M['acc_a']:.3f}    B right {M['acc_b']:.3f}", fontsize=18, color=S.NAVY, fontweight="bold")
    b_, c_ = M["only_a"], M["only_b"]
    rows = [f"χ² = (|b − c| − 1)² ÷ (b + c)", f"   = (|{b_} − {c_}| − 1)² ÷ ({b_} + {c_})", f"   = {M['chi2']:.2f}",
            f"5% line: {M['crit']:.2f}   →  {M['chi2']:.2f} < {M['crit']:.2f}", f"p = {M['p']:.3f}: no proven difference"]
    for i, r in enumerate(rows):
        f.text(0.50, 0.66 - i * 0.09, r, fontsize=19, color=S.RED if i == 4 else S.NAVY, fontweight="bold" if i >= 3 else "normal",
               family="DejaVu Sans" if i else "DejaVu Sans")
    f.text(0.50, 0.13, "b = only A right, c = only B right.\nThe 136 patients where both agree tell us nothing.", fontsize=16, color=S.GREY)
    save(f, "5-45-mcnemar.png")

# ============================== L46 pipeline + wrap-up ==============================
L = N["L46"]
if want(46):
    E = L["e2e"]
    f = fig("One object does every step in order: scale, then SVM",
            "scikit-learn Pipeline: a chain of steps that is fitted and used as one model", 46)
    box(f, 0.03, 0.36, 0.20, 0.30, "input:\none patient's\n30 raw\nmeasurements", fc=S.LIGHT, tc=S.NAVY, fs=18)
    arrow(f, (0.24, 0.51), (0.29, 0.51))
    f.add_artist(FancyBboxPatch((0.30, 0.30), 0.40, 0.42, boxstyle="round,pad=0,rounding_size=0.015", transform=f.transFigure,
                                fc="none", ec=S.NAVY, lw=3, ls="--"))
    f.text(0.50, 0.68, "Pipeline", ha="center", fontsize=20, color=S.NAVY, fontweight="bold")
    box(f, 0.32, 0.38, 0.15, 0.22, "step 1\nscale\n(StandardScaler)", fc=S.NAVY, fs=15)
    arrow(f, (0.475, 0.49), (0.525, 0.49), lw=3)
    box(f, 0.53, 0.38, 0.15, 0.22, "step 2\nclassify\n(SVM)", fc=S.NAVY, fs=15)
    arrow(f, (0.71, 0.51), (0.76, 0.51))
    box(f, 0.77, 0.36, 0.20, 0.30, f"output:\n'malignant' or\n'benign'\n(test {E['test']:.3f})", fc="#FBE3E4", tc=S.NAVY, fs=18)
    f.text(0.03, 0.14, f"Real data: Breast Cancer Wisconsin; trained on {E['n_train']} patients, tested once on {E['n_test']}.", fontsize=16, color=S.NAVY)
    save(f, "5-46-definition.png")

    f = fig("fit learns every step from training rows; predict reuses what was learned",
            "fit: scaler.fit_transform → svm.fit      predict: scaler.transform → svm.predict", 46)
    for r, (lab_, steps, col) in enumerate([("pipe.fit(X_train, y_train)", ["learn mean and spread\nof each column", "scale the\ntraining rows", "train the SVM"], S.NAVY),
                                            ("pipe.predict(X_new)", ["reuse the SAME\nmean and spread", "scale the\nnew row", "SVM gives\nthe answer"], S.NAVY_M)]):
        y = 0.55 - r * 0.30
        f.text(0.04, y + 0.17, lab_, fontsize=19, color=S.RED if r == 0 else S.NAVY, fontweight="bold", family="DejaVu Sans Mono")
        for k, st in enumerate(steps):
            box(f, 0.04 + k * 0.32, y, 0.26, 0.14, st, fc=col, fs=17)
            if k < 2: arrow(f, (0.305 + k * 0.32, y + 0.07), (0.355 + k * 0.32, y + 0.07), lw=3)
    f.text(0.04, 0.10, "Inside cross-validation the whole chain is refitted on each training part, so the test part never leaks in.",
           fontsize=17, color=S.NAVY)
    save(f, "5-46-pipeline-flow.png")

    K_ = L["leak"]
    f = fig(f"Random numbers: a leaky workflow claims {K_['leak']:.2f}; the honest one says {K_['safe']:.2f}",
            f"data leakage (test rows sneak into training): pick the {K_['k']} 'best' of {K_['cols']:,} random columns using ALL {K_['rows']} rows, then CV", 46)
    a = f.add_axes((0.10, 0.16, 0.50, 0.60))
    b = a.bar(["select, then CV\n(leaky)", "select inside the\npipeline (honest)"], [K_["leak"], K_["safe"]], color=[S.RED, S.NAVY], width=0.55)
    for bb, v in zip(b, [K_["leak"], K_["safe"]]):
        a.text(bb.get_x() + bb.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=26, fontweight="bold", color=S.NAVY)
    a.axhline(0.5, color=S.GREY, ls="--", lw=2); a.text(1.45, 0.51, "coin toss", fontsize=16, color=S.GREY)
    a.set_ylim(0, 1); a.set_ylabel("cross-validated accuracy"); a.tick_params(axis="x", labelsize=17)
    f.text(0.65, 0.60, "The numbers are random:\nno real pattern exists.\nAny score above 0.5\nis a lie from leakage.", fontsize=20, color=S.NAVY, fontweight="bold")
    save(f, "5-46-leakage.png")

    f = fig("The whole course on one page: data → learn → predict or group → check → scale",
            "Machine Learning (PEC-CS701E): 5 units, 46 lectures", 46)
    units = [("Unit 1", "What is ML", "types, train/test,\noverfitting, bias"),
             ("Unit 2", "Learn with labels", "regression, logistic,\ntree, KNN, SVM, Bayes"),
             ("Unit 3", "Groups & teams", "K-Means, PCA,\nbagging, boosting"),
             ("Unit 4", "Theory & deep", "PAC, VC, ARIMA,\nneural networks"),
             ("Unit 5", "Check & scale", "metrics, CV, tuning,\nonline, distributed")]
    for k, (u, t_, d) in enumerate(units):
        x = 0.03 + k * 0.195
        box(f, x, 0.48, 0.17, 0.22, f"{u}\n{t_}", fc=S.RED if k == 4 else S.NAVY, fs=18)
        f.text(x + 0.085, 0.40, d, ha="center", va="top", fontsize=16, color=S.NAVY, linespacing=1.3)
        if k < 4: arrow(f, (x + 0.172, 0.59), (x + 0.193, 0.59), lw=3)
    chain = ["data", "learn a model", "predict / group", "check", "scale"]
    for k, c in enumerate(chain):
        x = 0.115 + k * 0.195
        f.text(x, 0.16, c, ha="center", fontsize=19, color=S.RED if k >= 3 else S.NAVY, fontweight="bold")
        if k < 4: f.text(x + 0.0975, 0.16, "→", ha="center", fontsize=22, color=S.GREY)
    f.text(0.03, 0.22, "the same chain, from Lecture 1:", fontsize=16, color=S.GREY)
    save(f, "5-46-course-map.png")

    f = fig("A real project, start to finish: every step has a lecture behind it",
            "the end-to-end machine learning workflow, with the lecture numbers to revise", 46)
    steps = [("question", "L1–L4"), ("data,\nsplit", "L5, L8"), ("pipeline", "L46"), ("tune with\nCV", "L43–L44"),
             ("choose", "L45"), ("test once\n(metrics)", "L42"), ("deploy,\nwatch drift", "L40–L41")]
    for k, (st, lec) in enumerate(steps):
        x = 0.03 + k * 0.137
        box(f, x, 0.42, 0.12, 0.20, st, fc=S.RED if k == 5 else S.NAVY, fs=17)
        f.text(x + 0.06, 0.35, lec, ha="center", fontsize=17, color=S.NAVY, fontweight="bold")
        if k < 6: arrow(f, (x + 0.122, 0.52), (x + 0.135, 0.52), lw=2.5)
    f.text(0.03, 0.18, "Rule: the test set is opened ONCE, at the end. Everything before it uses only the training part.",
           fontsize=18, color=S.RED, fontweight="bold")
    save(f, "5-46-project-steps.png")
