"""make_figs_v2.py — v2 pictures for Unit 5 (Lectures 40-46), same style as make_figs.py (1920x1080, SKF colours).
L40 recall of the 3 gradient-descent types; L42 confusion-matrix pictures and loss vs error; L43-L45 "It fails here →
use this instead"; L46 which-model map and two one-page recaps (loss/error/metric, bias-variance).
Numbers: u5_numbers.json, v2_numbers.json, Unit 3 v2_numbers.json, Unit 2 numbers_b.json (Lecture 20's experiments).
Run: python3 v2_numbers.py && python3 make_figs_v2.py [40 42 ...]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "shared"))
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from sklearn.datasets import load_diabetes

S.setup()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
N = json.load(open(os.path.join(HERE, "u5_numbers.json")))
V = json.load(open(os.path.join(HERE, "v2_numbers.json")))
GREY_M = "#9CA3AF"; MONO = "DejaVu Sans Mono"
ONLY = sys.argv[1:]
def want(lec): return not ONLY or str(lec) in ONLY
def fig(title, sub, lec):
    assert len(title) <= 84 and len(sub) <= 124, (len(title), len(sub), title)
    f = plt.figure(figsize=S.FIGSIZE); S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 5 · Lecture {lec} · SKF"); return f
def save(f, name): S.save(f, os.path.join(OUT, name)); print("wrote", name)
def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=18, ec=None, bold=True, lw=2):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure, fc=fc, ec=ec or fc, lw=lw))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.2)
def arrow(f, p1, p2, color=S.NAVY, lw=3):
    f.add_artist(FancyArrowPatch(p1, p2, transform=f.transFigure, arrowstyle="-|>", mutation_scale=26, lw=lw, color=color))
def strip(f, text, y=0.065):
    assert len(text) <= 92, (len(text), text)
    f.add_artist(FancyBboxPatch((0.03, y), 0.94, 0.072, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure, fc=S.LIGHT, ec="none"))
    f.text(0.045, y + 0.036, text, fontsize=18, color=S.NAVY, va="center", fontweight="bold")
def tag(f, x, y, text, bad, w=0.42):
    f.add_artist(FancyBboxPatch((x, y), w, 0.06, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure, fc=S.RED if bad else S.NAVY, ec="none"))
    f.text(x + 0.015, y + 0.03, text, color="white", fontsize=19, fontweight="bold", va="center")
def matrix(f, x, y, w, h, tp, fn, fp, tn, fs=34, words=None, hl=None, labels=True, wfs=15, short=False):
    """2x2 confusion matrix (rows = truth: malignant, benign; columns = model says). hl: 'col' or 'row' outlines what we divide by."""
    cw, ch = w / 2, h / 2
    words = words or ["caught\n(TP)", "missed\n(FN)", "false alarm\n(FP)", "rightly cleared\n(TN)"]
    cells = [(0, 0, tp, words[0], True), (0, 1, fn, words[1], False), (1, 0, fp, words[2], False), (1, 1, tn, words[3], True)]
    for r, c, v, word, ok in cells:
        cx, cy = x + c * cw, y + (1 - r) * ch
        dim = hl is not None and not ((hl == "col" and c == 0) or (hl == "row" and r == 0))
        fc = (S.NAVY if ok else S.RED_T) if not dim else S.LIGHT
        tc = ("white" if ok else S.RED) if not dim else GREY_M
        f.add_artist(Rectangle((cx, cy), cw, ch, transform=f.transFigure, fc=fc, ec="white", lw=4))
        f.text(cx + cw / 2, cy + ch * (0.64 if word else 0.5), str(v), ha="center", va="center", fontsize=fs, fontweight="bold", color=tc)
        if word: f.text(cx + cw / 2, cy + ch * 0.26, word, ha="center", va="center", fontsize=wfs, color=tc, linespacing=1.15)
    if hl == "col": f.add_artist(Rectangle((x, y), cw, h, transform=f.transFigure, fc="none", ec=S.RED, lw=5))
    if hl == "row": f.add_artist(Rectangle((x, y + ch), w, ch, transform=f.transFigure, fc="none", ec=S.RED, lw=5))
    if labels and short:
        for t_, xx, yy, ha in [("says M", x + cw / 2, y + h + 0.012, "center"), ("says B", x + 1.5 * cw, y + h + 0.012, "center")]:
            f.text(xx, yy, t_, ha=ha, fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(x - 0.008, y + 1.5 * ch, "truly M", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(x - 0.008, y + 0.5 * ch, "truly B", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")
    elif labels:
        f.text(x + cw / 2, y + h + 0.012, "says malignant", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(x + 1.5 * cw, y + h + 0.012, "says benign", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(x - 0.01, y + 1.5 * ch, "truly\nmalignant", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(x - 0.01, y + 0.5 * ch, "truly\nbenign", ha="right", va="center", fontsize=16, color=S.NAVY, fontweight="bold")

# ============================== L40: recall the three kinds of gradient descent ==============================
if want(40):
    L = N["L40"]
    dia = load_diabetes(); x = dia.data[:, 2]; yv = dia.target
    x = (x - x.mean()) / x.std(); yv = (yv - yv.mean()) / yv.std()
    W, B = np.meshgrid(np.linspace(-1.2, 1.2, 200), np.linspace(-0.6, 1.7, 200))
    Z = np.mean((W[..., None] * x + B[..., None] - yv) ** 2, axis=-1) / 2
    f = fig("Recall Lecture 37: all rows, some rows or one row per step",
            "batch · mini-batch · stochastic gradient descent (SGD) · real diabetes data, 442 patients · watch Lecture 37's video", 40)
    info = [("batch", "Batch: 442 rows / step", S.NAVY), ("mini", "Mini-batch: 32 rows / step", S.NAVY_M), ("sgd", "SGD: 1 row / step", S.RED)]
    for j, (k, ttl, col) in enumerate(info):
        a = f.add_axes((0.07 + j * 0.31, 0.36, 0.25, 0.40))
        a.contour(W, B, Z, levels=12, colors=GREY_M, linewidths=1)
        P = np.array(L["paths"][k]); a.plot(P[:, 0], P[:, 1], "-o", color=col, lw=2.5, ms=5)
        a.scatter(*L["opt"], marker="*", s=500, color=S.NAVY, zorder=4, edgecolor="white")
        a.set_xlim(-1.2, 1.2); a.set_ylim(-0.6, 1.7); a.set_xlabel("w (slope)"); a.set_ylabel("b (intercept)" if j == 0 else "")
        a.set_title(ttl, fontsize=17, color=col, loc="left")
    f.text(0.05, 0.185, "Online learning is the right-hand picture, live:", fontsize=19, color=S.NAVY, fontweight="bold")
    steps = ["a new row arrives", "one SGD step", "throw the row away", "wait for the next"]
    for i, s_ in enumerate(steps):
        box(f, 0.05 + i * 0.235, 0.075, 0.19, 0.08, s_, fc=S.RED if i == 1 else S.NAVY, fs=17)
        if i < 3: arrow(f, (0.243 + i * 0.235, 0.115), (0.283 + i * 0.235, 0.115))
    save(f, "5-40-gd-recall.png")

# ============================== L42: confusion matrix visuals, loss vs error ==============================
if want(42):
    L = N["L42"]; W2 = V["L42"]
    # --- big 2x2 with plain names and a local metaphor (a rapid Covid test)
    f = fig("Four boxes, four plain names: caught, missed, false alarm, rightly cleared",
            f"confusion matrix · real Breast Cancer Wisconsin test set: {L['n_test']} patients, 2-measurement screen, threshold 0.5", 42)
    words = [f"CAUGHT\nsick, test says sick\n(TP, true positive)", f"MISSED\nsick, test says fine\n(FN, false negative)",
             f"FALSE ALARM\nhealthy, test says sick\n(FP, false positive)", f"RIGHTLY CLEARED\nhealthy, test says fine\n(TN, true negative)"]
    matrix(f, 0.12, 0.12, 0.44, 0.66, L["tp"], L["fn"], L["fp"], L["tn"], fs=46, words=words, wfs=16)
    f.text(0.62, 0.75, "Think of a rapid Covid test", fontsize=21, color=S.NAVY, fontweight="bold")
    lines = [("caught", "goes for treatment: good", S.NAVY), ("missed", "goes home and spreads it: the costly mistake", S.RED),
             ("false alarm", "needless worry and a second test", S.RED), ("rightly cleared", "goes to college: good", S.NAVY)]
    for i, (a_, b_, c_) in enumerate(lines):
        yy = 0.67 - i * 0.115
        f.text(0.62, yy, a_, fontsize=19, color=c_, fontweight="bold"); f.text(0.62, yy - 0.045, b_, fontsize=16, color=S.NAVY)
    f.text(0.62, 0.14, "Navy = right answer.  Red = a mistake.\nRows: the truth.  Columns: what the test said.", fontsize=16, color=S.GREY, linespacing=1.4)
    save(f, "5-42-cm-plain-names.png")

    # --- precision divides by a COLUMN, recall divides by a ROW
    f = fig("Precision divides by a column; recall divides by a row",
            "precision = TP ÷ (TP + FP): all 'says malignant'  ·  recall = TP ÷ (TP + FN): all 'truly malignant'", 42)
    for j, (hl, name, form, q, val) in enumerate([("col", "precision", f"{L['tp']} ÷ ({L['tp']} + {L['fp']}) = {L['prec']:.3f}", "When the test says 'malignant',\nhow often is it right?", L["prec"]),
                                                  ("row", "recall", f"{L['tp']} ÷ ({L['tp']} + {L['fn']}) = {L['rec']:.3f}", "Of the truly malignant,\nhow many did it catch?", L["rec"])]):
        x0 = 0.12 + j * 0.47
        matrix(f, x0, 0.28, 0.30, 0.40, L["tp"], L["fn"], L["fp"], L["tn"], fs=36, hl=hl, words=["caught", "missed", "false alarm", "cleared"])
        f.text(x0 + 0.15, 0.22, name, ha="center", fontsize=24, fontweight="bold", color=S.RED)
        f.text(x0 + 0.15, 0.165, form, ha="center", fontsize=19, color=S.NAVY, family=MONO)
        f.text(x0 + 0.15, 0.76, q, ha="center", fontsize=17, color=S.NAVY, linespacing=1.3)
    f.text(0.5, 0.085, "Red box = what we divide by. Grey cells are not used.", ha="center", fontsize=17, color=S.GREY)
    save(f, "5-42-precision-recall-divide.png")

    # --- three thresholds, three matrices
    T = L["thr"]
    f = fig("Move the threshold and the four boxes move: more caught, more false alarms",
            "decision threshold t: score ≥ t → 'malignant'  ·  same 143 patients, same model  ·  M = malignant, B = benign", 42)
    for j, t in enumerate(["0.3", "0.5", "0.7"]):
        d = T[t]; x0 = 0.11 + j * 0.31; err = W2["thr"][t]["error"]
        f.text(x0 + 0.12, 0.79, f"t = {t}", ha="center", fontsize=24, fontweight="bold", color=S.RED if t == "0.5" else S.NAVY)
        matrix(f, x0, 0.36, 0.24, 0.36, d["tp"], d["fn"], d["fp"], d["tn"], fs=32, words=["caught", "missed", "alarm", "cleared"], short=True)
        f.text(x0 + 0.12, 0.28, f"recall {d['rec']:.3f}", ha="center", fontsize=19, color=S.NAVY, fontweight="bold")
        f.text(x0 + 0.12, 0.23, f"precision {d['prec']:.3f}", ha="center", fontsize=19, color=S.NAVY)
        f.text(x0 + 0.12, 0.18, f"error {err:.3f}", ha="center", fontsize=19, color=S.GREY)
    strip(f, "Low t: catch more cancers, more false alarms. High t: fewer alarms, more missed.")
    save(f, "5-42-three-thresholds.png")

    # --- loss vs error: three real malignant patients
    f = fig("The model trains on a loss; we report errors and metrics",
            f"log loss (smooth, punishes confident mistakes) vs 0-1 error (right or wrong)  ·  three real malignant test patients", 42)
    hdr = ["patient", "model's chance\nof malignant", "it says", "error\n(0 = right)", "log loss\n−log(chance)"]
    xs = [0.05, 0.17, 0.35, 0.49, 0.62]
    for x_, h_ in zip(xs, hdr): f.text(x_, 0.74, h_, fontsize=17, fontweight="bold", color=S.NAVY, va="top", linespacing=1.2)
    for i, p in enumerate(W2["three"]):
        yy = 0.58 - i * 0.11; bad = p["error"] == 1
        vals = [f"row {p['row']}", f"{p['p']:.2f}", p["said"], str(p["error"]), f"{p['loss']:.2f}"]
        for x_, v_ in zip(xs, vals): f.text(x_, yy, v_, fontsize=20, color=S.RED if (bad and x_ >= 0.38) else S.NAVY, fontweight="bold" if x_ >= 0.53 else "normal")
    f.text(0.06, 0.22, "Error only says right or wrong: the first two patients both get 0.", fontsize=18, color=S.NAVY)
    f.text(0.06, 0.17, "Loss also says HOW sure: 0.56 is barely right, so its loss is much bigger than 0.97's.", fontsize=18, color=S.NAVY)
    a = f.add_axes((0.83, 0.30, 0.13, 0.40))
    a.bar([0, 1, 2], [W2["thr"][t]["error"] for t in ("0.3", "0.5", "0.7")], color=GREY_M, width=0.6)
    a.axhline(W2["logloss"], color=S.RED, lw=3)
    a.text(1, W2["logloss"] + 0.02, f"log loss {W2['logloss']:.3f}", ha="center", fontsize=14, color=S.RED, fontweight="bold")
    a.set_xticks([0, 1, 2]); a.set_xticklabels(["0.3", "0.5", "0.7"], fontsize=14); a.set_xlabel("threshold t", fontsize=14)
    a.set_ylim(0, 0.6); a.set_title("all 143 patients:\nerror moves with t,\nloss does not", fontsize=14, color=S.NAVY)
    strip(f, "Train on the loss (smooth, has a slope). Report error and metrics (what people care about).")
    save(f, "5-42-loss-vs-error.png")

# ============================== L43: plain k-fold on rare positives ==============================
if want(43):
    L = V["L43"]; k = np.arange(1, L["k"] + 1)
    f = fig(f"Plain 10-fold gives a fold with no cancer at all; stratified gives {L['strat_cnt'][0]} in every fold",
            f"stratified k-fold keeps the class mix  ·  real breast cancer rows, malignant made rare: {L['pos']} of {L['n']} (rows dropped)", 43)
    for j, (key, ttl, bad) in enumerate([("plain", "fails: plain KFold (shuffled)", True), ("strat", "use instead: StratifiedKFold", False)]):
        tag(f, 0.05 + j * 0.48, 0.75, ttl, bad)
        a = f.add_axes((0.08 + j * 0.48, 0.26, 0.37, 0.42))
        cnt = L[key + "_cnt"]
        a.bar(k, cnt, color=[S.RED if c == 0 else S.NAVY for c in cnt], width=0.65)
        for kk, c, rc in zip(k, cnt, L[key + "_rec"]):
            a.text(kk, c + 0.1, str(c), ha="center", fontsize=18, fontweight="bold", color=S.RED if c == 0 else S.NAVY)
            a.text(kk, -0.75, "—" if rc is None else f"{rc:.2f}", ha="center", fontsize=13, color=S.RED if rc is None else S.GREY)
        a.set_ylim(-1, 4.2); a.set_xticks(k); a.set_xlabel("fold"); a.set_ylabel("malignant patients in the test fold")
        a.axhline(0, color=S.GREY, lw=1)
        a.set_yticks([0, 1, 2, 3, 4]); a.text(10.6, -0.75, "← recall", ha="left", fontsize=13, color=S.GREY)
    strip(f, f"Over 20 shuffles, {L['zero_folds']} of {L['all_folds']} plain folds had no malignant patient: recall impossible.")
    save(f, "5-43-fails-use-instead.png")

# ============================== L44: grid explodes ==============================
if want(44):
    L = V["L44"]; G, R_, O = L["grid"], L["random"], L["optuna"]
    f = fig(f"A 4-knob grid needs {L['fits']:,} fits; random search and Optuna: about the same in 40 tries",
            f"decision tree on real breast cancer data, 5-fold CV inside the training part  ·  times from our computer", 44)
    names = [f"grid\n{G['tries']} settings", f"random\n{R_['tries']} settings", f"Optuna\n{O['tries']} settings"]
    a = f.add_axes((0.08, 0.28, 0.38, 0.44))
    secs = [G["sec"], R_["sec"], O["sec"]]
    a.bar(range(3), secs, color=[S.RED, S.NAVY, S.NAVY], width=0.6)
    for i, v in enumerate(secs): a.text(i, v + max(secs) * 0.02, f"{v:.1f} s", ha="center", fontsize=21, fontweight="bold", color=S.RED if i == 0 else S.NAVY)
    a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=16); a.set_ylabel("seconds"); a.set_title("time taken", fontsize=18, color=S.NAVY)
    a = f.add_axes((0.57, 0.28, 0.38, 0.44))
    cvs = [G["cv"], R_["cv"], O["cv"]]
    a.bar(range(3), cvs, color=[GREY_M, S.NAVY, S.NAVY], width=0.6)
    for i, v in enumerate(cvs): a.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=21, fontweight="bold", color=S.NAVY)
    a.set_ylim(0.85, 1.0); a.set_xticks(range(3)); a.set_xticklabels(names, fontsize=16); a.set_ylabel("best CV accuracy")
    a.set_title("best score found", fontsize=18, color=S.NAVY)
    strip(f, f"Knob values {' × '.join(map(str, L['values']))} = {L['settings']} settings × 5 folds. Each new knob multiplies the cost.")
    save(f, "5-44-fails-use-instead.png")

# ============================== L45: one split picks a winner by luck ==============================
if want(45):
    L = V["L45"]; a_ = np.array(L["a"]); b_ = np.array(L["b"]); d = a_ - b_
    f = fig(f"One split crowns KNN {L['a_wins']} times, the forest {L['b_wins']} times: luck, not a winner",
            f"real breast cancer data, {L['splits']} random 75/25 splits, KNN minus random forest (test accuracy)  ·  then 10-fold CV + paired t-test", 45)
    a = f.add_axes((0.10, 0.25, 0.52, 0.47))
    o = np.argsort(d)
    a.bar(range(len(d)), d[o], color=[S.NAVY if v > 0 else (S.RED if v < 0 else GREY_M) for v in d[o]], width=0.8)
    a.axhline(0, color=S.GREY, lw=1.5); a.set_xticks([]); a.set_xlabel(f"the {L['splits']} splits, sorted")
    a.set_ylabel("KNN − forest (accuracy)")
    a.text(0.02, 0.92, f"forest 'wins': {L['b_wins']}", transform=a.transAxes, fontsize=18, color=S.RED, fontweight="bold")
    a.text(0.98, 0.08, f"KNN 'wins': {L['a_wins']}", transform=a.transAxes, ha="right", fontsize=18, color=S.NAVY, fontweight="bold")
    a.text(0.5, 0.92, f"ties: {L['ties']}", transform=a.transAxes, ha="center", fontsize=18, color=S.GREY, fontweight="bold")
    tag(f, 0.67, 0.66, "use instead: CV + paired t", False, w=0.30)
    for i, (k_, v_) in enumerate([("10-fold KNN", f"{L['cv_a']:.3f}"), ("10-fold forest", f"{L['cv_b']:.3f}"), ("paired t", f"{L['t']:.2f}"), ("p-value", f"{L['p']:.3f}")]):
        f.text(0.68, 0.56 - i * 0.07, k_, fontsize=19, color=S.NAVY); f.text(0.95, 0.56 - i * 0.07, v_, fontsize=19, color=S.NAVY, fontweight="bold", ha="right", family=MONO)
    f.text(0.68, 0.20, "p > 0.05: no real difference.\nPick the simpler or faster one.", fontsize=18, color=S.NAVY, linespacing=1.35)
    strip(f, "Never pick a model from one split. Repeat (CV), pair the folds, then test (Lecture 45).")
    save(f, "5-45-fails-use-instead.png")

# ============================== L46: which model when, and two one-page recaps ==============================
if want(46):
    # --- the map, in two pictures (names follow Lecture 20's map: Naive Bayes, Logistic regression, Decision tree, KNN,
    #     SVM (RBF), neural network (MLP)); each row: if your data is... → try first → it fails when... → switch to
    def model_map(name, title, sub, sections):
        f = fig(title, sub, 46)
        for x_, h_ in [(0.04, "If your data is…"), (0.38, "Try first"), (0.60, "It fails when…"), (0.81, "Switch to")]:
            f.text(x_, 0.80, h_, fontsize=17, color=S.GREY, fontweight="bold")
        y = 0.70
        for head, rows in sections:
            if head:
                f.text(0.04, y, head, fontsize=20, color=S.NAVY, fontweight="bold"); y -= 0.075
            for q, m, fail, sw in rows:
                f.text(0.04, y + 0.032, q, fontsize=17, color=S.NAVY, va="center")
                arrow(f, (0.343, y + 0.032), (0.373, y + 0.032), lw=2.5)
                box(f, 0.38, y, 0.20, 0.064, m, fs=17)
                f.text(0.60, y + 0.032, fail, fontsize=16, color=S.RED, va="center")
                f.text(0.81, y + 0.032, sw, fontsize=16, color=S.NAVY, va="center", fontweight="bold")
                y -= 0.088
            y -= 0.01
        f.text(0.04, 0.075, "Navy box = try first.  Red = where it fails (each one shown in an experiment in its lecture).", fontsize=15, color=S.GREY)
        save(f, name)
    model_map("5-46-which-model-map.png", "Which model first, and what to switch to when it fails",
              "need a LABEL (classification) · a starting guide, not a law: always check with cross-validation (L43)", [(None, [
        ("only tens of labelled rows (L20)", "Naive Bayes", "rows are many", "Logistic regression"),
        ("must explain each decision (L13)", "Decision tree", "it wobbles (L27)", "Random forest"),
        ("straight boundary is enough (L11)", "Logistic regression", "boundary is curved", "SVM (RBF)"),
        ("small or medium, curved (L18)", "SVM (RBF) or KNN", "many junk columns", "Select columns first"),
        ("a big table, best accuracy (L28)", "Random forest", "need the last few points", "Boosting (L29)"),
        ("huge raw data, e.g. images (L35)", "Neural network (MLP)", "data is a small table", "Forest or SVM")])])
    model_map("5-46-which-model-map-2.png", "Numbers, groups and too many columns: first try and switch",
              "need a NUMBER (regression) · need GROUPS (clustering) · need FEWER COLUMNS (dimensionality reduction)", [
        ("Need a NUMBER", [("roughly a straight line (L9)", "Linear regression", "the shape is curved", "Tree or forest"),
                           ("values over time (L34)", "ARIMA", "not stationary (L33)", "Difference first (d)")]),
        ("Need GROUPS or FEWER COLUMNS", [("round groups, many rows (L21)", "K-Means", "groups are bent (L22)", "Single linkage"),
                           ("a few thousand rows (L23)", "Hierarchical", "rows are many", "K-Means"),
                           ("too many columns (L25)", "PCA (scaled)", "curve, or label lost", "Select columns")])])

    # --- loss vs error vs metric, one page
    W2 = V["L42"]; L = N["L42"]
    f = fig("Loss, error, metric: three different words, three different jobs",
            "revision page  ·  numbers from Lecture 42's 2-measurement screen on 143 real test patients", 46)
    cards = [("LOSS", "what the model\nMINIMISES while training", ["MSE (L9)", "log loss (L11, L37)", "hinge (L18)"],
              f"log loss = {W2['logloss']:.3f}", "smooth, has a slope,\nsays HOW wrong", S.RED),
             ("ERROR", "how often (or how much)\nthe answer is WRONG", ["0-1 error = 1 − accuracy", "training vs test error (L5)", "MSE on test rows (L9)"],
              f"test error = {W2['thr']['0.5']['error']:.3f}", "counts mistakes;\nno slope to follow", S.NAVY),
             ("METRIC", "what we REPORT and\nchoose models by", ["accuracy, precision, recall", "F1, ROC-AUC (L42)", "RMSE, R² for numbers"],
              f"recall = {L['rec']:.3f}", "picked to match the cost\nof each mistake", S.NAVY)]
    for i, (h, what, ex, num, note, col) in enumerate(cards):
        x0 = 0.04 + i * 0.32
        f.add_artist(FancyBboxPatch((x0, 0.17), 0.29, 0.62, boxstyle="round,pad=0,rounding_size=0.015", transform=f.transFigure, fc=S.LIGHT, ec="none"))
        f.text(x0 + 0.02, 0.73, h, fontsize=28, fontweight="bold", color=col)
        f.text(x0 + 0.02, 0.67, what, fontsize=17, color=S.NAVY, va="top", linespacing=1.25)
        for j, e in enumerate(ex): f.text(x0 + 0.03, 0.53 - j * 0.05, "• " + e, fontsize=16, color=S.NAVY)
        f.text(x0 + 0.02, 0.33, num, fontsize=21, fontweight="bold", color=col, family=MONO)
        f.text(x0 + 0.02, 0.29, note, fontsize=15, color=S.GREY, va="top", linespacing=1.25)
    strip(f, "Train on a loss.  Count errors.  Report the metric that fits the cost of a mistake.")
    save(f, "5-46-loss-error-metric.png")

    # --- bias-variance one page, on Lecture 45's real validation curve (tree depth, breast cancer)
    VC = N["L45"]["vc"]; dep = np.array(VC["depth"]); tr = np.array(VC["train"]); va = np.array(VC["val"]); bd = VC["best_depth"]
    f = fig(f"Too simple, just right, too complex: the tree's best depth here is {bd}",
            "bias (too simple) · variance (memorises) · Lecture 45's real validation curve: tree depth on breast cancer data", 46)
    a = f.add_axes((0.07, 0.27, 0.47, 0.47))
    a.axvspan(0.5, 2.5, color=S.RED_T, alpha=0.45, lw=0); a.axvspan(6.5, 12.5, color=S.RED_T, alpha=0.45, lw=0)
    a.plot(dep, tr, "-o", color=GREY_M, lw=3, ms=7, label="training accuracy")
    a.plot(dep, va, "-o", color=S.NAVY, lw=3, ms=7, label="validation accuracy")
    a.scatter([bd], [va[dep == bd][0]], s=300, color=S.NAVY, edgecolor="white", zorder=4)
    a.text(1.5, 1.012, "underfit\n(high bias)", ha="center", va="bottom", fontsize=15, color=S.RED, fontweight="bold")
    a.text(bd, 1.012, "just fit", ha="center", va="bottom", fontsize=15, color=S.NAVY, fontweight="bold")
    a.text(9.5, 1.012, "overfit\n(high variance)", ha="center", va="bottom", fontsize=15, color=S.RED, fontweight="bold")
    a.set_xlim(0.5, 12.5); a.set_ylim(0.88, 1.035); a.set_yticks([0.88, 0.90, 0.92, 0.94, 0.96, 0.98, 1.00]); a.set_xlabel("tree depth (model complexity)"); a.set_ylabel("accuracy")
    a.legend(loc="lower right", fontsize=15, frameon=False)
    fixes = [("High bias: both scores low", ["richer model or more features", "boosting (L29)", "less regularisation (L32)"], S.RED),
             ("High variance: big train–test gap", ["more data (learning curve, L45)", "bagging / random forest (L27, L28)", "regularisation L1/L2, pruning, dropout"], S.RED)]
    for i, (h, items, col) in enumerate(fixes):
        y0 = 0.72 - i * 0.27
        f.text(0.59, y0, h, fontsize=19, fontweight="bold", color=col)
        for j, it in enumerate(items): f.text(0.60, y0 - 0.055 - j * 0.05, "• " + it, fontsize=16, color=S.NAVY)
    strip(f, "Test error = bias² + variance + noise (L32). Find the depth, k or C where it is lowest.")
    save(f, "5-46-bias-variance-recap.png")
