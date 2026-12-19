"""make_svm_animation_b.py — Lecture 17 animation: the SVM finds the widest street between two kinds of iris.

One real example all through: the 100 real iris flowers of two kinds, setosa (−1) and versicolor (+1), drawn by
sepal length and sepal width (cm). Steps: the flowers; three hand-drawn separating lines, each with its street
measured; the SVM line with the widest street; the 4 support vectors; the rule f(x) = w·x + b checked by hand;
20 other flowers removed and the line does not move; then (a preview of Lecture 18) the soft margin with C = 10
and C = 1, where the street widens and lets flowers in; and a 5-second recap.
Numbers come from numbers_b.json (make_numbers_b.py) and are re-checked here. Follows the lecturer's SOP for
teaching animations. Usage: python3 make_svm_animation_b.py numbers | check | contact | cover | storyboard | video
Data: iris, R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0.
"""
import os, sys, json
import numpy as np
from anim_base_b import S, Anim, panel, L, ease, seg, AMBER, MONO, OUT, HERE, plt
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import load_iris
from sklearn.svm import SVC

NB = json.load(open(os.path.join(HERE, "numbers_b.json"))); N = NB["L17"]; N18 = NB["L18"]
IX, IY = load_iris(return_X_y=True)
m = IY < 2; A = IX[m][:, :2]; T = np.where(IY[m] == 0, -1, 1)
# ---- recompute and check every number on screen ----
hard = SVC(kernel="linear", C=1e6).fit(A, T); W, B = hard.coef_[0], hard.intercept_[0]
assert np.allclose(np.round(W, 2), N["w"]) and round(B, 2) == N["b"] and round(2 / np.linalg.norm(W), 2) == N["width"]
SV = A[hard.support_]; assert np.allclose(SV, N["sv"])
CANDS = []
for c in N["cand"]:
    w = np.array(c["w"]); dist = (A @ w + c["b"]) / np.linalg.norm(w)
    assert (np.sign(dist) == T).all() and abs(2 * np.abs(dist).min() - c["width"]) < 2e-3
    CANDS.append((w / np.linalg.norm(w), c["b"] / np.linalg.norm(w), c["width"], int(np.abs(dist).argmin())))
SOFT = {}
for C in (10, 1):
    s = SVC(kernel="linear", C=C).fit(A, T); ws, bs = s.coef_[0], s.intercept_[0]; mm = T * (A @ ws + bs)
    row = [d for d in N18["soft"] if d["C"] == C][0]
    assert round(2 / np.linalg.norm(ws), 2) == row["width"] and int((mm < 1 - 1e-6).sum()) == row["inside"] and (mm > 0).all()
    SOFT[C] = (ws, bs, row["width"], mm < 1 - 1e-6)
ODD = np.array(N18["odd"]); assert N18["odd_margin"] == 0.09 and N18["odd_xi"] == 0.91
DROP = np.array(N["drop_test"]["rows"]); assert not set(DROP) & set(hard.support_.tolist())
h3 = SVC(kernel="linear", C=1e6).fit(np.delete(A, DROP, 0), np.delete(T, DROP)); assert np.allclose(h3.coef_[0], W, atol=1e-3)
HS, HF = N["hand_sv"], N["hand_far"]; FAR = np.array(N["far"])
assert HS["s"] == -0.98 and HF["s"] == -4.66
FOOT = "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 17 · SKF"
WIDTHS = [c[2] for c in CANDS] + [N["width"]]

SCENES = [
    ("flowers", 8, "Flowers", "100 real flowers, two kinds: find a dividing line", "x = (sepal length, sepal width) in cm;  label y = −1 (setosa) or +1 (versicolor)"),
    ("line1", 8, "Line 1", "This line separates them: how much room is left?", "street width = 2 × distance from the line to the nearest flower"),
    ("line2", 7, "Line 2", "Another line also separates them", "a second separating line, a second street width"),
    ("line3", 7, "Line 3", "A third line: a wider street", "many lines separate the data; which one should we keep?"),
    ("widest", 9, "Widest", "The SVM picks the widest street of all", "maximum margin: street width 2 ÷ ‖w‖ is as big as possible"),
    ("support", 8, "Support", "Only 4 flowers touch the edges of the street", "support vectors: the training points on the margin"),
    ("rule", 9, "Rule", "The rule: work out f(x); its sign gives the kind", "f(x) = w·x + b;  w = weights (direction), b = bias (shift)"),
    ("keep", 8, "Only 4", "Remove 20 other flowers: the line does not move", "the SVM depends on the support vectors only"),
    ("c10", 8, "C = 10", "Preview: let some flowers inside the street", "soft margin (Lecture 18): C = 10, the price of each flower inside"),
    ("c1", 9, "C = 1", "Cheaper price, wider street, more flowers inside", "soft margin, C = 1;  slack ξ (xi) = how far a flower is inside"),
    ("summary", 5, "", "Many lines, one widest street, a few flowers decide it", "flowers → candidate lines → measure → widest → support vectors → rule"),
]

def ax_(fig):
    a = fig.add_axes((0.05, 0.10, 0.55, 0.64))
    a.set_xlim(4.0, 7.2); a.set_ylim(1.9, 4.6); a.set_aspect("equal", adjustable="box"); a.grid(color=S.LIGHT, lw=1)
    a.set_xlabel("sepal length (cm)", fontsize=14); a.set_ylabel("sepal width (cm)", fontsize=14); a.tick_params(labelsize=12)
    return a

def dots(a, n=100, dim=(), gone=(), fade=1.0):
    show = np.arange(len(T)) < n
    for lab, col, mk in [(-1, S.NAVY, "o"), (1, AMBER, "s")]:
        k = (T == lab) & show
        keep = k.copy(); keep[list(gone)] = False
        a.scatter(A[keep, 0], A[keep, 1], s=70, marker=mk, color=col, edgecolors="white", linewidths=0.6, zorder=4, alpha=fade)
        if len(gone):
            g = np.zeros(len(T), bool); g[list(gone)] = True; g &= k
            a.scatter(A[g, 0], A[g, 1], s=70, marker=mk, color=col, alpha=0.12 * fade, zorder=4)

def street(a, w, b, half, col, lw=3, alpha=0.13, edges=True):
    xs = np.array([4.0, 7.2])
    a.plot(xs, (-b - w[0] * xs) / w[1], color=col, lw=lw, zorder=3)
    if half > 0:
        lo = (-(b - half) - w[0] * xs) / w[1]; hi = (-(b + half) - w[0] * xs) / w[1]
        a.fill_between(xs, lo, hi, color=col, alpha=alpha, zorder=2)
        if edges:
            a.plot(xs, lo, color=col, lw=1.8, ls="--", zorder=3); a.plot(xs, hi, color=col, lw=1.8, ls="--", zorder=3)

def ring(a, pts, col=S.RED, s=420):
    pts = np.atleast_2d(pts); a.scatter(pts[:, 0], pts[:, 1], s=s, facecolors="none", edgecolors=col, linewidths=3, zorder=6)

def legend(fig, y=0.06):
    fig.text(0.63, y, "● setosa (−1)", fontsize=15, color=S.NAVY, fontweight="bold")
    fig.text(0.78, y, "■ versicolor (+1)", fontsize=15, color=AMBER, fontweight="bold")

def width_table(fig, upto, hot, y0=0.70):
    fig.text(0.63, y0, "line       street width", fontsize=17, color=S.GREY, family=MONO, va="top")
    names = ["line 1", "line 2", "line 3", "SVM"]
    for i in range(upto):
        c = S.RED if i == hot else (S.NAVY if i == 3 else S.GREY)
        fig.text(0.63, y0 - 0.065 * (i + 1), f"{names[i]:<10} {WIDTHS[i]:.2f} cm", fontsize=19, color=c, family=MONO,
                 fontweight="bold", va="top")

# ---------- scenes ----------
def sc_flowers(fig, p):
    a = ax_(fig); n = int(np.clip(seg(p, 0.03, 0.55), 0, 1) * 100 + 0.999) if p > 0.03 else 0
    order = np.argsort(A[:, 0]); dots_n = np.zeros(len(T), bool); dots_n[order[:n]] = True
    for lab, col, mk in [(-1, S.NAVY, "o"), (1, AMBER, "s")]:
        k = (T == lab) & dots_n
        a.scatter(A[k, 0], A[k, 1], s=70, marker=mk, color=col, edgecolors="white", linewidths=0.6, zorder=4)
    panel(fig, [L("50 setosa, 50 versicolor", 20, S.NAVY, True), L("(real iris data)", 16, S.GREY), L(""),
                L("Each flower: 2 numbers", 18), L("sepal length, sepal width", 18), L(""),
                L("Goal: one straight line", 19, S.NAVY, True), L("with setosa on one side,", 19, S.NAVY, True),
                L("versicolor on the other.", 19, S.NAVY, True)], x=0.63, y0=0.72, dy=0.052)
    legend(fig)

def sc_line(fig, p, i):
    a = ax_(fig); dots(a)
    w, b, wd, near = CANDS[i]
    for j in range(i):          # earlier candidate lines, faint
        street(a, CANDS[j][0], CANDS[j][1], 0, S.GREY, lw=1.5, alpha=0)
    grow = ease(seg(p, 0.25, 0.65)) * wd / 2
    street(a, w, b, grow, S.RED, lw=3, alpha=0.18)
    if p > 0.62: ring(a, A[near])
    width_table(fig, i + 1 if p > 0.62 else i, i)
    if p > 0.66:
        fig.text(0.63, 0.30, "Red ring: the nearest flower", fontsize=17, color=S.NAVY)
        fig.text(0.63, 0.25, "stops the street growing.", fontsize=17, color=S.NAVY)
    legend(fig)
def sc_line1(fig, p): sc_line(fig, p, 0)
def sc_line2(fig, p): sc_line(fig, p, 1)
def sc_line3(fig, p): sc_line(fig, p, 2)

def sc_widest(fig, p):
    a = ax_(fig); dots(a)
    for j in range(3): street(a, CANDS[j][0], CANDS[j][1], 0, S.GREY, lw=1.5, alpha=0)
    grow = ease(seg(p, 0.1, 0.5))
    street(a, W, B, grow, S.NAVY, lw=3.5, alpha=0.18)
    width_table(fig, 4 if p > 0.5 else 3, -1)
    if p > 0.55:
        fig.patches.append(FancyBboxPatch((0.625, 0.405), 0.33, 0.06, boxstyle="round,pad=0,rounding_size=0.01",
                                          transform=fig.transFigure, facecolor="none", edgecolor=S.NAVY, lw=2.5))
        fig.text(0.63, 0.30, f"widest: {N['width']} cm", fontsize=22, color=S.NAVY, fontweight="bold")
        fig.text(0.63, 0.24, "More room on both sides =", fontsize=17, color=S.NAVY)
        fig.text(0.63, 0.19, "safer for new flowers.", fontsize=17, color=S.NAVY)
    legend(fig)

def sc_support(fig, p):
    a = ax_(fig); dots(a); street(a, W, B, 1, S.NAVY, lw=3.5, alpha=0.18)
    k = int(np.clip(seg(p, 0.1, 0.6) * 4 + 0.999, 0, 4)) if p > 0.1 else 0
    if k: ring(a, SV[:k])
    rows = [L("support vectors (cm)", 18, S.GREY)]
    for i in range(k):
        kind = "setosa" if N["sv_t"][i] < 0 else "versicolor"
        rows.append(L(f"({SV[i][0]}, {SV[i][1]})  {kind}", 19, S.NAVY if N["sv_t"][i] < 0 else AMBER, True, True))
    panel(fig, rows, x=0.63, y0=0.72, dy=0.06)
    if p > 0.65:
        fig.text(0.63, 0.30, "They sit exactly on the", fontsize=18, color=S.NAVY)
        fig.text(0.63, 0.25, "dashed edges of the street.", fontsize=18, color=S.NAVY, fontweight="bold")
    legend(fig)

def sc_rule(fig, p):
    a = ax_(fig); dots(a); street(a, W, B, 1, S.NAVY, lw=3.5, alpha=0.18); ring(a, SV[1])
    if p > 0.55: a.scatter(*FAR, s=800, marker="*", color=S.RED, edgecolors="white", linewidths=2, zorder=7)
    rows = [L(f"w = ({N['w'][0]}, {N['w'][1]})".replace("-", "−"), 18, S.NAVY, True, True),
            L(f"b = {N['b']}".replace("-", "−"), 18, S.NAVY, True, True), L("", 10)]
    if p > 0.12:
        rows += [L("ringed flower (4.5, 2.3):", 17, S.GREY),
                 L(f"{HS['t1']} − {abs(HS['t2'])} − 17.32", 18, S.NAVY, False, True),
                 L(f"= {HS['s']} ≈ −1  (on the edge)".replace("-0", "−0"), 18, S.NAVY, True, True), L("", 10)]
    if p > 0.55:
        rows += [L("new flower ★ (5.0, 3.6):", 17, S.RED),
                 L(f"{HF['t1']} − {abs(HF['t2'])} − 17.32", 18, S.NAVY, False, True),
                 L(f"= {HF['s']} < 0  → setosa".replace("-4", "−4"), 18, S.RED, True, True)]
    panel(fig, rows, x=0.63, y0=0.73, dy=0.056)
    legend(fig)

def sc_keep(fig, p):
    a = ax_(fig); f_ = ease(seg(p, 0.15, 0.5))
    dots(a, gone=DROP if p > 0.15 else ())
    if 0.15 < p < 0.5:
        g = A[DROP]; a.scatter(g[:, 0], g[:, 1], s=70 * (1 + 3 * f_), facecolors="none", edgecolors=S.GREY, alpha=1 - f_, zorder=5)
    street(a, W, B, 1, S.NAVY, lw=3.5, alpha=0.18); ring(a, SV)
    dt = N["drop_test"]
    rows = [L("refit without 20 flowers:", 18, S.GREY)]
    if p > 0.5:
        rows += [L(f"w = ({dt['w'][0]}, {dt['w'][1]})".replace("-", "−"), 19, S.NAVY, True, True),
                 L(f"b = {dt['b']}".replace("-", "−"), 19, S.NAVY, True, True), L(""), L("exactly the same line.", 19, S.NAVY, True)]
    panel(fig, rows, x=0.63, y0=0.72, dy=0.06)
    if p > 0.62:
        fig.text(0.63, 0.30, "KNN keeps every flower.", fontsize=17, color=S.NAVY)
        fig.text(0.63, 0.25, "SVM needs only the 4 rings.", fontsize=17, color=S.NAVY, fontweight="bold")
    legend(fig)

def sc_soft(fig, p, C, prev_half):
    ws, bs, wd, ins = SOFT[C]
    a = ax_(fig); dots(a)
    gw = ease(seg(p, 0.1, 0.5))
    if gw < 1 and C == 10:      # grow from the hard street
        street(a, W, B, 1, S.GREY, lw=1.5, alpha=0.06, edges=False)
    street(a, ws, bs, 1, S.NAVY, lw=3.5, alpha=0.08 + 0.12 * gw)
    if p > 0.5: ring(a, A[ins], s=200)
    rows = [L(f"C = {C:g}", 22, S.NAVY, True), L(f"street width {wd} cm", 19, S.NAVY, True, True),
            L(f"{int(ins.sum())} flowers inside (red rings)", 18, S.RED, True)]
    if C == 1 and p > 0.6:
        rows += [L(""), L("flower (4.5, 2.3):", 17, S.GREY), L(f"y·f(x) = {N18['odd_margin']}", 18, S.NAVY, False, True),
                 L(f"ξ = 1 − {N18['odd_margin']} = {N18['odd_xi']}", 19, S.RED, True, True)]
    panel(fig, rows, x=0.63, y0=0.72, dy=0.06)
    if C == 10 and p > 0.6:
        fig.text(0.63, 0.30, "Hard margin: C is huge, no", fontsize=17, color=S.NAVY)
        fig.text(0.63, 0.25, "flower allowed inside.", fontsize=17, color=S.NAVY)
        fig.text(0.63, 0.19, "Smaller C: wider, more relaxed.", fontsize=17, color=S.NAVY, fontweight="bold")
    if C == 1 and p > 0.6: ring(a, ODD, col=S.RED, s=600)
    legend(fig)
def sc_c10(fig, p): sc_soft(fig, p, 10, 0)
def sc_c1(fig, p): sc_soft(fig, p, 1, 0)

CHAIN = [("flowers", "100, two kinds"), ("lines", "many separate"), ("measure", "street width"), ("widest", f"{N['width']} cm"),
         ("support", "4 flowers"), ("rule", "sign of w·x + b"), ("soft", "C = price")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.118; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.25: break
        x = 0.03 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=18, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=13, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=18, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "The SVM keeps the line with the most room on both sides.", ha="center", fontsize=19,
                 color=S.NAVY, fontweight="bold")

DRAW = {"flowers": sc_flowers, "line1": sc_line1, "line2": sc_line2, "line3": sc_line3, "widest": sc_widest,
        "support": sc_support, "rule": sc_rule, "keep": sc_keep, "c10": sc_c10, "c1": sc_c1, "summary": sc_summary}
ANIM = Anim(SCENES, DRAW, FOOT, "2-17-svm")

def numbers():
    Lx = ["2-17 SVM animation: numbers on screen (recomputed here and checked against numbers_b.json, made by make_numbers_b.py)", "",
          "Data: 100 iris flowers (scikit-learn iris rows 0-99): 50 setosa (y = -1), 50 versicolor (y = +1);",
          f"  features: sepal length, sepal width (cm); {N['n_unique']} different points (some flowers share both numbers)", "",
          "Candidate lines (unit direction w, bias b, street width = 2 x nearest distance):"]
    for i, (w, b, wd, near) in enumerate(CANDS):
        Lx.append(f"  line {i + 1}: angle {N['cand'][i]['angle']} deg, w = ({w[0]:.3f}, {w[1]:.3f}), b = {b:.3f}, width = {wd:.3f} cm, "
                  f"nearest flower ({A[near][0]}, {A[near][1]})")
    Lx += [f"Hard-margin SVM (SVC linear, C = 1e6): w = ({W[0]:.4f}, {W[1]:.4f}), b = {B:.4f}, ||w|| = {np.linalg.norm(W):.4f}, "
           f"width = 2/||w|| = {2 / np.linalg.norm(W):.4f} cm",
           "Support vectors: " + ", ".join(f"({x}, {y}) y={t:+d}" for (x, y), t in zip(SV, N["sv_t"])),
           f"Hand check with 2-decimal w, b: f(4.5, 2.3) = {HS['t1']} + ({HS['t2']}) + ({N['b']}) = {HS['s']}  (exact: -1)",
           f"New flower (5.0, 3.6): f = {HF['t1']} + ({HF['t2']}) + ({N['b']}) = {HF['s']}  (exact w: {N['far_f']}) -> setosa",
           f"Refit without rows {DROP.tolist()}: w = {N['drop_test']['w']}, b = {N['drop_test']['b']} (unchanged)"]
    for C in (10, 1):
        ws, bs, wd, ins = SOFT[C]
        Lx.append(f"Soft margin C = {C}: w = ({ws[0]:.3f}, {ws[1]:.3f}), b = {bs:.3f}, width = {wd} cm, inside the street = {int(ins.sum())}, wrong side = 0")
    Lx.append(f"Flower (4.5, 2.3) at C = 1: y*f(x) = {N18['odd_margin3']}, slack xi = 1 - y*f(x) = {N18['odd_xi3']}")
    out = os.path.join(OUT, "2-17-svm-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    ANIM.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["line1", "line3", "widest", "support", "rule", "c1"], numbers)
