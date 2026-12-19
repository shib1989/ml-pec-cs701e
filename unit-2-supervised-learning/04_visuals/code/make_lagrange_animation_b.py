"""make_lagrange_animation_b.py — Lecture 17 animation (v2, 19 Dec): the Lagrange multiplier, seen and calculated,
on a tiny hard-margin SVM.

One real example all through: three real iris flowers (rows 10, 54 and 5 of the file), sepal length and width (cm):
A = (4.9, 3.1) setosa (y = −1), B = (5.5, 2.3) versicolor (y = +1), C = (5.0, 3.6) setosa (y = −1).
Steps: the flowers; one rule per flower; add the rules of A and B (b cancels) to get one straight line in the plane
of the weights w = (w₁, w₂); the bowl ½‖w‖² as circles; the circle grows until it just touches the line; the two
gradient arrows at the touch point are parallel; one is λ = 2 times the other; back to the flowers: λ becomes
α = 2 for A and B, α = 0 for C; w = Σ αᵢyᵢxᵢ = (1.2, −1.6); b = −1.92 and the street, 1.0 cm wide, as scikit-learn
says; then a 5-second recap.
Numbers come from numbers_b.json (make_numbers_b.py, "v2" → "L17") and are re-checked here with scikit-learn.
Follows the lecturer's SOP for teaching animations. Usage:
  python3 make_lagrange_animation_b.py numbers | check | contact | cover | storyboard | video
Data: iris, R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0.
"""
import os, sys, json
import numpy as np
from anim_base_b import S, Anim, panel, L, ease, seg, AMBER, MONO, OUT, HERE, plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from sklearn.datasets import load_iris
from sklearn.svm import SVC
plt.rcParams["font.family"] = [plt.rcParams["font.family"][0], "DejaVu Sans"]   # fallback font for ∇ (nabla)

NB = json.load(open(os.path.join(HERE, "numbers_b.json"))); T2 = NB["v2"]["L17"]["tiny"]
IX, IY = load_iris(return_X_y=True)
ROWS = [r - 1 for r in T2["rows"]]
P = IX[ROWS][:, :2]; Y = np.array(T2["y"]); assert list(IY[ROWS]) == [0, 1, 0]
# ---- recompute and check every number on screen ----
D = P[1] - P[0]; assert np.allclose(D, [0.6, -0.8]) and abs(D @ D - 1) < 1e-9
ALPHA = 2 / (D @ D); W = ALPHA * D; B = 1 - W @ P[1]
assert np.allclose(W, T2["w"]) and round(B, 2) == T2["b"] and ALPHA == T2["alpha"][0]
F = P @ W + B; assert np.allclose(F, T2["f"], atol=0.005) and (Y * F >= 1 - 1e-9).all()
sk = SVC(kernel="linear", C=1e6).fit(P, Y)
assert sk.support_.tolist() == [0, 1] and np.allclose(sk.dual_coef_[0], [-2, 2], atol=1e-4)
assert np.allclose(sk.coef_[0], W, atol=1e-4) and abs(sk.intercept_[0] - B) < 1e-4
WIDTH = 2 / np.linalg.norm(W); assert abs(WIDTH - 1.0) < 1e-9 and T2["width"] == 1.0
HALF = 0.5 * W @ W; assert abs(HALF - 2) < 1e-9 and T2["half_w2"] == 2.0 and T2["dual"] == 2.0
GF, GG = W, D                       # gradient of ½‖w‖² is w; gradient of 0.6 w₁ − 0.8 w₂ is (0.6, −0.8)
assert np.allclose(GF, 2 * GG)
OFF = 0.07 * np.array([0.8, 0.6])   # draw the two parallel arrows side by side, not on top of each other
FOOT = "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 17 · SKF"
NAMES = ["A", "B", "C"]; KIND = ["setosa, y = −1", "versicolor, y = +1", "setosa, y = −1"]
COL = [S.NAVY, AMBER, S.NAVY]; MK = ["o", "s", "o"]
neg = lambda s: str(s).replace("-", "−")

SCENES = [
    ("flowers", 8, "3 flowers", "Three real flowers: find the widest street", "iris rows 10, 54, 5;  x = (sepal length, sepal width) in cm;  y = −1 setosa, +1 versicolor"),
    ("rules", 9, "Rules", "Each flower gives one rule: stay outside", "rule i:  yᵢ (w·xᵢ + b) ≥ 1;  w = weights, b = bias;  goal: the smallest ½‖w‖² (widest street)"),
    ("add", 8, "Add A + B", "Add the rules of A and B: b cancels out", "(5.5 − 4.9) w₁ + (2.3 − 3.1) w₂ ≥ 1 + 1   →   0.6 w₁ − 0.8 w₂ ≥ 2"),
    ("plane", 8, "w-plane", "Now look at the weights, not the flowers", "each point of this plane is one choice of w = (w₁, w₂);  allowed side: 0.6 w₁ − 0.8 w₂ ≥ 2"),
    ("grow", 9, "Grow", "Grow the bowl's contour towards the line", "contours of ½‖w‖² are circles around w = 0:  ½‖w‖² = 0.5, 1, 1.5 …"),
    ("touch", 8, "Touch", "At ½‖w‖² = 2 the contour just touches", "the best weights w* = (1.2, −1.6): the smallest ½‖w‖² on the allowed side"),
    ("grads", 9, "Arrows", "At the touch, both arrows point one way", "∇(½‖w‖²) = w = (1.2, −1.6);   ∇(0.6 w₁ − 0.8 w₂) = (0.6, −0.8);   ∇ (nabla) = gradient"),
    ("lambda", 9, "λ = 2", "One arrow is twice the other: λ = 2", "Lagrange condition ∇f = λ ∇g:  (1.2, −1.6) = 2 × (0.6, −0.8);  λ (lambda) = Lagrange multiplier"),
    ("alphas", 9, "α values", "Back to the flowers: λ becomes α", "α (alpha) = the multiplier of each flower's rule:  α = 2 for A and B,  α = 0 for C (C's rule is not tight)"),
    ("w", 9, "w from α", "Build the weights from the α values", "w = Σ αᵢ yᵢ xᵢ  (sum over all flowers;  a flower with α = 0 adds nothing)"),
    ("street", 9, "Street", "The street: 1.0 cm wide, as SVC says", "b = 1 − w·x(B) = −1.92;  width = 2 ÷ ‖w‖;  scikit-learn SVC: dual_coef_ = (−2, 2), coef_ = (1.2, −1.6)"),
    ("summary", 5, "", "The touch point gives λ; λ is α; α builds w", "flowers → rules → w-plane → grow → touch → λ = 2 → α → w → street"),
]

# ---------- drawing helpers ----------
def data_ax(fig):
    a = fig.add_axes((0.05, 0.10, 0.50, 0.64))
    a.set_xlim(4.55, 5.85); a.set_ylim(1.95, 3.85); a.set_aspect("equal", adjustable="box"); a.grid(color=S.LIGHT, lw=1)
    a.set_xlabel("sepal length (cm)", fontsize=14); a.set_ylabel("sepal width (cm)", fontsize=14); a.tick_params(labelsize=12)
    return a

def flowers(a, dim=(), alpha_lab=None, fade=1.0):
    for i in range(3):
        al = 0.35 if i in dim else 1.0
        a.scatter(*P[i], s=420, marker=MK[i], color=COL[i], edgecolors="white", linewidths=1.5, zorder=5, alpha=al * fade)
        a.text(P[i][0] - 0.07, P[i][1] + 0.07, NAMES[i], fontsize=20, fontweight="bold", color=COL[i], zorder=6, alpha=al)
        if alpha_lab is not None and alpha_lab[i] is not None:
            a.text(P[i][0] + 0.06, P[i][1] - 0.13, alpha_lab[i], fontsize=18, fontweight="bold",
                   color=S.RED if ALPHA_VAL[i] > 0 else S.GREY, zorder=7, bbox=dict(fc="white", ec="none", pad=1.5))
ALPHA_VAL = [ALPHA, ALPHA, 0.0]

def street(a, half, col=S.NAVY, alpha=0.15):
    xs = np.array([4.55, 5.85])
    a.plot(xs, (-B - W[0] * xs) / W[1], color=col, lw=3.5, zorder=3)
    if half > 0:
        lo = (-(B - half) - W[0] * xs) / W[1]; hi = (-(B + half) - W[0] * xs) / W[1]
        a.fill_between(xs, lo, hi, color=col, alpha=alpha, zorder=2)
        a.plot(xs, lo, color=col, lw=2, ls="--", zorder=3); a.plot(xs, hi, color=col, lw=2, ls="--", zorder=3)

def ring(a, pts, col=S.RED, s=1100):
    pts = np.atleast_2d(pts); a.scatter(pts[:, 0], pts[:, 1], s=s, facecolors="none", edgecolors=col, linewidths=3, zorder=6)

def kinds(fig, y=0.055):
    fig.text(0.60, y, "● setosa (−1)", fontsize=15, color=S.NAVY, fontweight="bold")
    fig.text(0.76, y, "■ versicolor (+1)", fontsize=15, color=AMBER, fontweight="bold")

def w_ax(fig):
    a = fig.add_axes((0.05, 0.10, 0.50, 0.64))
    a.set_xlim(-0.6, 2.7); a.set_ylim(-2.55, 0.6); a.set_aspect("equal", adjustable="box"); a.grid(color=S.LIGHT, lw=1)
    a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    a.set_xlabel("w₁ (weight of sepal length)", fontsize=14); a.set_ylabel("w₂ (weight of sepal width)", fontsize=14); a.tick_params(labelsize=12)
    return a

def con_line(a, shade=1.0):
    w1 = np.array([-0.6, 2.7]); w2 = (0.6 * w1 - 2) / 0.8           # 0.6 w1 − 0.8 w2 = 2
    a.plot(w1, w2, color=S.RED, lw=3.5, zorder=4)
    if shade > 0:   # allowed side: 0.6 w1 − 0.8 w2 ≥ 2  (below the line, towards bottom right)
        a.fill_between(w1, w2, -2.55, color=S.RED_T, alpha=0.45 * shade, zorder=1)
        a.text(2.05, -1.45, "allowed", fontsize=16, color=S.RED, fontweight="bold", zorder=5)
    a.text(1.0, 0.3, "0.6 w₁ − 0.8 w₂ = 2", fontsize=16, color=S.RED, fontweight="bold", zorder=5,
           bbox=dict(fc="white", ec="none", pad=1.5))

def contour(a, c, col=S.NAVY, lw=2.5, lab=True, ls="-"):
    rr = np.sqrt(2 * c); a.add_patch(Circle((0, 0), rr, fill=False, ec=col, lw=lw, ls=ls, zorder=3))
    if lab:
        ang = np.radians(-100); a.text(rr * np.cos(ang), rr * np.sin(ang), f"{c:g}", fontsize=14, color=col, fontweight="bold",
                                      ha="center", va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=0.8))

def arrow(a, start, vec, col, lw=4, scale=1.0, label=None, off=(0.05, 0.05)):
    s = np.array(start); e = s + scale * np.array(vec)
    a.add_patch(FancyArrowPatch(tuple(s), tuple(e), arrowstyle="-|>", mutation_scale=28, lw=lw, color=col, zorder=7))
    if label: a.text(e[0] + off[0], e[1] + off[1], label, fontsize=16, color=col, fontweight="bold", zorder=8,
                     bbox=dict(fc="white", ec="none", pad=1))

# ---------- scenes ----------
def sc_flowers(fig, p):
    a = data_ax(fig); k = int(np.clip(seg(p, 0.05, 0.5) * 3 + 0.999, 0, 3)) if p > 0.05 else 0
    for i in range(k):
        a.scatter(*P[i], s=420, marker=MK[i], color=COL[i], edgecolors="white", linewidths=1.5, zorder=5)
        a.text(P[i][0] - 0.07, P[i][1] + 0.07, NAMES[i], fontsize=20, fontweight="bold", color=COL[i])
    rows = [L("flower   x (cm)       kind", 17, S.GREY, False, True)]
    for i in range(k):
        rows.append(L(f"  {NAMES[i]}     ({P[i][0]}, {P[i][1]})   {'setosa' if Y[i] < 0 else 'versicolor'}", 18, COL[i], True, True))
    rows += [L(""), L("Goal: a straight street", 19, S.NAVY, True), L("between the two kinds,", 19, S.NAVY, True),
             L("as wide as possible.", 19, S.NAVY, True)] if p > 0.55 else []
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06); kinds(fig)

def rule_lines(k):
    r = []
    for i in range(k):
        x1, x2 = P[i]
        if Y[i] < 0: r.append(L(f"{NAMES[i]}: −({x1}w₁ + {x2}w₂ + b) ≥ 1", 18, COL[i], True, True))
        else: r.append(L(f"{NAMES[i]}:  {x1}w₁ + {x2}w₂ + b  ≥ 1", 18, COL[i], True, True))
    return r

def sc_rules(fig, p):
    a = data_ax(fig); flowers(a)
    k = int(np.clip(seg(p, 0.08, 0.55) * 3 + 0.999, 0, 3)) if p > 0.08 else 0
    rows = [L("one rule per flower:", 17, S.GREY)] + rule_lines(k)
    if p > 0.6:
        rows += [L(""), L("Among all w and b that obey", 17, S.NAVY), L("the rules, find the smallest", 17, S.NAVY),
                 L("½‖w‖²  (‖w‖ = length of w).", 17, S.NAVY, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06); kinds(fig)

def sc_add(fig, p):
    a = data_ax(fig); flowers(a, dim=(2,))
    a.annotate("", xy=tuple(P[1]), xytext=tuple(P[0]), arrowprops=dict(arrowstyle="-|>", lw=3, color=S.RED, mutation_scale=25), zorder=4)
    if p > 0.2: a.text(5.22, 2.78, "B − A", fontsize=17, color=S.RED, fontweight="bold")
    rows = [L("rule of B:", 16, S.GREY), L(" 5.5w₁ + 2.3w₂ + b ≥ 1", 18, AMBER, True, True),
            L("rule of A:", 16, S.GREY), L("−4.9w₁ − 3.1w₂ − b ≥ 1", 18, S.NAVY, True, True)]
    if p > 0.3: rows += [L("add them (b − b = 0):", 16, S.GREY), L(" 0.6w₁ − 0.8w₂ ≥ 2", 21, S.RED, True, True)]
    if p > 0.55: rows += [L(""), L("One rule, no b: a straight", 17, S.NAVY), L("line in the plane of w.", 17, S.NAVY, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.058); kinds(fig)

def sc_plane(fig, p):
    a = w_ax(fig); con_line(a, shade=ease(seg(p, 0.2, 0.5)))
    a.scatter([0], [0], s=120, color=S.NAVY, zorder=6); a.text(0.06, 0.1, "w = 0", fontsize=15, color=S.NAVY, fontweight="bold")
    rows = [L("x-axis: w₁, y-axis: w₂", 17, S.GREY), L(""), L("Red line: 0.6w₁ − 0.8w₂ = 2", 18, S.RED, True),
            L("Pink side: w obeys the rule", 18, S.NAVY)]
    if p > 0.55: rows += [L(""), L("We want the allowed w", 18, S.NAVY, True), L("that is closest to w = 0", 18, S.NAVY, True),
                          L("(smallest ½‖w‖²).", 18, S.NAVY, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06)

def sc_grow(fig, p):
    a = w_ax(fig); con_line(a)
    cs = [0.5, 1.0, 1.5]; k = int(np.clip(seg(p, 0.05, 0.6) * 3 + 0.999, 0, 3)) if p > 0.05 else 0
    for c in cs[:k]: contour(a, c)
    if 0.05 < p < 0.62:      # the growing circle
        c_now = 0.2 + 1.5 * ease(seg(p, 0.05, 0.6)); contour(a, c_now, col=S.RED, lw=3, lab=False, ls="--")
    rows = [L("½‖w‖² = ½(w₁² + w₂²)", 19, S.NAVY, True, True), L("is a bowl; its contours", 17, S.NAVY), L("are circles around w = 0.", 17, S.NAVY), L("")]
    for c in cs[:k]: rows.append(L(f"½‖w‖² = {c:g}:  radius {np.sqrt(2 * c):.2f}", 17, S.NAVY, False, True))
    if p > 0.65: rows += [L(""), L("Not yet touching the line.", 18, S.RED, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.058)

def sc_touch(fig, p):
    a = w_ax(fig); con_line(a)
    for c in [0.5, 1.0, 1.5]: contour(a, c, col=S.NAVY_M, lw=1.5)
    cc = 1.5 + 0.5 * ease(seg(p, 0.05, 0.4)); contour(a, cc, col=S.NAVY, lw=3.5)
    if p > 0.4:
        a.scatter(*W, s=420, marker="*", color=S.RED, edgecolors="white", linewidths=1.5, zorder=9)
        a.text(W[0] + 0.1, W[1] - 0.2, "w* = (1.2, −1.6)", fontsize=17, color=S.RED, fontweight="bold", zorder=9,
               bbox=dict(fc="white", ec="none", pad=1.5))
    rows = [L(f"½‖w‖² = {cc:.2f}" if p <= 0.4 else "½‖w‖² = 2", 20, S.NAVY, True, True)]
    if p > 0.4:
        rows += [L(""), L("The circle just touches", 18, S.NAVY), L("the red line at one point:", 18, S.NAVY),
                 L("w* = (1.2, −1.6)", 21, S.RED, True, True), L(""),
                 L("check: 0.6×1.2 − 0.8×(−1.6)", 16, S.GREY, False, True), L("     = 0.72 + 1.28 = 2  ✓", 16, S.GREY, False, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.058)

def touch_base(a):
    con_line(a)
    for c in [0.5, 1.0, 1.5]: contour(a, c, col=S.NAVY_M, lw=1.5)
    contour(a, 2.0, col=S.NAVY, lw=3.5)
    a.scatter(*W, s=420, marker="*", color=S.RED, edgecolors="white", linewidths=1.5, zorder=9)

def sc_grads(fig, p):
    a = w_ax(fig); touch_base(a)
    if p > 0.1: arrow(a, W + OFF, GF, S.NAVY, scale=0.45 * ease(seg(p, 0.1, 0.35)), label="∇f" if p > 0.35 else None, off=(0.03, -0.18))
    if p > 0.35: arrow(a, W - OFF, GG, AMBER, scale=0.45 * ease(seg(p, 0.35, 0.6)), label="∇g" if p > 0.6 else None, off=(0.05, 0.05))
    rows = [L("f = ½‖w‖²  (the bowl)", 17, S.NAVY), L("g = 0.6w₁ − 0.8w₂  (the rule)", 17, AMBER), L("")]
    if p > 0.1: rows.append(L("∇f = w = (1.2, −1.6)", 19, S.NAVY, True, True))
    if p > 0.35: rows.append(L("∇g = (0.6, −0.8)", 19, AMBER, True, True))
    if p > 0.62: rows += [L(""), L("Same direction: parallel.", 19, S.RED, True), L("(arrows drawn at 45 % length)", 14, S.GREY)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06)

def sc_lambda(fig, p):
    a = w_ax(fig); touch_base(a)
    arrow(a, W + OFF, GF, S.NAVY, scale=0.45, label="∇f", off=(0.03, -0.18))
    k = 1 + ease(seg(p, 0.1, 0.45))
    arrow(a, W - OFF, GG, AMBER, scale=0.45 * k, lw=4, label="2 × ∇g" if p > 0.45 else "∇g", off=(-0.62, -0.02))
    rows = [L("∇f = λ × ∇g", 22, S.NAVY, True, True), L(""),
            L("(1.2, −1.6) = λ × (0.6, −0.8)", 18, S.NAVY, False, True)]
    if p > 0.45: rows += [L("1.2 ÷ 0.6 = 2;  −1.6 ÷ −0.8 = 2", 17, S.NAVY, False, True), L(""), L("λ = 2", 30, S.RED, True, True)]
    if p > 0.6: rows += [L(""), L("λ (lambda) = Lagrange multiplier:", 16, S.GREY), L("how hard the rule pushes on w.", 16, S.GREY)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.058)

def sc_alphas(fig, p):
    a = data_ax(fig)
    k = int(np.clip(seg(p, 0.1, 0.6) * 3 + 0.999, 0, 3)) if p > 0.1 else 0
    labs = [f"α = {ALPHA_VAL[i]:g}" if i < k else None for i in range(3)]
    flowers(a, dim=(2,) if k >= 3 else (), alpha_lab=labs)
    rows = [L("one α per flower's rule:", 17, S.GREY)]
    if k >= 1: rows.append(L("A: α = 2  (tight: f(A) = −1)", 17, S.NAVY, True, True))
    if k >= 2: rows.append(L("B: α = 2  (tight: f(B) = +1)", 17, AMBER, True, True))
    if k >= 3: rows.append(L(f"C: α = 0  (f(C) = {neg(T2['f'][2])}: free)", 17, S.GREY, True, True))
    if p > 0.62: rows += [L(""), L("Only flowers on the edge push:", 18, S.NAVY, True), L("they are the support vectors.", 18, S.RED, True),
                          L("Our λ = 2 is their α.", 18, S.NAVY)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06); kinds(fig)

def sc_w(fig, p):
    a = data_ax(fig); flowers(a, dim=(2,), alpha_lab=[f"α = {v:g}" for v in ALPHA_VAL]); ring(a, P[:2])
    rows = [L("w = Σ αᵢ yᵢ xᵢ", 22, S.NAVY, True, True), L("")]
    if p > 0.1: rows.append(L("  2 × (+1) × (5.5, 2.3)", 18, AMBER, True, True))
    if p > 0.25: rows.append(L("+ 2 × (−1) × (4.9, 3.1)", 18, S.NAVY, True, True))
    if p > 0.4: rows.append(L("+ 0 × (−1) × (5.0, 3.6)", 18, S.GREY, True, True))
    if p > 0.55: rows += [L("= (11.0 − 9.8, 4.6 − 6.2)", 18, S.NAVY, False, True), L("= (1.2, −1.6)", 22, S.RED, True, True)]
    if p > 0.65: rows += [L(""), L("The same w* as the touch point.", 17, S.NAVY, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.06); kinds(fig)

def sc_street(fig, p):
    a = data_ax(fig); g = ease(seg(p, 0.1, 0.4)); street(a, g)
    flowers(a, dim=(2,), alpha_lab=[f"α = {v:g}" for v in ALPHA_VAL]); ring(a, P[:2])
    rows = [L("b = 1 − w·x(B)", 19, S.NAVY, True, True), L("  = 1 − (6.60 − 3.68) = −1.92", 17, S.NAVY, False, True)]
    if p > 0.3: rows += [L("width = 2 ÷ ‖w‖ = 2 ÷ 2 = 1.0 cm", 18, S.NAVY, True, True)]
    if p > 0.5: rows += [L(""), L("scikit-learn SVC, C = 10⁶:", 16, S.GREY),
                         L("dual_coef_ = (−2, 2)", 18, S.NAVY, True, True), L("coef_ = (1.2, −1.6)", 18, S.NAVY, True, True),
                         L("intercept_ = −1.92", 18, S.NAVY, True, True), L("same numbers ✓", 19, S.NAVY, True)]
    panel(fig, rows, x=0.60, y0=0.72, dy=0.058); kinds(fig)

CHAIN = [("3 flowers", "A, B, C"), ("rules", "y(w·x + b) ≥ 1"), ("w-plane", "one red line"), ("grow", "circles of ½‖w‖²"),
         ("touch", "w* = (1.2, −1.6)"), ("λ = 2", "∇f = λ ∇g"), ("α", "2, 2, 0"), ("street", "1.0 cm")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.104; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.25: break
        x = 0.03 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.RED if word.startswith("λ") else S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=18, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=12.5, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=18, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "Only the flowers on the street's edge get α > 0: the support vectors.", ha="center", fontsize=19,
                 color=S.NAVY, fontweight="bold")

DRAW = {"flowers": sc_flowers, "rules": sc_rules, "add": sc_add, "plane": sc_plane, "grow": sc_grow, "touch": sc_touch,
        "grads": sc_grads, "lambda": sc_lambda, "alphas": sc_alphas, "w": sc_w, "street": sc_street, "summary": sc_summary}
ANIM = Anim(SCENES, DRAW, FOOT, "2-17-lagrange-multiplier")

def numbers():
    Lx = ["2-17 Lagrange multiplier animation: numbers on screen (recomputed here with scikit-learn and checked against numbers_b.json, v2 -> L17)", "",
          "Data: three real iris flowers (scikit-learn iris, 1-based rows 10, 54, 5), sepal length and width in cm:",
          f"  A = {tuple(P[0])} setosa y = -1;  B = {tuple(P[1])} versicolor y = +1;  C = {tuple(P[2])} setosa y = -1", "",
          "Hard-margin SVM: minimise 1/2 ||w||^2 subject to y_i (w.x_i + b) >= 1 for i = A, B, C.",
          "Add the rules of A and B: (B - A).w >= 2, i.e. 0.6 w1 - 0.8 w2 >= 2  (b cancels).",
          "Contours of 1/2||w||^2 are circles of radius sqrt(2c): c = 0.5 -> 1.00, c = 1 -> 1.41, c = 1.5 -> 1.73, c = 2 -> 2.00.",
          f"Touch point: w* = 2 (B - A) / |B - A|^2 = ({W[0]:.4f}, {W[1]:.4f});  1/2||w*||^2 = {HALF:.4f}",
          f"Gradients at w*: grad f = w* = ({GF[0]:.2f}, {GF[1]:.2f});  grad g = ({GG[0]:.2f}, {GG[1]:.2f});  lambda = 1.2/0.6 = -1.6/-0.8 = {ALPHA:g}",
          f"Dual: alpha_A = alpha_B = 2/|B - A|^2 = {ALPHA:g}, alpha_C = 0;  dual value 2*alpha - 1/2 alpha^2 |B-A|^2 = {T2['dual']} = primal 1/2||w||^2 = {T2['half_w2']}",
          f"w = sum alpha_i y_i x_i = 2*(5.5, 2.3) - 2*(4.9, 3.1) + 0*(5.0, 3.6) = ({W[0]:.2f}, {W[1]:.2f})",
          f"b = 1 - w.x_B = 1 - {W @ P[1]:.2f} = {B:.4f};  f(A) = {F[0]:.4f}, f(B) = {F[1]:.4f}, f(C) = {F[2]:.4f}",
          f"Street width = 2/||w|| = 2/{np.linalg.norm(W):.4f} = {WIDTH:.4f} cm",
          f"scikit-learn SVC(kernel='linear', C=1e6): support_ = {sk.support_.tolist()}, dual_coef_ = {np.round(sk.dual_coef_[0], 4).tolist()}, "
          f"coef_ = {np.round(sk.coef_[0], 4).tolist()}, intercept_ = {sk.intercept_[0]:.4f}"]
    out = os.path.join(OUT, "2-17-lagrange-multiplier-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    ANIM.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["add", "grow", "touch", "lambda", "alphas", "street"], numbers)
