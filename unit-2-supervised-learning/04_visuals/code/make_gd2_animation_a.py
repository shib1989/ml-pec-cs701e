"""make_gd2_animation_a.py — Lecture 10 animation (v2): gradient descent seen in TWO spaces at once.

LEFT: weight space. Each point is one line (θ₀, θ₁); rings are equal cost J (MSE). The current line is a red dot
walking downhill. RIGHT: data space. The six real patients and the same current line. Both move together, step by
step; the cost J is printed under both. Ends at the exact (normal-equation) answer, then shows a step size that is
too big (α = 0.04: zig-zag, cost grows) and one that is too small (α = 0.002: crawls).

One example all the way through: the same six real diabetes patients as Lectures 9 and 10 (scikit-learn diabetes,
BMI -> disease progression), x = BMI − 27.5, start θ₀ = θ₁ = 0, α = 0.02. Every number comes from numbers_a.json
(make_numbers_a.py) and is re-checked here. Follows his SOP for teaching animations (19 Dec 2026), ML override.

Usage: python3 make_gd2_animation_a.py numbers | check | contact | cover | storyboard | video
Data: diabetes, Efron et al. (2004), via scikit-learn. Watermark: the lecturer's own photo.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from anim_base_a import S, plt, Anim, ease, seg, OUT, MONO
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

N = json.load(open(os.path.join(HERE, "numbers_a.json")))
L9, L10 = N["L9"], N["L10"]
BMI = np.array(L9["bmi"]); Y = np.array(L9["y"], float)
XBAR = L10["xbar"]; X = BMI - XBAR

# ---------- recompute and check every number on screen ----------
def J(t0, t1): return float((((t0 + t1 * X) - Y) ** 2).mean())
def gd(alpha, n):
    t0, t1, h = 0.0, 0.0, [(0.0, 0.0, J(0, 0), 0.0, 0.0)]
    for _ in range(n):
        e = (t0 + t1 * X) - Y; g0, g1 = 2 * e.mean(), 2 * (e * X).mean()
        t0, t1 = t0 - alpha * g0, t1 - alpha * g1
        h.append((t0, t1, J(t0, t1), g0, g1))
    return np.array(h)
H = gd(0.02, 200); HB = gd(0.04, 30); HS = gd(0.002, 30)
assert np.allclose(H[:, :3], np.array(L10["path"]), atol=0.01)
assert np.allclose(HB[:, :3], np.array(L10["path_0.04"]), atol=0.01) and np.allclose(HS[:, :3], np.array(L10["path_0.002"]), atol=0.01)
assert [round(H[1, 3], 2), round(H[1, 4], 2)] == L10["grad1"] == [-339.0, -586.03]
assert round(J(0, 0), 1) == L10["J0"] == 32130.8 and (round(H[1, 0], 2), round(H[1, 1], 2)) == (6.78, 11.72)
EX = L10["ne"]; assert abs(H[200, 0] - EX["t0c"]) < 0.1 and abs(H[200, 1] - EX["t1"]) < 1e-3
THREE = L10["three_c"]                                   # L9's three lines, as (name, θ₀ at BMI 27.5, θ₁, J)
for nm, a, b, j in THREE: assert abs(J(a, b) - j) < 0.1
assert round(HB[30, 2], 1) == L10["lr"]["0.04"][-1] and round(HS[30, 2], 1) == L10["lr"]["0.002"][-1]
assert round(H[30, 2], 1) == L10["lr"]["0.02"][30]
assert HB[30, 2] > HB[0, 2] and HB[6, 2] < HB[0, 2]       # too big: falls a little, then grows

# ---------- layout ----------
LEFT = (0.065, 0.215, 0.39, 0.475); RIGHT = (0.565, 0.215, 0.39, 0.475)
BOX = dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.88)
G0, G1 = np.meshgrid(np.linspace(-25, 225, 170), np.linspace(-8, 28, 170))
JJ = (((G0[..., None] + G1[..., None] * X) - Y) ** 2).mean(-1)
LEVELS = [300, 1500, 4000, 8000, 14000, 22000, 32000, 44000]
GB0, GB1 = np.meshgrid(np.linspace(-25, 225, 170), np.linspace(-70, 80, 170))
JJB = (((GB0[..., None] + GB1[..., None] * X) - Y) ** 2).mean(-1)
LEVELS_B = [1500, 8000, 22000, 44000, 80000, 130000]

def weight_ax(fig, rings=1.0, big=False, title="weight space: one dot = one line"):
    a = fig.add_axes(LEFT)
    if rings > 0:
        cs = a.contour(GB0 if big else G0, GB1 if big else G1, JJB if big else JJ, levels=LEVELS_B if big else LEVELS,
                       colors=S.NAVY_M, linewidths=1.3, alpha=rings)
        if rings > 0.6:
            a.clabel(cs, cs.levels[1::2], fmt=lambda v: f"{v:,.0f}", fontsize=12, inline=True)
    a.scatter([EX["t0c"]], [EX["t1"]], s=380, marker="*", color=S.NAVY, zorder=6, alpha=rings)
    a.set_xlim(-25, 225); a.set_ylim((-70, 80) if big else (-8, 28))
    a.set_xlabel("θ₀ (height of the line at BMI 27.5)", fontsize=14); a.set_ylabel("θ₁ (slope)", fontsize=14)
    a.tick_params(labelsize=12); a.grid(color=S.LIGHT, lw=0.8)
    fig.text(LEFT[0], LEFT[1] + LEFT[3] + 0.015, title, fontsize=17, color=S.NAVY, fontweight="bold")
    return a

def data_ax(fig, title="data space: the six patients and the line"):
    a = fig.add_axes(RIGHT)
    a.set_xlim(18, 37); a.set_ylim(-20, 300); a.grid(color=S.LIGHT, lw=0.8)
    a.set_xlabel("BMI (body mass index)", fontsize=14); a.set_ylabel("disease progression y", fontsize=14)
    a.tick_params(labelsize=12); a.axvline(XBAR, color=S.GREY, ls=":", lw=1.5)
    a.text(XBAR + 0.2, -12, "BMI 27.5", fontsize=12, color=S.GREY)
    fig.text(RIGHT[0], RIGHT[1] + RIGHT[3] + 0.015, title, fontsize=17, color=S.NAVY, fontweight="bold")
    return a

def points(a, n=6, alpha=1.0):
    a.scatter(BMI[:n], Y[:n], s=170, color=S.NAVY, edgecolors="white", linewidths=1.5, zorder=5, alpha=alpha)

def line(a, t0, t1, col=S.RED, lw=4, alpha=1.0, mark=True):
    bb = np.array([18, 37]); a.plot(bb, t0 + t1 * (bb - XBAR), color=col, lw=lw, alpha=alpha, zorder=4)
    if mark: a.scatter([XBAR], [t0], s=70, color=col, zorder=6, alpha=alpha)

def sticks(a, t0, t1):
    for i in range(6): a.plot([BMI[i], BMI[i]], [Y[i], t0 + t1 * X[i]], color=S.RED, lw=2.5, zorder=3)

def dot(a, t0, t1, col=S.RED, s=190):
    a.scatter([t0], [t1], s=s, color=col, edgecolors="white", linewidths=2, zorder=7)

def strip(fig, step, t0, t1, j, note=None, col=S.NAVY):
    fig.patches.append(FancyBboxPatch((0.065, 0.035), 0.665, 0.075, boxstyle="round,pad=0,rounding_size=0.012",
                                      transform=fig.transFigure, facecolor=S.LIGHT, edgecolor="none"))
    lab = "" if step is None else f"step {step}   "
    fig.text(0.08, 0.072, f"{lab}θ₀ = {t0:.2f}   θ₁ = {t1:.3f}", fontsize=16, color=S.NAVY, va="center", family=MONO)
    fig.text(0.49, 0.072, f"cost J = {j:,.1f}", fontsize=18, color=col, va="center", fontweight="bold", family=MONO)
    if note: fig.text(0.745, 0.072, note, fontsize=15, color=S.GREY, va="center")

def path(a, hh, k, col=S.RED):
    a.plot(hh[:k + 1, 0], hh[:k + 1, 1], color=col, lw=2.2, alpha=0.8, zorder=5)
    a.scatter(hh[:k, 0], hh[:k, 1], s=28, color=col, alpha=0.6, zorder=5)

# ---------- scenes ----------
def sc_two(fig, p):
    weight_ax(fig, rings=0)
    a = data_ax(fig); points(a, n=int(np.clip(p * 2, 0, 1) * 6 + 0.999) if p > 0.03 else 0)
    w = fig.axes[-2]
    if p > 0.45:
        w.text(100, 18, "Left: each dot\nis one line.", fontsize=17, color=S.NAVY, ha="center", fontweight="bold")
        w.text(100, 6, "Right: the same line\ndrawn on the data.", fontsize=17, color=S.NAVY, ha="center")

def sc_dots(fig, p):
    w = weight_ax(fig, rings=0); a = data_ax(fig); points(a)
    cols = [S.GREY, S.NAVY_M, S.NAVY]
    n = 1 + int(p * 3 - 0.001) if p > 0.05 else 0
    for k in range(min(n, 3)):
        nm, t0, t1, j = THREE[k]
        line(a, t0, t1, col=cols[k], lw=3.5, mark=False); dot(w, t0, t1, col=cols[k], s=160)
        off = [(-8, -3.2), (-8, 1.4), (14, -2.6)][k]
        w.text(t0 + off[0], t1 + off[1], f"{nm}\nJ = {j:,.1f}", fontsize=14, color=cols[k], fontweight="bold",
               ha="right" if off[0] < 0 else "left")

def sc_map(fig, p):
    w = weight_ax(fig, rings=ease(seg(p, 0.05, 0.5)) if p < 0.5 else 1.0); a = data_ax(fig); points(a)
    cols = [S.GREY, S.NAVY_M, S.NAVY]
    for k in range(3):
        nm, t0, t1, j = THREE[k]; line(a, t0, t1, col=cols[k], lw=3, mark=False, alpha=0.8); dot(w, t0, t1, col=cols[k], s=130)
    if p > 0.55:
        w.text(-18, 24.5, "rings = equal cost J\nstar = lowest cost", fontsize=16, color=S.NAVY, fontweight="bold", va="top", bbox=BOX)

def sc_start(fig, p):
    w = weight_ax(fig); a = data_ax(fig); points(a); line(a, 0, 0); dot(w, 0, 0)
    w.annotate("start (0, 0)", (0, 0), (30, -5), fontsize=16, color=S.RED, fontweight="bold",
               arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=2))
    if p > 0.25: strip(fig, 0, 0, 0, H[0, 2], "very wrong, on purpose", col=S.RED)

def sc_slope(fig, p):
    w = weight_ax(fig); a = data_ax(fig); points(a); line(a, 0, 0); dot(w, 0, 0)
    if p > 0.1: sticks(a, 0, 0)
    if p > 0.35:
        w.add_patch(FancyArrowPatch((0, 0), (H[1, 0], H[1, 1]), arrowstyle="-|>", mutation_scale=28, lw=3.5, color=S.RED, zorder=8))
        w.text(30, 7.0, f"slopes of J:\n∂J/∂θ₀ = {H[1, 3]:.1f}\n∂J/∂θ₁ = {H[1, 4]:.2f}", fontsize=15, color=S.NAVY, family=MONO, fontweight="bold", bbox=BOX)
    if p > 0.7:
        w.text(30, -6.0, "both negative → step up in both", fontsize=15, color=S.RED, fontweight="bold", bbox=BOX)
    strip(fig, 0, 0, 0, H[0, 2])

def sc_step1(fig, p):
    q = ease(seg(p, 0.15, 0.6)); c0, c1 = H[1, 0] * q, H[1, 1] * q
    w = weight_ax(fig); a = data_ax(fig); points(a)
    line(a, 0, 0, col=S.GREY, lw=2, alpha=0.5, mark=False); line(a, c0, c1); sticks(a, c0, c1)
    w.plot([0, c0], [0, c1], color=S.RED, lw=2.2); dot(w, c0, c1)
    w.text(30, 1.0, f"θ ← θ − α × slope,  α = 0.02\nθ₀ = 0 − 0.02 × ({H[1, 3]:.1f}) = {H[1, 0]:.2f}\nθ₁ = 0 − 0.02 × ({H[1, 4]:.2f}) = {H[1, 1]:.2f}",
           fontsize=14, color=S.NAVY, family=MONO, fontweight="bold", bbox=BOX)
    if p > 0.6: strip(fig, 1, H[1, 0], H[1, 1], H[1, 2], "slope fixed at once")
    else: strip(fig, 0, 0, 0, H[0, 2])

def sc_repeat(fig, p):
    k = int(round(1 + ease(seg(p, 0.05, 0.85)) * 24))
    w = weight_ax(fig); a = data_ax(fig); points(a)
    for j in range(1, k): line(a, H[j, 0], H[j, 1], col=S.RED_T, lw=1.5, mark=False)
    line(a, H[k, 0], H[k, 1]); sticks(a, H[k, 0], H[k, 1]); path(w, H, k); dot(w, H[k, 0], H[k, 1])
    strip(fig, k, H[k, 0], H[k, 1], H[k, 2], "dot slides right = line rises")

def sc_bottom(fig, p):
    k = int(round(25 + ease(seg(p, 0.05, 0.75)) * 175))
    w = weight_ax(fig); a = data_ax(fig); points(a)
    line(a, H[k, 0], H[k, 1], col=S.RED if k < 200 else S.NAVY); sticks(a, H[k, 0], H[k, 1]); path(w, H, k)
    dot(w, H[k, 0], H[k, 1], col=S.RED if k < 200 else S.NAVY)
    strip(fig, k, H[k, 0], H[k, 1], H[k, 2], "small steps near the bottom")

def sc_exact(fig, p):
    w = weight_ax(fig); a = data_ax(fig); points(a)
    line(a, H[200, 0], H[200, 1], col=S.NAVY); sticks(a, H[200, 0], H[200, 1]); path(w, H, 200, col=S.NAVY_M)
    dot(w, H[200, 0], H[200, 1], col=S.NAVY)
    txt = f"200 steps:  θ₀ = {H[200, 0]:.2f}, θ₁ = {H[200, 1]:.3f}"
    if p > 0.3: txt += f"\nexact:      θ₀ = {EX['t0c']:.2f}, θ₁ = {EX['t1']:.3f}"
    w.text(-18, 26.5, txt, fontsize=14, color=S.NAVY, family=MONO, fontweight="bold", va="top", bbox=BOX)
    if p > 0.55:
        a.text(18.6, 270, f"ŷ = {EX['t0raw']} + {EX['t1']} × BMI", fontsize=16, color=S.NAVY, fontweight="bold", family=MONO)
    strip(fig, 200, H[200, 0], H[200, 1], H[200, 2], f"exact best: J = {EX['J']}")

def sc_big(fig, p):
    k = int(round(ease(seg(p, 0.05, 0.85)) * 20))
    w = weight_ax(fig, big=True, title="weight space (zoomed out)"); a = data_ax(fig); points(a)
    line(a, HB[k, 0], HB[k, 1]); path(w, HB, k); dot(w, HB[k, 0], HB[k, 1])
    w.text(-18, 74, "α = 0.04: each step jumps past the valley", fontsize=15, color=S.RED, fontweight="bold", va="top", bbox=BOX)
    if p > 0.85: w.text(-18, -64, f"after 30 steps: J = {HB[30, 2]:,.1f}", fontsize=15, color=S.RED, fontweight="bold", bbox=BOX)
    strip(fig, k, HB[k, 0], HB[k, 1], HB[k, 2], "the line flips; J grows", col=S.RED)

def sc_small(fig, p):
    k = int(round(ease(seg(p, 0.05, 0.8)) * 30))
    w = weight_ax(fig); a = data_ax(fig); points(a)
    line(a, HS[k, 0], HS[k, 1]); sticks(a, HS[k, 0], HS[k, 1]); path(w, HS, k); dot(w, HS[k, 0], HS[k, 1])
    w.plot(H[:31, 0], H[:31, 1], color=S.NAVY, lw=2, ls="--", alpha=0.7)
    w.text(30, 26.5, f"after 30 steps:\nα = 0.002 (red): J = {HS[30, 2]:,.1f}\nα = 0.02 (dashes): J = {H[30, 2]:,.1f}", fontsize=14,
           color=S.NAVY, fontweight="bold", va="top", bbox=BOX)
    strip(fig, k, HS[k, 0], HS[k, 1], HS[k, 2], "tiny steps: crawls", col=S.RED)

CHAIN = [("one line", "= one dot"), ("rings", "equal cost J"), ("start", "θ = (0, 0)"), ("slopes", "−339, −586"),
         ("step", "α = 0.02"), ("repeat", "dot walks down"), ("bottom", "J = 120.2"), ("α", "too big / small")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.105; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.25: break
        x = 0.03 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=17, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=13, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=16, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "The dot walks downhill on the left; the line fits the data on the right. Same steps.",
                 ha="center", fontsize=19, color=S.NAVY, fontweight="bold")

SCENES = [
    ("two", 7, "Views", "Two pictures of the same line", "weight space (θ₀, θ₁)  and  data space (BMI, y): 6 real patients, x = BMI − 27.5"),
    ("dots", 9, "Line=dot", "Every line is one dot on the left", "a hypothesis = one point (θ₀, θ₁);  Lecture 9's three lines and their MSE"),
    ("map", 8, "Rings", "Join dots of equal cost: rings, like a contour map", "cost surface J(θ₀, θ₁) = MSE; contour lines; star = minimum"),
    ("start", 6, "Start", "Start with a flat line: the dot sits at (0, 0)", "initialisation θ₀ = 0, θ₁ = 0"),
    ("slope", 9, "Slopes", "The errors tell us which way is downhill", "gradient ∂J/∂θ₀ = 2·mean(e),  ∂J/∂θ₁ = 2·mean(e·x),  e = ŷ − y"),
    ("step1", 8, "Step 1", "One step: the dot moves, the line tilts", "update θ ← θ − α · gradient,  α (alpha) = 0.02"),
    ("repeat", 9, "Repeat", "Steps 2 to 25: walk down, the line climbs", "iterations of gradient descent"),
    ("bottom", 9, "Bottom", "Steps 25 to 200: smaller and smaller steps", "convergence: the gradient shrinks near the minimum"),
    ("exact", 7, "Exact", "The walk ends at the exact best line", "same answer as the normal equation (the one-step exact formula)"),
    ("big", 9, "Big α", "Too big a step: the dot zig-zags, the cost grows", "learning rate too large: divergence (α = 0.04)"),
    ("small", 8, "Small α", "Too small a step: the dot crawls", "learning rate too small: slow convergence (α = 0.002)"),
    ("summary", 5, "", "Left: walk down the cost. Right: the line fits. One process.", "line = dot → rings → start → slopes → step → repeat → bottom; choose α"),
]
DRAW = {"two": sc_two, "dots": sc_dots, "map": sc_map, "start": sc_start, "slope": sc_slope, "step1": sc_step1,
        "repeat": sc_repeat, "bottom": sc_bottom, "exact": sc_exact, "big": sc_big, "small": sc_small, "summary": sc_summary}
A = Anim(SCENES, DRAW, "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 10 · SKF", "2-10-gradient-descent-two-spaces")

def numbers():
    Lx = ["2-10 gradient descent in two spaces: numbers on screen (recomputed by make_gd2_animation_a.py numbers)", "",
          "Six real patients (scikit-learn diabetes, rows " + str(L9["rows"]) + "):",
          "  BMI: " + str(BMI.tolist()), "  y:   " + str(Y.astype(int).tolist()), f"  x = BMI - {XBAR} = {X.round(1).tolist()}", "",
          "Lecture 9's three lines as dots (theta0 = height at BMI 27.5, theta1 = slope, J):"]
    Lx += [f"  {nm:<16} ({a:.2f}, {b:.3f})  J = {j:,.1f}" for nm, a, b, j in THREE]
    Lx += ["", f"Start (0, 0): J = {H[0, 2]:,.1f};  slopes dJ/dtheta0 = {H[1, 3]:.2f}, dJ/dtheta1 = {H[1, 4]:.2f}",
           "alpha = 0.02:"]
    for k in (1, 2, 3, 10, 25, 50, 100, 200): Lx.append(f"  step {k:>3}: theta0 = {H[k, 0]:.2f}, theta1 = {H[k, 1]:.3f}, J = {H[k, 2]:,.1f}")
    Lx += [f"Exact (normal equation): theta0 = {EX['t0c']}, theta1 = {EX['t1']}, J = {EX['J']};  y-hat = {EX['t0raw']} + {EX['t1']} x BMI", "",
           "alpha = 0.04 (too big):"]
    for k in (1, 2, 3, 6, 10, 20, 30): Lx.append(f"  step {k:>3}: theta0 = {HB[k, 0]:.2f}, theta1 = {HB[k, 1]:.3f}, J = {HB[k, 2]:,.1f}")
    Lx += ["alpha = 0.002 (too small):"]
    for k in (1, 10, 30): Lx.append(f"  step {k:>3}: theta0 = {HS[k, 0]:.2f}, theta1 = {HS[k, 1]:.3f}, J = {HS[k, 2]:,.1f}")
    Lx += [f"  compare alpha = 0.02 at step 30: J = {H[30, 2]:,.1f}", "", f"Length {A.TOTAL} s, {len(A.STEPS)} steps + 5 s recap"]
    out = os.path.join(OUT, "2-10-gradient-descent-two-spaces-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["dots", "map", "step1", "repeat", "exact", "big"], numbers)
