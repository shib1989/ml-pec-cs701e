"""make_gd_animation_a.py — Lecture 10 animation: gradient descent fits a line to six real diabetes patients.

One example all the way through: six real patients from scikit-learn's diabetes data (BMI -> disease progression
one year later), x = BMI - 27.5 (BMI measured from the average), start theta_0 = theta_1 = 0, step size alpha = 0.02.
Steps: data, measure from the middle, start flat, errors, slopes of the cost, one step, repeat, the cost bowl,
the cost falls, the bottom; then a 5-second recap. Follows his SOP for teaching animations (19 Dec 2026) with the
ML override. Every number comes from numbers_a.json (make_numbers_a.py) and is re-checked here.

Usage: python3 make_gd_animation_a.py numbers | check | contact | cover | storyboard | video
Data: diabetes, Efron et al. (2004), via scikit-learn. Watermark: the lecturer's own photo.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from anim_base_a import S, plt, Anim, panel, L, ease, seg, OUT, MONO
from matplotlib.patches import FancyBboxPatch

N = json.load(open(os.path.join(HERE, "numbers_a.json")))
L9, L10 = N["L9"], N["L10"]
BMI = np.array(L9["bmi"]); Y = np.array(L9["y"], float)
XBAR = L10["xbar"]; X = BMI - XBAR; ALPHA = L10["alpha"]
PATH = np.array(L10["path"])                          # (theta0, theta1, J) after 0..200 steps


# ---------- recompute and check every number on screen ----------
def J(t0, t1): return float((((t0 + t1 * X) - Y) ** 2).mean())
t0, t1, hist = 0.0, 0.0, [(0.0, 0.0, J(0, 0))]
for _ in range(200):
    e = (t0 + t1 * X) - Y
    t0, t1 = t0 - ALPHA * 2 * e.mean(), t1 - ALPHA * 2 * (e * X).mean()
    hist.append((t0, t1, J(t0, t1)))
H = np.array(hist)
assert np.allclose(H, PATH, atol=0.01), "path differs from numbers_a.json"
E0 = (0 + 0 * X) - Y                                   # errors of the flat start line
G0, G1 = 2 * E0.mean(), 2 * (E0 * X).mean()
assert [round(G0, 2), round(G1, 2)] == L10["grad1"] == [-339.0, -586.03]
assert round(J(0, 0), 1) == L10["J0"] == 32130.8 and round(float((X * Y).sum()), 1) == 1758.1
T1 = (H[1, 0], H[1, 1]); assert (round(T1[0], 2), round(T1[1], 2)) == (6.78, 11.72)
EX = L10["ne"]; assert abs(H[200, 0] - EX["t0c"]) < 0.1 and abs(H[200, 1] - EX["t1"]) < 1e-3
assert round(XBAR - 0, 1) == 27.5 and X.round(1).tolist() == [-7.3, -4.5, -1.8, 1.5, 4.5, 7.6]
SHOW_J = {k: H[k, 2] for k in (0, 1, 2, 3, 10, 25, 50, 100, 200)}

# ---------- drawing helpers ----------
PLOT = (0.07, 0.12, 0.44, 0.54)
def data_ax(fig, centred=False):
    a = fig.add_axes(PLOT)
    a.set_xlim(18, 37); a.set_ylim(-20, 300); a.grid(color=S.LIGHT, lw=1)
    a.set_xlabel("BMI (body mass index)", fontsize=14); a.set_ylabel("disease progression (y)", fontsize=14)
    a.tick_params(labelsize=12)
    if centred:
        sec = a.secondary_xaxis("top", functions=(lambda b: b - XBAR, lambda x: x + XBAR))
        sec.set_xlabel("x = BMI − 27.5", fontsize=13, color=S.RED, labelpad=2); sec.tick_params(labelsize=12, colors=S.RED)
    return a

def draw_line(a, t0, t1, col=S.NAVY, lw=4, alpha=1.0):
    bb = np.array([18, 37]); a.plot(bb, t0 + t1 * (bb - XBAR), color=col, lw=lw, alpha=alpha, zorder=3)

def draw_points(a, n=6, hot=()):
    for i in range(n):
        a.scatter([BMI[i]], [Y[i]], s=190, color=S.NAVY, edgecolors=S.RED if i in hot else "white", linewidths=3 if i in hot else 1.5, zorder=5)
        a.text(BMI[i] - 0.35, Y[i] + 13, str(i + 1), fontsize=13, fontweight="bold", color=S.NAVY, ha="center", zorder=6)

def draw_errors(a, t0, t1, labels=False, upto=6):
    for i in range(upto):
        p = t0 + t1 * X[i]
        a.plot([BMI[i], BMI[i]], [Y[i], p], color=S.RED, lw=3, zorder=4)
        if labels:
            a.text(BMI[i] + 0.3, (Y[i] + p) / 2, f"{p - Y[i]:+.0f}", fontsize=13, color=S.RED, fontweight="bold", va="center")

def cost_box(fig, k, x=0.56, y=0.13):
    fig.patches.append(FancyBboxPatch((x, y), 0.40, 0.10, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor=S.LIGHT, edgecolor="none"))
    fig.text(x + 0.02, y + 0.05, f"after step {k}:", fontsize=16, color=S.NAVY, va="center")
    fig.text(x + 0.19, y + 0.05, f"J = {H[k, 2]:,.1f}", fontsize=21, color=S.NAVY, fontweight="bold", va="center", family=MONO)

def theta_txt(k): return f"θ₀ = {H[k, 0]:.2f}   θ₁ = {H[k, 1]:.3f}"

# ---------- scenes ----------
def sc_data(fig, p):
    a = data_ax(fig); n = int(np.clip(p * 1.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    draw_points(a, n, hot=(n - 1,) if p < 0.62 else ())
    rows = [L("patient   BMI   progression y", 15, S.GREY, mono=True)]
    for i in range(n):
        rows.append(L(f"{i + 1:>5}    {BMI[i]:>4.1f}   {int(Y[i]):>6}", 17, S.RED if (i == n - 1 and p < 0.62) else S.NAVY, mono=True))
    panel(fig, rows, x=0.58, y0=0.72, dy=0.05)
    if p > 0.66:
        fig.text(0.58, 0.25, "Goal: one straight line", fontsize=19, color=S.NAVY, fontweight="bold")
        fig.text(0.58, 0.19, "that passes close to all six.", fontsize=19, color=S.NAVY)

def sc_centre(fig, p):
    a = data_ax(fig, centred=p > 0.3); draw_points(a)
    a.axvline(XBAR, color=S.RED, ls="--", lw=2.5, alpha=ease(seg(p, 0.1, 0.3)))
    panel(fig, [L("Average BMI of the six = 27.5", 18, S.NAVY, True), L(""),
                L("x = BMI − 27.5", 20, S.RED, True, True), L("")], x=0.58, y0=0.72)
    if p > 0.35:
        panel(fig, [L("patient" + "".join(f"{i + 1:>6}" for i in range(6)), 15, S.GREY, mono=True),
                    L("x      " + "".join(f"{v:>6.1f}" for v in X), 15, S.NAVY, True, True)], x=0.56, y0=0.50, dy=0.05)
    if p > 0.6:
        fig.text(0.58, 0.27, "Same line, easier numbers:", fontsize=17, color=S.NAVY, fontweight="bold")
        fig.text(0.58, 0.21, "ŷ = θ₀ + θ₁ · x", fontsize=22, color=S.NAVY, fontweight="bold", family=MONO)
        fig.text(0.58, 0.15, "θ₀ = height at BMI 27.5,  θ₁ = slope", fontsize=15, color=S.GREY)

def sc_start(fig, p):
    a = data_ax(fig, True); draw_points(a); draw_line(a, 0, 0, col=S.RED)
    panel(fig, [L("Start with a flat guess:", 18, S.NAVY, True), L("θ₀ = 0,  θ₁ = 0", 20, S.RED, True, True),
                L("so ŷ = 0 for every patient.", 17)], x=0.58, y0=0.72)
    if p > 0.45:
        panel(fig, [L("Very wrong, on purpose:", 17, S.NAVY, True), L("we watch it improve.", 17)], x=0.58, y0=0.47)
    if p > 0.3: cost_box(fig, 0, x=0.58)

def sc_errors(fig, p):
    a = data_ax(fig, True); n = int(np.clip(p * 1.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    draw_points(a); draw_line(a, 0, 0, col=S.RED); draw_errors(a, 0, 0, labels=True, upto=n)
    panel(fig, [L("error e = ŷ − y", 19, S.NAVY, True, True), L("")] +
               [L(f"patient {i + 1}:  0 − {int(Y[i]):>3} = {E0[i]:+.0f}", 15, S.RED if i == n - 1 and p < 0.62 else S.NAVY, False, True) for i in range(n)],
          x=0.58, y0=0.72, dy=0.05)
    if p > 0.66:
        fig.text(0.58, 0.20, "All errors negative:", fontsize=17, color=S.NAVY, fontweight="bold")
        fig.text(0.58, 0.14, "the line is far too low.", fontsize=17, color=S.NAVY)

def sc_grad(fig, p):
    a = data_ax(fig, True); draw_points(a); draw_line(a, 0, 0, col=S.RED); draw_errors(a, 0, 0)
    rows = [L("Which way is downhill?", 19, S.NAVY, True), L(""),
            L("slope for θ₀ = 2 × mean(e)", 15, S.NAVY, False, True),
            L(f"  = 2 × (−1017 ÷ 6) = {G0:.1f}", 15, S.NAVY, True, True)]
    if p > 0.4:
        rows += [L(""), L("slope for θ₁ = 2 × mean(e · x)", 15, S.NAVY, False, True),
                 L(f"  = 2 × (−1758.1 ÷ 6) = {G1:.2f}", 15, S.NAVY, True, True)]
    panel(fig, rows, x=0.56, y0=0.72, dy=0.052)
    if p > 0.72:
        fig.text(0.56, 0.20, "Both slopes negative →", fontsize=18, color=S.NAVY, fontweight="bold")
        fig.text(0.56, 0.14, "make both θ bigger.", fontsize=18, color=S.NAVY, fontweight="bold")

def sc_step(fig, p):
    q = ease(seg(p, 0.35, 0.7)); a = data_ax(fig, True); draw_points(a)
    draw_line(a, 0, 0, col=S.GREY, lw=2, alpha=0.5)
    c0, c1 = T1[0] * q, T1[1] * q; draw_line(a, c0, c1, col=S.RED); draw_errors(a, c0, c1)
    panel(fig, [L("new θ = old θ − α × slope", 18, S.NAVY, True, True), L("α (alpha) = 0.02, the step size", 15, S.GREY), L(""),
                L(f"θ₀ = 0 − 0.02 × ({G0:.1f}) = {T1[0]:.2f}", 15, S.NAVY, True, True),
                L(f"θ₁ = 0 − 0.02 × ({G1:.2f}) = {T1[1]:.2f}", 15, S.NAVY, True, True)], x=0.56, y0=0.72, dy=0.055)
    if p > 0.7:
        fig.text(0.56, 0.31, "The line tilts up: the cost falls.", fontsize=17, color=S.NAVY, fontweight="bold")
        cost_box(fig, 1, x=0.56)

KREP = 25
def sc_repeat(fig, p):
    k = int(round(1 + ease(seg(p, 0.05, 0.8)) * (KREP - 1))); a = data_ax(fig, True); draw_points(a)
    for j in range(1, k): draw_line(a, H[j, 0], H[j, 1], col=S.NAVY_T, lw=1.5)
    draw_line(a, H[k, 0], H[k, 1], col=S.RED); draw_errors(a, H[k, 0], H[k, 1])
    panel(fig, [L("Repeat: errors → slopes → step", 18, S.NAVY, True), L(""),
                L(f"step {k:>3}", 18, S.RED, True, True), L(theta_txt(k), 16, S.NAVY, True, True)], x=0.56, y0=0.72)
    rows = [L("step     θ₀        J", 15, S.GREY, mono=True)]
    for s_ in (1, 2, 3, 10, 25):
        if s_ <= k: rows.append(L(f"{s_:>4}  {H[s_, 0]:>7.2f}  {H[s_, 2]:>9,.1f}", 15, S.NAVY, False, True))
    panel(fig, rows, x=0.56, y0=0.44, dy=0.048)

def sc_bowl(fig, p):
    a = fig.add_axes((0.08, 0.13, 0.42, 0.58))
    g0, g1 = np.meshgrid(np.linspace(-20, 220, 160), np.linspace(-6, 26, 160))
    JJ = (((g0[..., None] + g1[..., None] * X) - Y) ** 2).mean(-1)
    a.contour(g0, g1, JJ, levels=[200, 1000, 3000, 6000, 10000, 15000, 22000, 30000, 40000], colors=S.NAVY_M, linewidths=1.3)
    k = int(round(ease(seg(p, 0.1, 0.8)) * 200))
    a.plot(H[:k + 1, 0], H[:k + 1, 1], color=S.RED, lw=2.5, zorder=4)
    sel = [j for j in (0, 1, 2, 3, 10, 25, 50, 100, 200) if j <= k]
    a.scatter(H[sel, 0], H[sel, 1], s=70, color=S.RED, zorder=5)
    a.scatter([EX["t0c"]], [EX["t1"]], s=420, marker="*", color=S.NAVY, zorder=6)
    a.set_xlabel("θ₀ (height at BMI 27.5)", fontsize=14); a.set_ylabel("θ₁ (slope)", fontsize=14); a.tick_params(labelsize=12)
    a.set_xlim(-20, 220); a.set_ylim(-6, 26)
    panel(fig, [L("Each ring = one cost level.", 18, S.NAVY, True), L("Centre (star) = the lowest cost.", 17), L(""),
                L(f"step {k:>3}: " + theta_txt(k), 15, S.RED, True, True)], x=0.56, y0=0.72)
    if p > 0.5:
        panel(fig, [L("Step 1 fixes the slope at once;", 16), L("then θ₀ climbs, slower each time,", 16),
                    L("because the slope near the bottom", 16), L("is gentle.", 16)], x=0.56, y0=0.42)

def sc_cost(fig, p):
    a = fig.add_axes((0.09, 0.13, 0.42, 0.58)); k = int(round(ease(seg(p, 0.05, 0.6)) * 200))
    a.plot(range(k + 1), H[:k + 1, 2], color=S.NAVY, lw=4)
    a.set_xlim(0, 200); a.set_ylim(0, 34000); a.set_xlabel("step", fontsize=14); a.set_ylabel("cost J (MSE)", fontsize=14)
    a.tick_params(labelsize=12); a.grid(color=S.LIGHT)
    rows = [L("step       J", 16, S.GREY, mono=True)]
    for s_ in (0, 1, 10, 50, 100, 200):
        if s_ <= k:
            a.scatter([s_], [H[s_, 2]], s=80, color=S.RED, zorder=5)
            rows.append(L(f"{s_:>4}  {H[s_, 2]:>10,.1f}", 17, S.NAVY, True, True))
    panel(fig, rows, x=0.58, y0=0.72, dy=0.05)
    if p > 0.65:
        fig.text(0.58, 0.22, "Big drops first, tiny drops near", fontsize=17, color=S.NAVY, fontweight="bold")
        fig.text(0.58, 0.16, "the bottom: time to stop.", fontsize=17, color=S.NAVY, fontweight="bold")

def sc_bottom(fig, p):
    a = data_ax(fig, True); draw_points(a); draw_line(a, H[200, 0], H[200, 1], col=S.NAVY); draw_errors(a, H[200, 0], H[200, 1])
    panel(fig, [L("After 200 steps:", 18, S.NAVY, True), L(theta_txt(200), 16, S.NAVY, True, True), L(""),
                L("Exact answer (normal equation):", 16, S.GREY), L(f"θ₀ = {EX['t0c']:.2f}   θ₁ = {EX['t1']:.3f}", 16, S.GREY, True, True)],
          x=0.56, y0=0.72)
    if p > 0.45:
        fig.text(0.56, 0.33, "In BMI units:", fontsize=17, color=S.NAVY)
        fig.text(0.56, 0.27, f"ŷ = {EX['t0raw']} + {EX['t1']} × BMI", fontsize=20, color=S.NAVY, fontweight="bold", family=MONO)
        cost_box(fig, 200, x=0.56)

CHAIN = [("data", "6 patients"), ("centre", "x = BMI − 27.5"), ("start", "θ = 0, 0"), ("errors", "ŷ − y"),
         ("slopes", "−339, −586"), ("step", "α = 0.02"), ("repeat", "200 times"), ("bottom", "J = 120.2")]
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
        fig.text(0.5, 0.25, "Measure the errors, find the downhill direction, take a small step, repeat.",
                 ha="center", fontsize=19, color=S.NAVY, fontweight="bold")

SCENES = [
    ("data", 7, "Data", "Six real patients: BMI and disease progression", "training data (x, y): scikit-learn diabetes data, 6 of 442 patients"),
    ("centre", 7, "Centre", "Measure BMI from the middle: easier steps", "centring: x = BMI − mean(BMI) = BMI − 27.5"),
    ("start", 6, "Start", "Start with a flat line at zero", "initialisation: θ₀ = 0, θ₁ = 0;  cost J = mean squared error"),
    ("errors", 8, "Errors", "How far is the line from each patient?", "residual e = ŷ − y for each of the 6 patients"),
    ("grad", 9, "Slopes", "Which way is downhill for each number?", "gradient: ∂J/∂θ₀ = 2·mean(e),  ∂J/∂θ₁ = 2·mean(e·x)"),
    ("step", 8, "Step", "Take one small step downhill", "update rule: θ ← θ − α · gradient,  α (alpha) = learning rate"),
    ("repeat", 9, "Repeat", "Do it again: the line climbs towards the points", "iterations of gradient descent (steps 1 to 25)"),
    ("bowl", 9, "Bowl", "Seen from above: walking down into the bowl", "cost surface J(θ₀, θ₁): contour lines, path of 200 steps"),
    ("cost", 8, "Cost falls", "The cost falls fast, then slowly", "convergence: J after each step"),
    ("bottom", 8, "Bottom", "At the bottom: the best line for the six", "converged: matches the exact (normal-equation) answer"),
    ("summary", 5, "", "Errors, slopes, step, repeat: that is gradient descent", "data → centre → start → errors → slopes → step → repeat → bottom"),
]
DRAW = {"data": sc_data, "centre": sc_centre, "start": sc_start, "errors": sc_errors, "grad": sc_grad, "step": sc_step,
        "repeat": sc_repeat, "bowl": sc_bowl, "cost": sc_cost, "bottom": sc_bottom, "summary": sc_summary}
A = Anim(SCENES, DRAW, "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 10 · SKF", "2-10-gradient-descent")

def numbers():
    Lx = ["2-10 gradient descent animation: numbers on screen (recomputed by make_gd_animation_a.py numbers)", "",
          "Six real patients (scikit-learn diabetes, rows " + str(L9["rows"]) + "):",
          "  BMI: " + str(BMI.tolist()), "  y:   " + str(Y.astype(int).tolist()),
          f"  mean BMI = {XBAR};  x = BMI - 27.5 = {X.round(1).tolist()}",
          f"  sum y = {Y.sum():.0f};  sum x*y = {(X * Y).sum():.1f}", "",
          f"Start theta0 = 0, theta1 = 0:  errors e = {E0.astype(int).tolist()};  J = {H[0, 2]:,.1f}",
          f"Slopes: dJ/dtheta0 = 2*mean(e) = {G0:.2f};  dJ/dtheta1 = 2*mean(e*x) = {G1:.2f}",
          f"Step 1 (alpha = {ALPHA}): theta0 = {H[1, 0]:.2f}, theta1 = {H[1, 1]:.3f}, J = {H[1, 2]:,.1f}", ""]
    for k in (2, 3, 10, 25, 50, 100, 200): Lx.append(f"  step {k:>3}: theta0 = {H[k, 0]:.2f}, theta1 = {H[k, 1]:.3f}, J = {H[k, 2]:,.1f}")
    Lx += ["", f"Exact (normal equation): theta0 (at BMI 27.5) = {EX['t0c']}, theta1 = {EX['t1']}, J = {EX['J']};  in BMI units y-hat = {EX['t0raw']} + {EX['t1']} x BMI",
           f"Length {A.TOTAL} s, {len(A.STEPS)} steps + 5 s recap"]
    out = os.path.join(OUT, "2-10-gradient-descent-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["data", "errors", "step", "repeat", "bowl", "bottom"], numbers)
