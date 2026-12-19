"""make_figs_a.py — pictures for Machine Learning Unit 2, Lectures 9-14 (1920x1080, SKF style).

Each picture: a hook line on top (plain words, big), the formal term small underneath, a footer.
Every number comes from numbers_a.json (made by make_numbers_a.py).
Data: scikit-learn diabetes, breast cancer, iris; play-tennis table (Mitchell 1997, Table 3.2, a teaching example).
Run: python3 make_numbers_a.py && python3 make_figs_a.py
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/mnt/project-files/course-materials/machine-learning-v2/shared")
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from sklearn.datasets import load_diabetes, load_breast_cancer, load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

S.setup()
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "numbers_a.json")))
AMBER, TEAL = "#D97706", "#0F766E"
ONLY = sys.argv[1:]

def fig(title, sub, lec):
    f = plt.figure(figsize=S.FIGSIZE)
    S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 2 · Lecture {lec} · SKF")
    return f
def save(f, name):
    # keep x-axis labels clear of the footer line: lift any axes whose bottom is below 0.165 (top stays put)
    for a in f.axes:
        b = a.get_position()
        if a.get_xlabel() and b.y0 < 0.165:
            a.set_position([b.x0, 0.165, b.width, b.y1 - 0.165])
    S.save(f, os.path.join(OUT, name)); print("wrote", name)
def want(name): return not ONLY or any(o in name for o in ONLY)
def arrow(f, x1, x2, y, text=None, fs=18):
    f.add_artist(FancyArrowPatch((x1, y), (x2, y), transform=f.transFigure, arrowstyle="-|>", mutation_scale=40, lw=4, color=S.NAVY))
    if text: f.text((x1 + x2) / 2, y + 0.04, text, ha="center", fontsize=fs, color=S.NAVY, fontweight="bold")
def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=20, ec="none"):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", transform=f.transFigure, fc=fc, ec=ec, lw=2))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")
def legend_nr(f, x=0.70, y=0.80, a="navy = correct / kept", b="red = wrong / rejected"):
    f.text(x, y, "■ " + a, color=S.NAVY, fontsize=13, fontweight="bold")
    f.text(x, y - 0.035, "■ " + b, color=S.RED, fontsize=13, fontweight="bold")

# ================================ L9 ================================
L9 = N["L9"]; bmi = np.array(L9["bmi"]); y6 = np.array(L9["y"])
D = load_diabetes(scaled=False); BMI_ALL, Y_ALL = D.data[:, 2], D.target
F = L9["full"]
def six_ax(a, xlim=(18, 37), ylim=(40, 300)):
    a.set_xlim(*xlim); a.set_ylim(*ylim); a.grid(color=S.LIGHT, lw=1)
    a.set_xlabel("BMI (body mass index)"); a.set_ylabel("disease progression after 1 year")

if want("2-09-definition"):
    f = fig("Linear regression: one number in, one predicted number out", "input x = BMI;  output ŷ (y-hat) = predicted disease progression;  model = a straight line", 9)
    box(f, 0.04, 0.42, 0.20, 0.22, f"a new patient\nBMI = {L9['row0']['bmi']}", fc=S.LIGHT, tc=S.NAVY, fs=22)
    arrow(f, 0.25, 0.31, 0.53)
    a = f.add_axes((0.36, 0.16, 0.34, 0.60))
    a.scatter(BMI_ALL, Y_ALL, s=14, color=S.NAVY_T, label="442 real patients")
    xs = np.array([17, 43]); a.plot(xs, F["t0"] + F["t1"] * xs, color=S.NAVY, lw=4, label="learned line")
    xb = L9["row0"]["bmi"]; yb = L9["row0"]["pred"]
    a.plot([xb, xb], [0, yb], color=S.RED, ls="--", lw=2.5); a.plot([17, xb], [yb, yb], color=S.RED, ls="--", lw=2.5)
    a.scatter([xb], [yb], s=160, color=S.RED, zorder=5)
    a.set_xlim(17, 43); a.set_ylim(0, 360); a.set_xlabel("BMI"); a.set_ylabel("disease progression"); a.legend(loc="upper left", fontsize=13, frameon=False)
    a.set_title("linear regression", fontsize=18, color=S.NAVY)
    arrow(f, 0.72, 0.78, 0.53)
    box(f, 0.79, 0.42, 0.18, 0.22, f"predicted\nŷ = {yb}", fc=S.RED_T, tc=S.NAVY, fs=22)
    f.text(0.04, 0.33, f"Line learned from\n442 real patients:\nŷ = {F['t0']} + {F['t1']} × BMI", fontsize=15, color=S.NAVY, fontweight="bold", va="top", linespacing=1.5)
    save(f, "2-09-definition.png")

if want("2-09-six-patients"):
    f = fig("Six real patients: higher BMI, more disease progression", "data: (x, y) pairs; x = BMI (input), y = progression one year later (target)  ·  scikit-learn diabetes data", 9)
    f.text(0.05, 0.74, "patient   BMI (x)   progression (y)", fontsize=17, family="DejaVu Sans Mono", color=S.GREY)
    for i, (b, t) in enumerate(zip(bmi, y6)):
        f.text(0.05, 0.67 - i * 0.075, f"{i + 1:>5}     {b:>5.1f}     {int(t):>8}", fontsize=19, family="DejaVu Sans Mono", color=S.NAVY, fontweight="bold")
    f.text(0.05, 0.16, f"6 of the {F['n']} patients in the data,\nchosen to spread BMI from 20 to 35.", fontsize=15, color=S.GREY)
    a = f.add_axes((0.52, 0.14, 0.43, 0.64)); six_ax(a)
    a.scatter(bmi, y6, s=200, color=S.NAVY, zorder=4)
    for i, (b, t) in enumerate(zip(bmi, y6)): a.text(b + 0.3, t - 16, str(i + 1), fontsize=15, color=S.NAVY, fontweight="bold")
    save(f, "2-09-six-patients.png")

if want("2-09-residuals"):
    g = L9["guess"]
    f = fig("Error = predicted minus real, for every patient", "residual eᵢ = ŷᵢ − yᵢ;  guess line ŷ = 10 × BMI − 100 (θ₀ = −100, θ₁ = 10)", 9)
    a = f.add_axes((0.07, 0.13, 0.50, 0.65)); six_ax(a)
    xs = np.array([18, 37]); a.plot(xs, -100 + 10 * xs, color=S.NAVY, lw=3, label="guess line")
    for b, t, p, e in zip(bmi, y6, g["pred"], g["err"]):
        a.plot([b, b], [t, p], color=S.RED, lw=3)
        a.text(b + 0.35, (t + p) / 2, f"{e:+.0f}", color=S.RED, fontsize=16, fontweight="bold", va="center")
    a.scatter(bmi, y6, s=180, color=S.NAVY, zorder=4, label="real patient")
    a.legend(loc="upper left", fontsize=14, frameon=False)
    f.text(0.62, 0.72, "errors (red bars):", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.65, "  ".join(f"{e:+.0f}" for e in g["err"]), fontsize=18, color=S.RED, family="DejaVu Sans Mono", fontweight="bold")
    f.text(0.62, 0.55, "squared:", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.48, "  ".join(f"{s:.0f}" for s in g["sq"]), fontsize=18, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.62, 0.36, f"sum = {g['sum_sq']:.0f}", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.28, f"MSE = {g['sum_sq']:.0f} ÷ 6 = {g['mse']}", fontsize=24, color=S.NAVY, fontweight="bold")
    save(f, "2-09-residuals.png")

if want("2-09-three-lines"):
    f = fig("The best line has the smallest MSE", "mean squared error J(θ) for three lines on the same six patients", 9)
    cols = [S.GREY, S.RED, S.NAVY]
    for k, (name, t0, t1, m) in enumerate(L9["three"]):
        a = f.add_axes((0.07 + k * 0.315, 0.17, 0.26, 0.47)); six_ax(a)
        if k: a.set_ylabel("")
        xs = np.array([18, 37]); a.plot(xs, t0 + t1 * xs, color=cols[k], lw=4)
        for b, t in zip(bmi, y6): a.plot([b, b], [t, t0 + t1 * b], color=S.RED_M, lw=2)
        a.scatter(bmi, y6, s=110, color=S.NAVY, zorder=4)
        a.set_title(f"{name}\nŷ = {t0:g} + {t1:g} × BMI", fontsize=15, color=cols[k])
        f.text(0.07 + k * 0.315 + 0.13, 0.765, f"MSE = {m:,.1f}", ha="center", fontsize=22, fontweight="bold", color=cols[k])
    save(f, "2-09-three-lines.png")

if want("2-09-all-patients"):
    f = fig(f"On all {F['n']} patients the line is real, but the cloud is wide", f"LinearRegression on BMI alone: θ₁ = {F['t1']}, θ₀ = {F['t0']}, MSE = {F['mse']:,}", 9)
    a = f.add_axes((0.07, 0.13, 0.55, 0.65))
    a.scatter(BMI_ALL, Y_ALL, s=20, color=S.NAVY_M, alpha=0.7)
    xs = np.array([17, 43]); a.plot(xs, F["t0"] + F["t1"] * xs, color=S.NAVY, lw=4)
    a.set_xlabel("BMI"); a.set_ylabel("disease progression"); a.grid(color=S.LIGHT)
    f.text(0.66, 0.70, "Each +1 BMI adds", fontsize=19, color=S.NAVY); f.text(0.66, 0.63, f"about {F['t1']:.1f} points.", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.50, f"MSE {F['mse']:,} means a typical", fontsize=17, color=S.NAVY); f.text(0.66, 0.45, f"miss of about √{F['mse']:,.0f} ≈ {np.sqrt(F['mse']):.0f}.", fontsize=17, color=S.NAVY)
    f.text(0.66, 0.33, "BMI explains part of the story.", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.28, f"BMI + blood pressure: MSE {L9['two']['mse']:,}.", fontsize=17, color=S.NAVY)
    save(f, "2-09-all-patients.png")

if want("2-09-failure-typo"):
    T = L9["typo"]
    f = fig("One typing mistake drags the whole line", f"outlier: patient 5's BMI 32.0 typed as 3.2 (an example mistake);  least squares chases it", 9)
    for k in range(2):
        a = f.add_axes((0.07 + k * 0.47, 0.17, 0.40, 0.50)); six_ax(a, xlim=(0, 37))
        xx = bmi if k == 0 else np.array(T["bmi"])
        t = L9["best6"] if k == 0 else T["t"]
        xs = np.array([0, 37]); a.plot(xs, t[0] + t[1] * xs, color=S.NAVY if k == 0 else S.RED, lw=4)
        a.scatter(xx, y6, s=150, color=S.NAVY, zorder=4)
        if k: a.scatter([xx[4]], [y6[4]], s=420, facecolor="none", edgecolor=S.RED, lw=3, zorder=5); a.set_ylabel("")
        a.set_title(["clean data", "one BMI typed wrong"][k] + f":  slope θ₁ = {t[1]:.2f}", fontsize=19, fontweight="bold", color=S.NAVY if k == 0 else S.RED)
    f.text(0.07, 0.775, "Squaring makes one big error count a lot. Check the data for mistakes before fitting.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "2-09-failure-typo.png")

# ================================ L10 ================================
L10 = N["L10"]; xc = np.array(L10["xc"])
def J(t0, t1): return (((t0 + t1 * xc[:, None, None] if np.ndim(t0) else t0 + t1 * xc) - (y6[:, None, None] if np.ndim(t0) else y6)) ** 2).mean(0)
if want("2-10-bowl"):
    f = fig("The cost is a bowl: walk downhill to the bottom", "cost J(θ₁) with θ₀ = 169.5 held fixed;  the slope tells which way is down", 10)
    a = f.add_axes((0.10, 0.13, 0.52, 0.62))
    t1s = np.linspace(-10, 32, 300); js = [float((((169.5 + t * xc) - y6) ** 2).mean()) for t in t1s]
    a.plot(t1s, js, color=S.NAVY, lw=4)
    for tp, col in [(0.0, S.RED), (24.0, S.RED)]:
        jp = float((((169.5 + tp * xc) - y6) ** 2).mean()); sl = float((2 * ((169.5 + tp * xc) - y6) * xc).mean())
        xx = np.array([tp - 4, tp + 4]); a.plot(xx, jp + sl * (xx - tp), color=col, lw=3)
        a.scatter([tp], [jp], s=160, color=col, zorder=5)
        dx = 4 if sl < 0 else -4
        a.annotate("", xy=(tp + dx, jp - 250), xytext=(tp, jp - 250), arrowprops=dict(arrowstyle="-|>", color=S.NAVY, lw=3, mutation_scale=30))
        a.text(tp, jp + 650, f"slope {sl:+.0f}", ha="center", fontsize=16, color=col, fontweight="bold")
    tb = L10["ne"]["t1"]; a.scatter([tb], [L10["ne"]["J"]], s=220, color=S.NAVY, zorder=5)
    a.text(tb, L10["ne"]["J"] - 900, f"bottom: θ₁ = {tb}", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
    a.set_xlabel("θ₁ (slope of the line)"); a.set_ylabel("cost J (MSE)"); a.set_ylim(-1500, 6500); a.grid(color=S.LIGHT)
    f.text(0.66, 0.70, "Slope negative → step right.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.63, "Slope positive → step left.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.52, "Always step against", fontsize=19, color=S.NAVY); f.text(0.66, 0.46, "the slope.", fontsize=19, color=S.NAVY)
    f.text(0.66, 0.34, "At the bottom the slope is 0:", fontsize=17, color=S.NAVY); f.text(0.66, 0.29, "nothing left to fix.", fontsize=17, color=S.NAVY)
    save(f, "2-10-bowl.png")

if want("2-10-learning-rate"):
    f = fig("Step size matters: too small crawls, too big explodes", "learning rate α (alpha);  cost J after each of 30 steps, same six patients, same start", 10)
    a = f.add_axes((0.08, 0.13, 0.56, 0.62))
    sty = {"0.002": (S.GREY, "α = 0.002: too small"), "0.02": (S.NAVY, "α = 0.02: good"), "0.04": (S.RED, "α = 0.04: too big")}
    for k, (c, lab) in sty.items():
        a.plot(range(31), L10["lr"][k], color=c, lw=4, label=lab)
    a.set_yscale("log"); a.set_xlabel("step"); a.set_ylabel("cost J (log scale)"); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="upper left")
    lr = L10["lr"]
    f.text(0.68, 0.70, "After 30 steps:", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.68, 0.62, f"α = 0.002 → J = {lr['0.002'][-1]:,.0f}", fontsize=17, color=S.GREY, fontweight="bold")
    f.text(0.68, 0.56, f"α = 0.02  → J = {lr['0.02'][-1]:,.0f}", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.68, 0.50, f"α = 0.04  → J = {lr['0.04'][-1]:,.0f}", fontsize=17, color=S.RED, fontweight="bold")
    f.text(0.68, 0.38, "Too big: each step jumps", fontsize=17, color=S.NAVY); f.text(0.68, 0.33, "past the bottom, higher", fontsize=17, color=S.NAVY)
    f.text(0.68, 0.28, "up the other side.", fontsize=17, color=S.NAVY)
    save(f, "2-10-learning-rate.png")

# ================================ L11 ================================
L11 = N["L11"]; C = load_breast_cancer(); RAD = C.data[:, 0]; TEX = C.data[:, 1]; YC = 1 - C.target
def sig(z): return 1 / (1 + np.exp(-z))
def jitter(n, s=0.035): return np.random.RandomState(1).uniform(-s, s, n)
if want("2-11-definition"):
    e = L11["ex"][2]
    f = fig("Logistic regression: a number in, a chance out, then yes or no", "input x = tumour radius;  output p = chance of malignant (0 to 1);  class 1 if p ≥ 0.5", 11)
    box(f, 0.04, 0.42, 0.19, 0.22, f"a tumour\nradius = {e['r']:.0f}", fc=S.LIGHT, tc=S.NAVY, fs=22)
    arrow(f, 0.24, 0.30, 0.53)
    a = f.add_axes((0.35, 0.16, 0.34, 0.60))
    xs = np.linspace(6, 29, 300); a.plot(xs, sig(L11["th0"] + L11["th1"] * xs), color=S.NAVY, lw=4)
    a.scatter(RAD, YC + jitter(len(YC)), s=10, color=S.NAVY_T)
    a.plot([e["r"], e["r"]], [0, e["p"]], color=S.RED, ls="--", lw=2.5); a.plot([6, e["r"]], [e["p"], e["p"]], color=S.RED, ls="--", lw=2.5)
    a.scatter([e["r"]], [e["p"]], s=160, color=S.RED, zorder=5); a.axhline(0.5, color=S.GREY, ls=":", lw=2)
    a.set_xlim(6, 29); a.set_xlabel("mean radius"); a.set_ylabel("chance of malignant"); a.set_title("logistic regression", fontsize=18, color=S.NAVY)
    arrow(f, 0.71, 0.77, 0.53)
    box(f, 0.78, 0.48, 0.19, 0.16, f"p = {e['p']}", fc=S.RED_T, tc=S.NAVY, fs=24)
    box(f, 0.78, 0.30, 0.19, 0.13, "malignant", fc=S.NAVY, tc="white", fs=22)
    f.text(0.04, 0.33, f"Learned from {L11['n']} real\ntumours: {L11['n_mal']} malignant,\n{L11['n_ben']} benign.", fontsize=15, color=S.NAVY, fontweight="bold", va="top", linespacing=1.5)
    save(f, "2-11-definition.png")

if want("2-11-why-not-line"):
    lt = L11["lin01"]["t"]
    f = fig("A straight line gives 'chances' below 0 and above 1", "linear regression on 0/1 labels breaks the 0-to-1 rule;  the sigmoid keeps every answer between 0 and 1", 11)
    for k in range(2):
        a = f.add_axes((0.07 + k * 0.47, 0.15, 0.40, 0.56))
        a.scatter(RAD, YC + jitter(len(YC)), s=12, color=S.NAVY_T)
        xs = np.linspace(6, 29, 300)
        if k == 0:
            yy = lt[0] + lt[1] * xs; a.plot(xs, yy, color=S.RED, lw=4)
            a.fill_between(xs, 1, np.maximum(yy, 1), color=S.RED_T); a.fill_between(xs, np.minimum(yy, 0), 0, color=S.RED_T)
            a.text(8, -0.38, f"r = 8 → {L11['lin01']['at8']}", fontsize=16, color=S.RED, fontweight="bold")
            a.text(19.5, 1.55, f"r = 25 → {L11['lin01']['at25']}", fontsize=16, color=S.RED, fontweight="bold")
        else:
            a.plot(xs, sig(L11["th0"] + L11["th1"] * xs), color=S.NAVY, lw=4)
        a.axhline(0, color=S.GREY, lw=1); a.axhline(1, color=S.GREY, lw=1)
        a.set_xlim(6, 29); a.set_ylim(-0.6, 1.75); a.set_xlabel("mean radius"); a.set_ylabel("predicted value" if k == 0 else "")
        a.set_title(["straight line (linear regression)", "S-curve (logistic regression)"][k], fontsize=18, color=[S.RED, S.NAVY][k])
    f.text(0.07, 0.775, "dots: 569 real tumours, 1 = malignant, 0 = benign", fontsize=14, color=S.GREY)
    save(f, "2-11-why-not-line.png")

if want("2-11-sigmoid"):
    f = fig("The sigmoid squashes any number into a chance from 0 to 1", "σ(z) = 1 / (1 + e⁻ᶻ);  z = θ₀ + θ₁x (the line's value);  e ≈ 2.718", 11)
    a = f.add_axes((0.08, 0.13, 0.55, 0.62))
    zs = np.linspace(-7, 7, 300); a.plot(zs, sig(zs), color=S.NAVY, lw=4)
    for z, p in L11["sig"]:
        a.scatter([z], [p], s=150, color=S.RED if z == 0 else S.NAVY, zorder=5)
        a.text(z + 0.2, p - 0.07 if z >= 0 else p + 0.04, f"σ({z}) = {p}", fontsize=15, color=S.RED if z == 0 else S.NAVY, fontweight="bold")
    a.axhline(0.5, color=S.GREY, ls=":", lw=2); a.axvline(0, color=S.GREY, ls=":", lw=2)
    a.set_xlabel("z (any number)"); a.set_ylabel("σ(z) (a chance)"); a.set_ylim(-0.05, 1.05); a.grid(color=S.LIGHT)
    f.text(0.67, 0.70, "Big negative z → near 0", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.63, "z = 0 → exactly 0.5", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.67, 0.56, "Big positive z → near 1", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.42, "It never goes below 0", fontsize=17, color=S.NAVY); f.text(0.67, 0.37, "or above 1.", fontsize=17, color=S.NAVY)
    save(f, "2-11-sigmoid.png")

if want("2-11-boundary-2d"):
    t = L11["two"]["t"]
    f = fig("With two features, the boundary is a straight line", f"decision boundary: θ₀ + θ₁·radius + θ₂·texture = 0, where p = 0.5;  accuracy on all 569: {t and L11['two']['acc']:.1%}", 11)
    a = f.add_axes((0.08, 0.13, 0.55, 0.64))
    a.scatter(RAD[YC == 0], TEX[YC == 0], s=22, color=S.NAVY_M, label="benign (0)")
    a.scatter(RAD[YC == 1], TEX[YC == 1], s=26, marker="^", color=S.RED_M, label="malignant (1)")
    xs = np.linspace(6, 29, 100); a.plot(xs, -(t[0] + t[1] * xs) / t[2], color=S.NAVY, lw=4, label="boundary p = 0.5")
    a.set_xlim(6, 29); a.set_ylim(9, 40); a.set_xlabel("mean radius"); a.set_ylabel("mean texture"); a.legend(fontsize=14, frameon=False, loc="upper right")
    f.text(0.67, 0.72, "Left of the line: p < 0.5", fontsize=18, color=S.NAVY, fontweight="bold"); f.text(0.67, 0.67, "→ benign", fontsize=18, color=S.NAVY)
    f.text(0.67, 0.57, "Right of the line: p ≥ 0.5", fontsize=18, color=S.NAVY, fontweight="bold"); f.text(0.67, 0.52, "→ malignant", fontsize=18, color=S.NAVY)
    f.text(0.67, 0.38, f"θ₀ = {t[0]}", fontsize=17, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.67, 0.33, f"θ₁ = {t[1]} (radius)", fontsize=17, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.67, 0.28, f"θ₂ = {t[2]} (texture)", fontsize=17, color=S.NAVY, family="DejaVu Sans Mono")
    save(f, "2-11-boundary-2d.png")

if want("2-11-logloss"):
    lg = L11["logloss"]
    f = fig("Log loss punishes a confident wrong answer the most", "log loss for a true 1:  L = −log(p);  p = the model's chance for the true class", 11)
    a = f.add_axes((0.08, 0.13, 0.55, 0.62))
    ps = np.linspace(0.01, 1, 300); a.plot(ps, -np.log(ps), color=S.NAVY, lw=4)
    for p, l, c in [(lg["p_right"], lg["loss_right"], S.NAVY), (lg["p_half"], lg["loss_half"], S.GREY), (lg["p_wrong"], lg["loss_wrong"], S.RED)]:
        a.scatter([p], [l], s=170, color=c, zorder=5); a.text(p + 0.02, l + 0.15, f"p = {p} → {l}", fontsize=16, color=c, fontweight="bold")
    a.set_xlabel("p given to the true answer"); a.set_ylabel("log loss"); a.set_ylim(0, 4.8); a.grid(color=S.LIGHT)
    f.text(0.67, 0.70, "Sure and right: tiny cost", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.63, "Unsure: middle cost", fontsize=19, color=S.GREY, fontweight="bold")
    f.text(0.67, 0.56, "Sure and wrong: huge cost", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.67, 0.42, "log = natural log (ln).", fontsize=16, color=S.NAVY)
    save(f, "2-11-logloss.png")

if want("2-11-failure-ring"):
    R = N["L11"]["ring"]; X = np.array(R["X"]); Y = np.array(R["y"]); b, w = R["b"], R["w"]
    f = fig(f"When it fails: one class inside a ring needs a curve", f"a straight boundary gets only {R['acc']:.0%} right on these 60 example points (made up to show the problem)", 11)
    a = f.add_axes((0.10, 0.12, 0.40, 0.66))
    a.scatter(X[Y == 1, 0], X[Y == 1, 1], s=110, color=S.NAVY, label="class 1 (inside)")
    a.scatter(X[Y == 0, 0], X[Y == 0, 1], s=110, marker="^", color=S.GREY, label="class 0 (ring)")
    xs = np.linspace(-3, 3, 50)
    if abs(w[1]) > 1e-6: a.plot(xs, -(b + w[0] * xs) / w[1], color=S.RED, lw=4, label="best straight line")
    a.set_xlim(-3, 3); a.set_ylim(-3, 3); a.set_aspect("equal"); a.legend(fontsize=13, frameon=False, loc="upper right", bbox_to_anchor=(1.55, 1))
    a.set_xlabel("feature 1"); a.set_ylabel("feature 2")
    f.text(0.58, 0.48, "No straight line can cut", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.58, 0.42, "a circle out of a ring.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.58, 0.30, "Fixes: add curved features (x²),", fontsize=17, color=S.NAVY); f.text(0.58, 0.25, "or use trees (L13), kernels (L18).", fontsize=17, color=S.NAVY)
    save(f, "2-11-failure-ring.png")

# ================================ L12 ================================
L12 = N["L12"]; SMP = L12["sample"]
ZS = (np.c_[SMP["radius"], SMP["texture"]] - np.array(SMP["mu"])) / np.array(SMP["sd"]); YS = np.array(SMP["y"])
def c_panel(a, c, title=True, shade=True):
    ft = L12["fits"][c]; b, w = ft["b"], ft["w"]
    if shade:
        gx, gy = np.meshgrid(np.linspace(-2.6, 3.2, 200), np.linspace(-2.6, 3.2, 200))
        p = sig(b + w[0] * gx + w[1] * gy)
        a.contourf(gx, gy, p, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35, vmin=-0.3, vmax=1.3)
    a.scatter(ZS[YS == 0, 0], ZS[YS == 0, 1], s=90, color=S.NAVY, edgecolor="white", label="benign")
    a.scatter(ZS[YS == 1, 0], ZS[YS == 1, 1], s=110, marker="^", color=S.RED, edgecolor="white", label="malignant")
    xs = np.linspace(-2.6, 3.2, 50); a.plot(xs, -(b + w[0] * xs) / w[1], color=S.NAVY, lw=4)
    a.set_xlim(-2.6, 3.2); a.set_ylim(-2.6, 3.2); a.set_xlabel("radius (scaled)"); a.set_ylabel("texture (scaled)")
    if title: a.set_title(f"C = {float(c):g}\nw = ({w[0]:.2f}, {w[1]:.2f}),  {ft['acc']:.1%} right", fontsize=16, color=S.NAVY, fontweight="bold")

if want("2-12-c-effect"):
    f = fig("Small C keeps weights small; big C trusts the data more", "C = inverse of penalty strength;  40 real tumours, two features;  shade = chance of malignant", 12)
    for k, c in enumerate(["0.01", "1.0", "100.0"]):
        a = f.add_axes((0.07 + k * 0.32, 0.13, 0.25, 0.55)); c_panel(a, c)
        if k: a.set_ylabel("")
    save(f, "2-12-c-effect.png")

if want("2-12-interactive-preview"):
    f = fig("Try it: slide C and watch the boundary turn", "2-12-logistic-boundary-interactive.html: open in any browser, no internet needed", 12)
    f.add_artist(FancyBboxPatch((0.05, 0.08), 0.90, 0.72, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure, fc="white", ec=S.GREY, lw=2, zorder=-5))
    a = f.add_axes((0.12, 0.17, 0.33, 0.56)); c_panel(a, "0.1", title=False); a.legend(fontsize=13, loc="upper left")
    ft = L12["fits"]["0.1"]
    f.text(0.52, 0.71, "C (log scale)", fontsize=17, color=S.NAVY, fontweight="bold")
    f.add_artist(plt.Line2D([0.52, 0.90], [0.655, 0.655], transform=f.transFigure, color=S.LIGHT, lw=10, solid_capstyle="round"))
    pos = 0.52 + (np.log10(0.1) + 2) / 4 * 0.38
    f.add_artist(plt.Line2D([0.52, pos], [0.655, 0.655], transform=f.transFigure, color=S.NAVY, lw=10, solid_capstyle="round"))
    f.add_artist(plt.Circle((pos, 0.655), 0.012, transform=f.transFigure, color=S.RED))
    f.text(0.52, 0.60, "0.01", fontsize=13, color=S.GREY); f.text(0.875, 0.60, "100", fontsize=13, color=S.GREY)
    rows = [("C", "0.1"), ("weight, radius", f"{ft['w'][0]:.3f}"), ("weight, texture", f"{ft['w'][1]:.3f}"),
            ("bias b", f"{ft['b']:.3f}"), ("right on the 40", f"{ft['acc']:.1%}")]
    for i, (k, v) in enumerate(rows):
        f.text(0.52, 0.52 - i * 0.065, k, fontsize=17, color=S.NAVY); f.text(0.78, 0.52 - i * 0.065, v, fontsize=17, color=S.RED if i == 0 else S.NAVY, fontweight="bold", family="DejaVu Sans Mono")
    save(f, "2-12-interactive-preview.png")

if want("2-12-l1-l2"):
    LL = L12["l1l2"]; w2 = np.array(LL["w_l2"]); w1 = np.array(LL["w_l1"])
    f = fig(f"L1 keeps {LL['nz_l1']} of 30 weights; L2 keeps all 30, smaller", f"same 30 scaled features, C = 0.1;  test accuracy: L2 {LL['acc_l2']:.1%}, L1 {LL['acc_l1']:.1%}  ·  red = weight set to exactly 0", 12)
    for k, (w, name) in enumerate([(w2, "L2 (ridge)"), (w1, "L1 (lasso)")]):
        a = f.add_axes((0.07, 0.48 - k * 0.34, 0.88, 0.27))
        a.bar(range(30), w, color=[S.NAVY if v != 0 else S.RED for v in w])
        for i, v in enumerate(w):
            if v == 0: a.scatter([i], [0], marker="x", s=60, color=S.RED, zorder=4)
        a.axhline(0, color=S.GREY, lw=1); a.set_ylim(min(w1.min(), w2.min(), 0) - 0.15, max(w1.max(), w2.max(), 0) + 0.15); a.set_xlim(-0.8, 29.8); a.set_xticks([])
        a.set_ylabel("weight", fontsize=14); a.set_title(name, fontsize=17, color=S.NAVY, loc="left")
    f.text(0.07, 0.10, "feature 1 … feature 30 (radius, texture, …, worst fractal dimension)", fontsize=14, color=S.GREY)
    save(f, "2-12-l1-l2.png")

if want("2-12-ovr"):
    O = L12["ovr"]; I = load_iris(); XI = I.data[:, 2:]; YI = I.target
    cols = [S.NAVY, AMBER, TEAL]; mk = ["o", "s", "^"]
    f = fig("Three flowers: three yes/no models, the highest chance wins", "one-vs-rest (OvR): one logistic model per class, 'this class' vs 'all the others'  ·  iris, 150 real flowers", 12)
    a = f.add_axes((0.07, 0.13, 0.48, 0.64))
    for k in range(3): a.scatter(XI[YI == k, 0], XI[YI == k, 1], s=50, marker=mk[k], color=cols[k], label=O["models"][k]["name"], alpha=0.8)
    xs = np.linspace(0.8, 7.2, 50)
    for k, m in enumerate(O["models"]):
        a.plot(xs, -(m["b"] + m["w"][0] * xs) / m["w"][1], color=cols[k], lw=3, ls="--")
    a.scatter([O["xnew"][0]], [O["xnew"][1]], s=500, marker="*", color=S.RED, zorder=6, label="new flower")
    a.set_xlim(0.8, 7.2); a.set_ylim(0, 2.7); a.set_xlabel("petal length (cm)"); a.set_ylabel("petal width (cm)"); a.legend(fontsize=13, frameon=False, loc="upper left")
    f.text(0.60, 0.72, f"New flower: petal {O['xnew'][0]} cm × {O['xnew'][1]} cm", fontsize=18, color=S.NAVY, fontweight="bold")
    for k, m in enumerate(O["models"]):
        f.text(0.60, 0.62 - k * 0.07, f"{m['name']:>10} vs rest:  p = {O['p'][k]:.3f}", fontsize=18, color=cols[k], family="DejaVu Sans Mono", fontweight="bold")
    f.text(0.60, 0.36, f"Highest: {O['pick']}.", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.60, 0.29, "A close call: 0.554 vs 0.477.", fontsize=17, color=S.NAVY)
    save(f, "2-12-ovr.png")

# ================================ L13 ================================
L13 = N["L13"]; TAB = L13["table"]; COLS = L13["cols"]; TREE = L13["tree"]
def draw_table(f, x0=0.05, y0=0.74, dy=0.043, hl=None, fs=15, widths=(0.06, 0.10, 0.12, 0.10, 0.08, 0.07), heads=None):
    xs = np.cumsum((x0,) + widths[:-1])
    for j, c in enumerate(heads or COLS): f.text(xs[j], y0, c, fontsize=fs, fontweight="bold", color=S.NAVY)
    for i, row in enumerate(TAB):
        yy = y0 - (i + 1) * dy
        on = hl is None or row[0] in hl
        for j, v in enumerate(row):
            col = (S.NAVY if v == "Yes" else S.GREY) if j == 5 else S.NAVY
            f.text(xs[j], yy, v, fontsize=fs, color=col if on else S.LIGHT, fontweight="bold" if j == 5 else "normal")
def tree_node(f, x, y, text, kind="q", w=0.13, h=0.075, fs=16):
    fc = {"q": S.NAVY, "yes": S.NAVY_T, "no": S.LIGHT}[kind]; tc = "white" if kind == "q" else S.NAVY
    f.add_artist(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure, fc=fc, ec="none"))
    f.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")
def tree_edge(f, x1, y1, x2, y2, lab, fs=14):
    f.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=f.transFigure, color=S.GREY, lw=2))
    f.text((x1 + x2) / 2 + 0.005, (y1 + y2) / 2, lab, fontsize=fs, color=S.NAVY, ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
def full_tree(f, cx=0.72, top=0.68, sx=0.13, fs=16, hl_path=None, qw=0.13, lw_=0.11):
    tree_node(f, cx, top, "Outlook?", fs=fs, w=qw)
    kids = [("Sunny", cx - 2 * sx), ("Overcast", cx), ("Rain", cx + 2 * sx)]
    for v, x in kids: tree_edge(f, cx, top - 0.04, x, top - 0.18, v, fs - 2)
    tree_node(f, cx - 2 * sx, top - 0.22, "Humidity?", fs=fs, w=qw); tree_node(f, cx, top - 0.22, "Yes (4/0)", "yes", fs=fs, w=qw); tree_node(f, cx + 2 * sx, top - 0.22, "Wind?", fs=fs, w=qw)
    for v, x, leaf, kind in [("High", cx - 2.8 * sx, "No (0/3)", "no"), ("Normal", cx - 1.2 * sx, "Yes (2/0)", "yes"),
                             ("Strong", cx + 1.2 * sx, "No (0/2)", "no"), ("Weak", cx + 2.8 * sx, "Yes (3/0)", "yes")]:
        px = cx - 2 * sx if x < cx else cx + 2 * sx
        tree_edge(f, px, top - 0.26, x, top - 0.40, v, fs - 2); tree_node(f, x, top - 0.44, leaf, kind, w=lw_, fs=fs - 1)

if want("2-13-definition"):
    f = fig("ID3: a table of past days in, a tree of questions out", "decision tree = questions in a chain;  each leaf gives the answer;  (Yes count / No count) in each leaf", 13)
    draw_table(f, x0=0.03, y0=0.76, dy=0.043, fs=13, widths=(0.04, 0.08, 0.06, 0.075, 0.07, 0.05), heads=["Day", "Outlook", "Temp.", "Humidity", "Wind", "Play"])
    f.text(0.03, 0.08, "Play-tennis table: Mitchell (1997),\nTable 3.2 (a teaching example)", fontsize=13, color=S.GREY)
    arrow(f, 0.405, 0.455, 0.45, "ID3", fs=18)
    full_tree(f, cx=0.715, top=0.72, sx=0.08, fs=14, qw=0.11, lw_=0.095)
    nd = L13["new_day"]
    f.text(0.47, 0.17, f"New day: {nd['Outlook']}, {nd['Temperature']}, {nd['Humidity']} humidity, {nd['Wind']} wind", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(0.47, 0.11, f"→ Outlook = Sunny → Humidity = High → Play: {nd['answer']}", fontsize=16, color=S.RED, fontweight="bold")
    save(f, "2-13-definition.png")

if want("2-13-tennis-table"):
    f = fig("14 days of tennis: 9 Yes, 5 No", "training data: 4 features (Outlook, Temperature, Humidity, Wind) and 1 label (Play)  ·  a textbook teaching example", 13)
    draw_table(f, x0=0.06, y0=0.77, dy=0.046, fs=17, widths=(0.07, 0.12, 0.15, 0.12, 0.10, 0.07))
    f.text(0.72, 0.66, "9 Yes", fontsize=40, color=S.NAVY, fontweight="bold"); f.text(0.72, 0.56, "5 No", fontsize=40, color=S.GREY, fontweight="bold")
    f.text(0.72, 0.42, "Source: Mitchell (1997),", fontsize=15, color=S.GREY); f.text(0.72, 0.38, "Machine Learning, Table 3.2.", fontsize=15, color=S.GREY)
    f.text(0.72, 0.30, "Made up for teaching,", fontsize=15, color=S.GREY); f.text(0.72, 0.26, "not real weather records.", fontsize=15, color=S.GREY)
    save(f, "2-13-tennis-table.png")

if want("2-13-entropy-curve"):
    f = fig("Entropy is 0 when a group is pure, 1 when it is half-half", "entropy H = −p₊ log₂ p₊ − p₋ log₂ p₋;  p₊ = share of Yes, p₋ = share of No", 13)
    a = f.add_axes((0.08, 0.13, 0.55, 0.62))
    ps = np.linspace(0.001, 0.999, 300); a.plot(ps, -(ps * np.log2(ps) + (1 - ps) * np.log2(1 - ps)), color=S.NAVY, lw=4)
    p9 = 9 / 14; a.scatter([p9], [L13["root"]["H"]], s=200, color=S.RED, zorder=5)
    a.annotate(f"root: 9 Yes of 14\nH = {L13['root']['H']:.3f}", xy=(p9, L13["root"]["H"]), xytext=(0.5, 0.45), ha="center", fontsize=16, color=S.RED, fontweight="bold",
               arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=2))
    for p, h in L13["ent_curve"]:
        if p in (0, 1): a.scatter([p], [h], s=150, color=S.NAVY, zorder=5)
    a.text(0.03, 0.10, "all No", fontsize=15, color=S.NAVY); a.text(0.84, 0.10, "all Yes", fontsize=15, color=S.NAVY)
    a.set_xlabel("p₊ (share of Yes)"); a.set_ylabel("entropy H"); a.set_ylim(0, 1.12); a.grid(color=S.LIGHT)
    f.text(0.67, 0.70, "Pure group: H = 0", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.67, 0.64, "(nothing left to ask)", fontsize=16, color=S.NAVY)
    f.text(0.67, 0.53, "Half-half: H = 1", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.67, 0.47, "(most mixed, most unsure)", fontsize=16, color=S.NAVY)
    save(f, "2-13-entropy-curve.png")

if want("2-13-ig-bars"):
    ig = L13["root_igs"]; order = sorted(ig, key=lambda k: -ig[k])
    f = fig(f"Outlook gives the biggest gain: {ig['Outlook']}", "information gain IG = entropy before − weighted entropy after the split  ·  14 tennis days", 13)
    a = f.add_axes((0.15, 0.15, 0.46, 0.60))
    a.barh(range(4)[::-1], [ig[k] for k in order], color=[S.NAVY] + [S.NAVY_T] * 3)
    for i, k in enumerate(order): a.text(ig[k] + 0.005, 3 - i, f"{ig[k]:.3f}", va="center", fontsize=18, color=S.NAVY, fontweight="bold")
    a.set_yticks(range(4)[::-1]); a.set_yticklabels(order, fontsize=17); a.set_xlim(0, 0.3); a.set_xlabel("information gain (bits)")
    f.text(0.66, 0.70, "Outlook splits the days", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.66, 0.64, "into the purest groups.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.66, 0.52, "Sunny: 2 Yes, 3 No", fontsize=17, color=S.NAVY); f.text(0.66, 0.47, "Overcast: 4 Yes, 0 No", fontsize=17, color=S.NAVY)
    f.text(0.66, 0.42, "Rain: 3 Yes, 2 No", fontsize=17, color=S.NAVY)
    f.text(0.66, 0.30, "So Outlook is the first", fontsize=17, color=S.NAVY, fontweight="bold"); f.text(0.66, 0.25, "question (the root).", fontsize=17, color=S.NAVY, fontweight="bold")
    save(f, "2-13-ig-bars.png")

if want("2-13-failure-day"):
    ig = dict(L13["root_igs"]); ig["Day (D1…D14)"] = L13["day_ig"]; order = sorted(ig, key=lambda k: -ig[k])
    f = fig("When it fails: an ID column wins with the biggest gain", "information gain favours features with many values;  Day gives 14 pure leaves of one row each, useless for a new day", 13)
    a = f.add_axes((0.14, 0.15, 0.46, 0.60))
    a.barh(range(5)[::-1], [ig[k] for k in order], color=[S.RED] + [S.NAVY_T] * 4)
    for i, k in enumerate(order): a.text(ig[k] + 0.01, 4 - i, f"{ig[k]:.3f}", va="center", fontsize=18, color=S.RED if i == 0 else S.NAVY, fontweight="bold")
    a.set_yticks(range(5)[::-1]); a.set_yticklabels(order, fontsize=16); a.set_xlim(0, 1.1); a.set_xlabel("information gain (bits)")
    f.text(0.65, 0.70, "Day D15 is new:", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.65, 0.64, "no branch fits it.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.65, 0.52, "The tree memorised,", fontsize=17, color=S.NAVY); f.text(0.65, 0.47, "it did not learn.", fontsize=17, color=S.NAVY)
    f.text(0.65, 0.35, "Fixes: drop ID columns;", fontsize=17, color=S.NAVY); f.text(0.65, 0.30, "gain ratio (C4.5); pruning (L14).", fontsize=17, color=S.NAVY)
    save(f, "2-13-failure-day.png")

# ================================ L14 ================================
L14 = N["L14"]
if want("2-14-gini-vs-entropy"):
    f = fig("Gini and entropy rise and fall together", "Gini impurity = 1 − p₊² − p₋²  (0 = pure, 0.5 = half-half);  entropy from Lecture 13 (0 to 1)", 14)
    a = f.add_axes((0.08, 0.13, 0.55, 0.62))
    ps = np.linspace(0.001, 0.999, 300)
    a.plot(ps, -(ps * np.log2(ps) + (1 - ps) * np.log2(1 - ps)), color=S.GREY, lw=4, label="entropy (ID3)")
    a.plot(ps, 1 - ps ** 2 - (1 - ps) ** 2, color=S.NAVY, lw=4, label="Gini (CART)")
    p9 = 9 / 14; a.scatter([p9], [L14["gini_root"]], s=200, color=S.RED, zorder=5)
    a.annotate(f"root, 9 of 14 Yes:\nGini = {L14['gini_root']}", xy=(p9, L14["gini_root"]), xytext=(0.5, 0.15), ha="center", fontsize=16, color=S.RED, fontweight="bold",
               arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=2))
    a.set_xlabel("p₊ (share of Yes)"); a.set_ylabel("impurity"); a.set_ylim(0, 1.12); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="upper left")
    f.text(0.67, 0.70, "Both: 0 when pure,", fontsize=19, color=S.NAVY, fontweight="bold"); f.text(0.67, 0.64, "top when half-half.", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.52, "Gini needs no log:", fontsize=17, color=S.NAVY); f.text(0.67, 0.47, "a little faster.", fontsize=17, color=S.NAVY)
    f.text(0.67, 0.36, "They usually pick", fontsize=17, color=S.NAVY); f.text(0.67, 0.31, "the same split.", fontsize=17, color=S.NAVY)
    save(f, "2-14-gini-vs-entropy.png")

if want("2-14-overfit"):
    dp = L14["depth"]; best = max(dp, key=lambda d: d["test"])
    f = fig(f"Test accuracy peaks at depth {best['d']}, then falls", "overfitting (memorising, not learning): train accuracy reaches 100% while test accuracy drops  ·  breast cancer, 426 train / 143 test", 14)
    a = f.add_axes((0.08, 0.13, 0.55, 0.62))
    a.plot([d["d"] for d in dp], [d["train"] for d in dp], "o-", color=S.GREY, lw=3, ms=9, label="train (seen)")
    a.plot([d["d"] for d in dp], [d["test"] for d in dp], "o-", color=S.NAVY, lw=4, ms=10, label="test (new)")
    a.scatter([best["d"]], [best["test"]], s=350, facecolor="none", edgecolor=S.RED, lw=3, zorder=5)
    a.set_xlabel("max_depth"); a.set_ylabel("accuracy"); a.set_ylim(0.86, 1.01); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="lower right")
    f.text(0.67, 0.70, f"Depth {best['d']}: test {best['test']:.1%}", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.63, f"Full tree: test {L14['full']['test']:.1%}", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.67, 0.52, f"The full tree has {L14['full']['leaves']} leaves", fontsize=17, color=S.NAVY); f.text(0.67, 0.47, "and is 100% right on train:", fontsize=17, color=S.NAVY)
    f.text(0.67, 0.42, "it learned the noise too.", fontsize=17, color=S.NAVY)
    save(f, "2-14-overfit.png")

if want("2-14-ccp-path"):
    cp = L14["ccp"]; al = [c["a"] for c in cp]
    f = fig(f"Pruning to {L14['pruned']['leaves']} leaves lifts test accuracy to {L14['pruned']['test']:.1%}", "cost-complexity pruning: bigger ccp_alpha → fewer leaves  ·  breast cancer, 426 train / 143 test", 14)
    a = f.add_axes((0.08, 0.13, 0.40, 0.60)); b = f.add_axes((0.56, 0.13, 0.40, 0.60))
    a.step(al, [c["leaves"] for c in cp], where="post", color=S.NAVY, lw=4); a.set_xlabel("ccp_alpha"); a.set_ylabel("number of leaves"); a.grid(color=S.LIGHT)
    a.set_title("leaves fall as alpha grows", fontsize=17, color=S.NAVY)
    b.step(al, [c["train"] for c in cp], where="post", color=S.GREY, lw=3, label="train"); b.step(al, [c["test"] for c in cp], where="post", color=S.NAVY, lw=4, label="test")
    b.axvline(0.01, color=S.RED, ls="--", lw=2.5); b.text(0.0105, 0.995, "ccp_alpha = 0.01", color=S.RED, fontsize=15, fontweight="bold")
    b.set_xlabel("ccp_alpha"); b.set_ylabel("accuracy"); b.set_ylim(0.86, 1.01); b.legend(fontsize=14, frameon=False, loc="lower left"); b.grid(color=S.LIGHT)
    b.set_title("test is best in the middle", fontsize=17, color=S.NAVY)
    save(f, "2-14-ccp-path.png")

if want("2-14-plot-tree"):
    C2 = load_breast_cancer()
    Xtr, Xte, ytr, yte = train_test_split(C2.data, C2.target, test_size=0.25, random_state=0, stratify=C2.target)
    t = DecisionTreeClassifier(random_state=0, ccp_alpha=0.01).fit(Xtr, ytr)
    assert t.get_n_leaves() == L14["pruned"]["leaves"]
    f = fig(f"The pruned tree: {L14['pruned']['leaves']} leaves a doctor can read", f"plot_tree of CART with ccp_alpha = 0.01;  test accuracy {L14['pruned']['test']:.1%}  ·  class 0 = malignant, 1 = benign", 14)
    a = f.add_axes((0.02, 0.07, 0.96, 0.74))
    plot_tree(t, feature_names=list(C2.feature_names), class_names=["malignant", "benign"], filled=False, impurity=True,
              rounded=True, fontsize=14, ax=a, precision=2)
    for txt in a.texts: txt.set_color(S.NAVY)
    save(f, "2-14-plot-tree.png")

if want("2-14-failure-staircase"):
    st = L14["stair"]; X = np.array(st["X"]); Y = np.array(st["y"])
    t = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, Y)
    f = fig("When it fails: a slanted border becomes a staircase", f"trees cut only straight across or straight up (axis-aligned);  200 example points, true border y = x", 14)
    a = f.add_axes((0.07, 0.12, 0.40, 0.66))
    gx, gy = np.meshgrid(np.linspace(0, 10, 300), np.linspace(0, 10, 300))
    P = t.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    a.contourf(gx, gy, P, levels=[-0.5, 0.5, 1.5], colors=[S.LIGHT, S.NAVY_T])
    a.scatter(X[Y == 1, 0], X[Y == 1, 1], s=30, color=S.NAVY); a.scatter(X[Y == 0, 0], X[Y == 0, 1], s=30, marker="^", color=S.GREY)
    a.plot([0, 10], [0, 10], color=S.RED, lw=3, ls="--"); a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_aspect("equal")
    a.set_xlabel("feature 1"); a.set_ylabel("feature 2")
    f.text(0.53, 0.66, f"Tree, depth 4 ({st['leaves']} leaves): {st['acc_tree']:.1%}", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.53, 0.59, f"One straight line (L11): {st['acc_line']:.1%}", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.53, 0.47, "Red dashes: the true border.", fontsize=17, color=S.NAVY)
    f.text(0.53, 0.42, "Shaded steps: what the tree learned.", fontsize=17, color=S.NAVY)
    f.text(0.53, 0.30, "Small changes in the data can also", fontsize=17, color=S.NAVY); f.text(0.53, 0.25, "change the whole tree (unstable).", fontsize=17, color=S.NAVY)
    f.text(0.53, 0.15, "Fix: forests of many trees (L28).", fontsize=17, color=S.NAVY, fontweight="bold")
    save(f, "2-14-failure-staircase.png")


# ======================= v2 (19 Dec): new pictures for the rework =======================
from matplotlib.patches import Rectangle, Polygon, Circle
from scipy.stats import norm
from sklearn.linear_model import LinearRegression as _LR, LogisticRegression as _LogR
from sklearn.pipeline import make_pipeline as _mp
from sklearn.preprocessing import PolynomialFeatures as _PF
MONO = "DejaVu Sans Mono"
def bars(a, names, vals, cols, fmt="{:.1%}", lim=None, fs=17):
    yy = np.arange(len(names))[::-1]
    a.barh(yy, vals, color=cols, height=0.62)
    for k, v in zip(yy, vals): a.text(v + (lim or max(vals)) * 0.015, k, fmt.format(v), va="center", fontsize=fs, fontweight="bold", color=S.NAVY)
    a.set_yticks(yy); a.set_yticklabels(names, fontsize=16); a.set_xlim(0, (lim or max(vals)) * 1.22)
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)

# ---------------- L9: error, loss, cost ----------------
if want("2-09-error-loss-cost"):
    T = L9["table"]; g = L9["guess"]
    f = fig("Error is one miss; loss is its penalty; cost is the average", "error eᵢ = ŷᵢ − yᵢ (has a sign)  ·  squared loss eᵢ² (an area, never negative)  ·  cost J = mean loss (MSE)", 9)
    a = f.add_axes((0.06, 0.17, 0.30, 0.54)); six_ax(a)
    xs = np.array([18, 37]); a.plot(xs, -100 + 10 * xs, color=S.NAVY, lw=3)
    for t_ in T:
        a.plot([t_["bmi"], t_["bmi"]], [t_["y"], t_["pred"]], color=S.RED, lw=3)
        neg = t_["err"] < 0
        a.text(t_["bmi"] + (-0.5 if neg else 0.4), (t_["y"] + t_["pred"]) / 2 + (8 if neg else 0), f"{t_['err']:+.0f}", color=S.RED, fontsize=16,
               fontweight="bold", va="center", ha="right" if neg else "left")
    a.scatter(bmi, y6, s=150, color=S.NAVY, zorder=4)
    f.text(0.06, 0.75, "1  error: one patient's miss", fontsize=18, color=S.NAVY, fontweight="bold")
    # squares drawn to one scale: side = |error|, area = loss; the last square is the average
    a2 = f.add_axes((0.41, 0.20, 0.56, 0.48)); x0 = 0
    for t_ in T:
        sd_ = abs(t_["err"]); a2.add_patch(Rectangle((x0, 0), sd_, sd_, fc=S.RED_T, ec=S.RED, lw=2))
        a2.text(x0 + sd_ / 2, sd_ + 1.0, f"{t_['loss']:.0f}", ha="center", fontsize=16, fontweight="bold", color=S.NAVY)
        a2.text(x0 + sd_ / 2, -1.2, str(t_["i"]), ha="center", va="top", fontsize=15, color=S.GREY)
        x0 += sd_ + 2.5
    split = x0 + 3; a2.plot([split, split], [-3, 26], color=S.GREY, lw=1.5, ls=":")
    side = np.sqrt(g["mse"]); xm = split + 6
    a2.add_patch(Rectangle((xm, 0), side, side, fc=S.NAVY_T, ec=S.NAVY, lw=2.5))
    a2.text(xm + side / 2, side / 2, f"{g['mse']}", ha="center", va="center", fontsize=20, fontweight="bold", color=S.NAVY)
    a2.text(xm + side / 2, -1.2, f"{g['sum_sq']:.0f} ÷ 6", ha="center", va="top", fontsize=15, color=S.NAVY, fontweight="bold")
    a2.set_xlim(-1, xm + side + 2); a2.set_ylim(-6, 27); a2.set_aspect("equal"); a2.axis("off")
    f.text(0.41, 0.75, "2  loss: each error squared (an area)", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.785, 0.75, "3  cost: the average", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.41, 0.13, "One scale for all squares. Grey number = patient. Navy square = the average area.", fontsize=15, color=S.GREY)
    save(f, "2-09-error-loss-cost.png")

if want("2-09-fails-curve"):
    Cv = L9["curved"]; xr = np.array(Cv["x"]); ya = np.array(Cv["y"])
    f = fig("It fails here: a straight line misses a curve", "real tumours: area grows like radius² (a circle's area is πr²)  ·  test on 143 unseen tumours", 9)
    a = f.add_axes((0.07, 0.17, 0.42, 0.58))
    a.scatter(xr, ya, s=14, color=S.NAVY_M, alpha=0.6, label="569 real tumours")
    xs = np.linspace(6, 29, 200); lc, cc = Cv["line_coef"], Cv["curve_coef"]
    a.plot(xs, lc[0] + lc[1] * xs, color=S.RED, lw=3.5, label="straight line")
    a.plot(xs, cc[0] + cc[1] * xs + cc[2] * xs ** 2, color=S.NAVY, lw=3.5, label="curve (uses radius²)")
    a.set_xlabel("mean radius"); a.set_ylabel("mean area"); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="upper left")
    a2 = f.add_axes((0.70, 0.36, 0.25, 0.36))
    bars(a2, ["straight line", "tree (L13)", "curve: radius²"], [Cv["line"]["rmse"], Cv["tree"]["rmse"], Cv["curve"]["rmse"]],
         [S.RED, S.NAVY_M, S.NAVY], fmt="{:.1f}")
    a2.set_xlabel("typical miss on test tumours (√MSE)", fontsize=15)
    f.text(0.55, 0.78, "Use instead: a curve (add radius²) or a tree.", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.55, 0.18, f"The line misses by about {Cv['line']['rmse']:.0f}; the curve by {Cv['curve']['rmse']:.0f}.", fontsize=16, color=S.NAVY)
    save(f, "2-09-fails-curve.png")

# ---------------- L10: when gradient descent fails ----------------
if want("2-10-fails-raw"):
    Rw = L10["raw"]; ybig = np.array(L9["y"], float)
    def run(alpha, xx, n=200):
        t0, t1, out = 0.0, 0.0, []
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(n + 1):
                out.append(float((((t0 + t1 * xx) - ybig) ** 2).mean()))
                e = (t0 + t1 * xx) - ybig; t0, t1 = t0 - alpha * 2 * e.mean(), t1 - alpha * 2 * (e * xx).mean()
        return np.array(out)
    xc_ = bmi - L10["xbar"]
    J_c, J_s, J_b = run(0.02, xc_), run(0.001, bmi), run(0.02, bmi)
    assert abs(J_c[-1] - L10["hist"][-1]["J"]) < 0.1 and abs(J_s[-1] - Rw["small"]["J"]) < 0.1
    assert abs(J_b[10] / Rw["big10"]["J"] - 1) < 0.01
    def sci(v):
        e = int(np.floor(np.log10(v))); m = v / 10 ** e
        return f"{m:.1f} × 10" + "".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(c)] for c in str(e))
    f = fig("It fails here: raw BMI makes gradient descent explode or crawl", "same update rule, same six patients, but BMI not centred (x = 20 … 35 instead of −7.3 … 7.6)", 10)
    a = f.add_axes((0.07, 0.17, 0.48, 0.56)); k = np.arange(201)
    a.plot(k, J_s, color=S.RED, lw=4, ls="--", label="raw BMI, α = 0.001: stuck high")
    a.plot(k, J_c, color=S.NAVY, lw=4, label="centred x, α = 0.02: reaches the best")
    a.axhline(L10["ne"]["J"], color=S.GREY, ls=":", lw=2)
    a.text(198, L10["ne"]["J"] + 140, f"best possible J = {L10['ne']['J']}", ha="right", va="bottom", fontsize=15, color=S.GREY)
    a.text(62, 2850, f"both start at J = {L10['J0']:,.1f} (off the top)", fontsize=14, color=S.GREY, va="top")
    a.text(198, Rw["small"]["J"] + 90, f"J = {Rw['small']['J']:,.1f}", ha="right", fontsize=16, color=S.RED, fontweight="bold")
    a.set_xlabel("step"); a.set_ylabel("cost J"); a.set_ylim(0, 3000); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="center right")
    f.text(0.60, 0.72, "Raw BMI with bigger steps:", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.60, 0.65, f"α = 0.02:   J = {sci(J_b[10])} after 10 steps", fontsize=17, color=S.RED, fontweight="bold")
    f.text(0.60, 0.59, f"α = 0.002: J = {sci(Rw['mid']['J'])} after 200", fontsize=17, color=S.RED, fontweight="bold")
    f.text(0.60, 0.50, "Big x values make the bowl a long, thin", fontsize=17, color=S.NAVY)
    f.text(0.60, 0.45, "valley: steep across, almost flat along.", fontsize=17, color=S.NAVY)
    f.text(0.60, 0.33, "Use instead:", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.60, 0.27, "centre or scale the feature, or", fontsize=17, color=S.NAVY)
    f.text(0.60, 0.22, "the normal equation (one exact answer).", fontsize=17, color=S.NAVY)
    save(f, "2-10-fails-raw.png")

# ---------------- L11: PDF, probability, likelihood ----------------
L11 = N["L11"]
if want("2-11-pdf-prob-lik"):
    P = L11["pdf"]; mu, sd = P["mu"], P["sd"]
    f = fig("Height, area, likelihood: three different things", f"normal curve fitted to {P['n']} real benign tumours' radius (mean μ = {mu}, spread σ = {sd})", 11)
    xs = np.linspace(6, 18, 400); X0 = [0.075, 0.405, 0.735]; W0, B0, H0 = 0.235, 0.33, 0.37
    def cap(k, line1, line2):
        f.text(X0[k] - 0.03, 0.17, line1, fontsize=15, color=S.GREY); f.text(X0[k] - 0.03, 0.125, line2, fontsize=15, color=S.GREY)
    # 1: PDF height
    a = f.add_axes((X0[0], B0, W0, H0)); a.plot(xs, norm.pdf(xs, mu, sd), color=S.NAVY, lw=3.5)
    a.plot([12, 12], [0, P["h12"]], color=S.RED, lw=3); a.scatter([12], [P["h12"]], s=110, color=S.RED, zorder=5)
    a.text(12.4, P["h12"] + 0.012, f"height {P['h12']}", color=S.RED, fontsize=16, fontweight="bold")
    a.set_ylim(0, 0.3); a.set_xlabel("radius x"); a.set_ylabel("PDF f(x)"); a.grid(color=S.LIGHT)
    f.text(X0[0] - 0.03, 0.76, "1  PDF: a height, not a chance", fontsize=18, color=S.NAVY, fontweight="bold")
    cap(0, f"Write radius ÷ 10: the same curve", f"peaks at {P['hpeak10']}. A chance can't be > 1.")
    # 2: probability = area
    a = f.add_axes((X0[1], B0, W0, H0)); a.plot(xs, norm.pdf(xs, mu, sd), color=S.NAVY, lw=3.5)
    xx = np.linspace(P["lo"], P["hi"], 100); a.fill_between(xx, norm.pdf(xx, mu, sd), color=S.NAVY_T)
    a.text(12, 0.07, f"area\n{P['area']}", ha="center", fontsize=19, fontweight="bold", color=S.NAVY)
    a.set_ylim(0, 0.3); a.set_xlabel("radius x"); a.grid(color=S.LIGHT)
    f.text(X0[1] - 0.03, 0.76, f"2  probability: the AREA", fontsize=18, color=S.NAVY, fontweight="bold")
    cap(1, f"Chance of radius {P['lo']:.0f} to {P['hi']:.0f} = {P['area']}.", f"Real share in the data: {P['share']}.")
    # 3: likelihood over the parameter
    mus = np.linspace(10, 15, 300); five = np.array(P["five"])
    lk = np.array([np.prod(norm.pdf(five, m_, sd)) for m_ in mus])
    a = f.add_axes((X0[2], B0, W0, H0)); a.plot(mus, lk * 1e5, color=S.RED, lw=3.5)
    a.axvline(P["mu_best"], color=S.NAVY, ls="--", lw=2); a.text(P["mu_best"] + 0.12, lk.max() * 1e5 * 1.04, f"best μ = {P['mu_best']}", fontsize=16, color=S.NAVY, fontweight="bold")
    a.set_ylim(0, lk.max() * 1e5 * 1.25); a.set_xlabel("μ (the value we try)"); a.set_ylabel("L(μ) × 10⁻⁵"); a.grid(color=S.LIGHT)
    f.text(X0[2] - 0.03, 0.76, "3  likelihood: μ slides", fontsize=18, color=S.NAVY, fontweight="bold")
    cap(2, f"Data fixed: 5 real radii, mean {P['five_mean']}.", "L(μ) = product of their 5 heights.")
    save(f, "2-11-pdf-prob-lik.png")

if want("2-11-why-log-tiny"):
    T = L11["tiny"]; Dg = L11["digits"]
    f = fig("Why log? Multiplying many chances gives a number too tiny to store", "underflow: the computer rounds a tiny product to 0.0  ·  coin model on the real tumours, p = " + f"{T['p']}", 11)
    a = f.add_axes((0.19, 0.20, 0.38, 0.50))
    names = [f"{n_} tumours" for n_, _ in T["by_n"]]; vals = [-v for _, v in T["by_n"]]
    bars(a, names, vals, [S.NAVY_T, S.NAVY_M, S.NAVY_M, S.NAVY], fmt="{:.0f} zeros", lim=330)
    a.set_ylim(-0.5, 4.6)
    a.axvline(45, color=S.RED_M, ls="--", lw=2.5); a.text(48, 4.05, "float32 ends (about 45)", fontsize=15, color=S.RED, va="bottom")
    a.axvline(324, color=S.RED, ls="--", lw=2.5); a.text(320, 3.55, "float64 ends (about 324)", fontsize=15, color=S.RED, va="bottom", ha="right")
    a.set_xlabel("zeros after the decimal point in the product")
    f.text(0.62, 0.72, f"float32 (used on GPUs):", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.67, f"0.0 after {T['f32_zero_at']} tumours.", fontsize=17, color=S.RED, fontweight="bold")
    f.text(0.62, 0.57, f"{Dg['n']:,} real digit images, each with", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.52, "chance about 1 in 10:", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.45, f"np.prod(p)        → {Dg['prod']}", fontsize=17, color=S.RED, family=MONO, fontweight="bold")
    f.text(0.62, 0.39, f"np.log(p).sum()   → {Dg['logsum']:,.1f}", fontsize=17, color=S.NAVY, family=MONO, fontweight="bold")
    f.text(0.62, 0.27, "log(a × b × c) = log a + log b + log c", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.62, 0.21, "A sum of logs never vanishes.", fontsize=17, color=S.NAVY)
    save(f, "2-11-why-log-tiny.png")

if want("2-11-why-log-peak"):
    Co = L11["coin"]; cv = np.array(Co["curve"])
    p = np.linspace(0.02, 0.98, 400); Lp = p ** 4 * (1 - p) ** 6
    assert abs(cv[cv[:, 0] == 0.4][0, 1] - Co["L04"]) < 1e-6
    f = fig("Log keeps the same best value, and turns the hill into a bowl", "10 real tumours, 4 malignant  ·  model: each tumour is malignant with chance p  ·  log = natural log", 11)
    specs = [("1  likelihood L(p)", Lp * 1000, "L(p) × 10⁻³", Co["L04"] * 1000),
             ("2  log-likelihood log L(p)", np.log(Lp), "log L(p)", Co["logL04"]),
             ("3  flip the sign: −log L(p)", -np.log(Lp), "−log L(p)", -Co["logL04"])]
    X0 = [0.075, 0.405, 0.735]
    caps = [("Peak at p = 0.4 = 4/10.", f"L(0.4) = {Co['L04']}"), ("Same peak, p = 0.4,", "because log only grows: " + str(Co['logL04']).replace("-", "−")),
            ("A bowl: walk down it (L10).", f"−log L ÷ 10 = {Co['mean_nll']} = log loss")]
    for k, (tt, yv, yl, yb) in enumerate(specs):
        a = f.add_axes((X0[k], 0.33, 0.235, 0.37)); a.plot(p, yv, color=S.NAVY, lw=3.5)
        a.axvline(0.4, color=S.GREY, ls="--", lw=2); a.scatter([0.4], [yb], s=120, color=S.RED, zorder=5)
        a.set_xlabel("p (the value we try)"); a.set_ylabel(yl); a.grid(color=S.LIGHT)
        if k == 2: a.set_ylim(0, 25)
        if k == 1: a.set_ylim(-25, 0)
        f.text(X0[k] - 0.03, 0.76, tt, fontsize=18, color=S.NAVY, fontweight="bold")
        f.text(X0[k] - 0.03, 0.17, caps[k][0], fontsize=16, color=S.NAVY, fontweight="bold")
        f.text(X0[k] - 0.03, 0.125, caps[k][1], fontsize=16, color=S.NAVY)
    save(f, "2-11-why-log-peak.png")

if want("2-11-error-vs-loss"):
    E = L11["err_loss"]
    f = fig("0-1 error only counts mistakes; log loss also counts how sure", "five real tumours, the radius-only model of this lecture  ·  log loss = −log(chance given to the true class)", 11)
    a = f.add_axes((0.07, 0.19, 0.33, 0.52)); pp = np.linspace(0.01, 1, 300)
    a.plot(pp, -np.log(pp), color=S.NAVY, lw=3.5)
    for k, rw in enumerate(E["rows"]):
        pt = rw["p"] if rw["y"] == 1 else 1 - rw["p"]
        a.scatter([pt], [rw["loss"]], s=150, color=S.RED if rw["err01"] else S.NAVY, zorder=5, edgecolor="white", lw=1.5)
        dx, dy = {0: (-0.06, 0.25), 1: (-0.13, 0.25)}.get(k, (0.03, 0.12))
        a.text(pt + dx, rw["loss"] + dy, str(k + 1), fontsize=16, fontweight="bold", color=S.RED if rw["err01"] else S.NAVY)
    a.set_xlabel("chance the model gave the TRUE class"); a.set_ylabel("log loss"); a.set_ylim(0, 4.6); a.grid(color=S.LIGHT)
    for pv in (0.1, 0.5, 0.9): a.text(0.42, 4.35 - (0.9 - pv) * 0.9, f"p = {pv} → {-np.log(pv):.3f}", fontsize=15, color=S.GREY, family=MONO)
    cols = ["#", "radius", "true", "p(malig.)", "class", "0-1 error", "log loss"]
    xs = [0.45, 0.50, 0.59, 0.66, 0.76, 0.83, 0.92]
    for x_, c_ in zip(xs, cols): f.text(x_, 0.70, c_, fontsize=15, color=S.GREY, fontweight="bold", ha="center")
    for k, rw in enumerate(E["rows"]):
        yy = 0.63 - k * 0.07; col = S.RED if rw["err01"] else S.NAVY
        vals = [str(k + 1), f"{rw['radius']:.2f}", "M" if rw["y"] else "B", f"{rw['p']:.3f}", "M" if rw["cls"] else "B", str(rw["err01"]), f"{rw['loss']:.3f}"]
        for x_, v in zip(xs, vals): f.text(x_, yy, v, fontsize=17, color=col, family=MONO, fontweight="bold", ha="center")
    f.text(0.45, 0.26, f"mean of the five:   error rate {E['err_rate']:.1f}      log loss {E['mean_loss']:.3f}", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(0.45, 0.20, f"all 569 tumours:    error rate {E['all_err']:.3f}    log loss {E['all_loss']:.3f}", fontsize=16, color=S.NAVY)
    f.text(0.45, 0.12, "M = malignant, B = benign. Red row = wrong class.", fontsize=14, color=S.GREY)
    save(f, "2-11-error-vs-loss.png")

if want("2-11-fails-versicolor"):
    V = L11["versi"]; X = np.array(V["X"]); Y = np.array(V["y"])
    f = fig("It fails here: the yes-class sits in a middle band", f"real iris flowers: 'versicolor or not?' from petal length and width  ·  test accuracy, mean of {V['splits']} random splits ({V['test']} test flowers each)", 11)
    a = f.add_axes((0.07, 0.17, 0.36, 0.58))
    gx, gy = np.meshgrid(np.linspace(0.5, 7.5, 300), np.linspace(-0.2, 2.8, 300))
    z = V["lr_b"] + V["lr_w"][0] * gx + V["lr_w"][1] * gy
    a.contourf(gx, gy, (z > 0).astype(float), levels=[-0.5, 0.5, 1.5], colors=[S.LIGHT, S.RED_T])
    a.scatter(X[Y == 0, 0], X[Y == 0, 1], s=36, marker="^", color=S.GREY, label="not versicolor")
    a.scatter(X[Y == 1, 0], X[Y == 1, 1], s=44, color=S.NAVY, label="versicolor (yes)")
    a.contour(gx, gy, z, levels=[0], colors=[S.RED], linewidths=3)
    a.set_xlabel("petal length (cm)"); a.set_ylabel("petal width (cm)"); a.legend(fontsize=14, frameon=True, loc="upper left")
    a.text(7.35, 0.02, "pink side:\nlogistic says yes", fontsize=15, color=S.RED, fontweight="bold", ha="right")
    a2 = f.add_axes((0.66, 0.30, 0.27, 0.40))
    m = V["mean"]
    bars(a2, ["logistic regression", "always say 'no'", "SVM, curved (L18)", "decision tree (L13)"],
         [m["logistic"], V["base"], m["svm"], m["tree"]], [S.RED, S.GREY, S.NAVY_M, S.NAVY], lim=1.0)
    a2.set_xlabel("test accuracy")
    f.text(0.47, 0.76, "Use instead: a tree or a curved SVM.", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.47, 0.17, f"One straight line cannot cut out a middle band:", fontsize=16, color=S.NAVY)
    f.text(0.47, 0.125, f"{m['logistic']:.1%}, worse than always saying 'no'.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "2-11-fails-versicolor.png")

# ---------------- L12: lasso (L1) vs ridge (L2) ----------------
L12v = N["L12"]
if want("2-12-diamond-circle"):
    Sh = L12v["shape"]
    Dz = load_diabetes(scaled=False); from sklearn.preprocessing import StandardScaler as _SS
    Z = _SS().fit_transform(Dz.data)[:, [2, 3]]; yd = Dz.target - Dz.target.mean()
    g1, g2 = np.meshgrid(np.linspace(-45, 55, 300), np.linspace(-45, 55, 300))
    JJ = ((Z[:, 0][None, None] * g1[..., None] + Z[:, 1][None, None] * g2[..., None] - yd) ** 2).mean(-1)
    f = fig("L1 has corners, so a weight lands on exactly 0", "weights for BMI (w₁) and blood pressure (w₂), diabetes data scaled  ·  rings = cost (MSE)  ·  shape = allowed weights", 12)
    for k, (nm, w, col) in enumerate([("L1 (lasso): a diamond", Sh["lasso"], S.NAVY), ("L2 (ridge): a circle", Sh["ridge"], S.NAVY)]):
        a = f.add_axes((0.08 + k * 0.47, 0.235, 0.36, 0.55))
        lv = sorted(set([Sh["J_ols"] + d for d in (150, 500, 1100, 2000)] + [Sh["J_la"] if k == 0 else Sh["J_ri"]]))
        a.contour(g1, g2, JJ, levels=lv, colors=S.NAVY_M, linewidths=1.4)
        a.contour(g1, g2, JJ, levels=[Sh["J_la"] if k == 0 else Sh["J_ri"]], colors=S.NAVY, linewidths=3.5)
        if k == 0:
            t_ = Sh["l1"]; a.add_patch(Polygon([(t_, 0), (0, t_), (-t_, 0), (0, -t_)], closed=True, fc=S.NAVY_T, ec=S.NAVY, lw=3, alpha=0.8))
        else:
            a.add_patch(Circle((0, 0), Sh["l2"], fc=S.NAVY_T, ec=S.NAVY, lw=3, alpha=0.8))
        a.scatter(*Sh["ols"], marker="*", s=420, color=S.NAVY, zorder=6); a.text(Sh["ols"][0] + 2, Sh["ols"][1] + 3, "no penalty", fontsize=15, color=S.NAVY)
        a.scatter(*w, s=180, color=col, zorder=7, edgecolor="white", lw=2)
        if k == 0: a.text(w[0] + 2.5, w[1] - 7, f"({w[0]:.1f}, {w[1]:.1f})", fontsize=17, color=col, fontweight="bold")
        else: a.text(w[0] - 2.5, w[1] - 9, f"({w[0]:.1f}, {w[1]:.1f})", fontsize=17, color=col, fontweight="bold", ha="right")
        a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
        a.set_xlim(-30, 55); a.set_ylim(-30, 55); a.set_aspect("equal"); a.set_xlabel("w₁ (BMI)"); a.set_ylabel("w₂ (blood pressure)")
        a.set_title(nm, fontsize=19, color=col, loc="left")
    f.text(0.06, 0.09, f"L1 touches a ring at a corner: w₂ = 0 exactly.", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(0.53, 0.09, f"L2 touches on a smooth side: both weights stay.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "2-12-diamond-circle.png")

if want("2-12-paths"):
    Pp = L12v["paths"]; la = np.array(Pp["la"]); ri = np.array(Pp["ri"])
    f = fig(f"Stronger penalty: lasso drops weights to 0, ridge only shrinks", "all 10 diabetes features, scaled  ·  each line = one weight  ·  λ (lambda) = penalty strength, grows to the right", 12)
    for k, (al, co, mk, nm) in enumerate([(Pp["la_alphas"], la, Pp["mark_l"], "lasso (L1)"), (Pp["ri_alphas"], ri, Pp["mark_r"], "ridge (L2)")]):
        a = f.add_axes((0.07 + k * 0.48, 0.25, 0.40, 0.50))
        for j in range(co.shape[0]):
            a.plot(al, co[j], lw=2.5, color=S.NAVY if Pp["names"][j] in ("bmi", "s5") else S.NAVY_M, alpha=1 if Pp["names"][j] in ("bmi", "s5") else 0.6)
        a.set_xscale("log"); a.axhline(0, color=S.GREY, lw=1); a.axvline(mk, color=S.RED, ls="--", lw=2.5)
        a.set_xlabel("λ (log scale)"); a.set_ylabel("weight"); a.grid(color=S.LIGHT); a.set_title(nm, fontsize=19, color=S.NAVY, loc="left")
        z = Pp["zeros_l"] if k == 0 else Pp["zeros_r"]
        a.text(mk * 1.15, a.get_ylim()[0] * 0.55, f"at the red line:\n{z} of 10 weights = 0", fontsize=16, color=S.RED, fontweight="bold", va="top",
               bbox=dict(fc="white", ec="none", pad=2))
        for j, nmj in enumerate(Pp["names"]):
            if nmj in ("bmi", "s5"):
                j0 = int(np.argmin(al)); a.text(al[j0] * 1.15, co[j][j0] - 4.6, nmj, fontsize=15, color=S.NAVY, fontweight="bold")
    f.text(0.07, 0.10, f"Lasso keeps {', '.join(Pp['kept_l'])}: it picks features. Ridge keeps all 10, small.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "2-12-paths.png")

# ---------------- L13: one tree vs many trees ----------------
if want("2-13-fails-forest"):
    Fo = N["L13"]["forest"]
    f = fig("It fails here: one full tree is shaky; many trees voting are steadier", f"real breast-cancer data, {Fo['splits']} random train/test splits ({Fo['test']} test tumours each)  ·  random forest = many trees (Lecture 28)", 13)
    a = f.add_axes((0.08, 0.17, 0.50, 0.56)); k = np.arange(1, Fo["splits"] + 1)
    a.plot(k, Fo["tree"], "o-", color=S.RED, lw=2.5, ms=9, label=f"one full tree: mean {Fo['tree_mean']:.1%}")
    a.plot(k, Fo["rf"], "s-", color=S.NAVY, lw=2.5, ms=9, label=f"random forest: mean {Fo['rf_mean']:.1%}")
    a.set_xlabel("split number"); a.set_ylabel("test accuracy"); a.set_ylim(0.85, 1.0); a.grid(color=S.LIGHT); a.legend(fontsize=15, frameon=False, loc="lower center", ncol=2)
    a.set_xticks([1, 5, 10, 15, 20])
    f.text(0.63, 0.70, f"One tree: {Fo['tree_lo']:.1%} to {Fo['tree_hi']:.1%}", fontsize=18, color=S.RED, fontweight="bold")
    f.text(0.63, 0.64, f"Forest:   {Fo['rf_lo']:.1%} to {Fo['rf_hi']:.1%}", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.63, 0.53, f"{Fo['n_roots']} different first questions:", fontsize=17, color=S.NAVY)
    for j, rt in enumerate(Fo["roots"]): f.text(0.65, 0.47 - j * 0.045, "• " + rt, fontsize=15, color=S.GREY)
    f.text(0.63, 0.18, f"Forest better in {Fo['rf_wins']} of {Fo['splits']} splits.", fontsize=17, color=S.NAVY, fontweight="bold")
    save(f, "2-13-fails-forest.png")

# ---------------- L14: tree vs a straight line ----------------
if want("2-14-fails-line"):
    st = L14["stair"]; X = np.array(st["X"]); Y = np.array(st["y"]); Vl = L14["vsline"]
    t = DecisionTreeClassifier(max_depth=4, random_state=0).fit(X, Y)
    f = fig("It fails here: a slanted border needs a line, not a staircase", "left: 200 synthetic points, true border y = x  ·  right: real breast-cancer data, 20 random splits", 14)
    a = f.add_axes((0.06, 0.15, 0.32, 0.58))
    gx, gy = np.meshgrid(np.linspace(0, 10, 300), np.linspace(0, 10, 300))
    Pz = t.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
    a.contourf(gx, gy, Pz, levels=[-0.5, 0.5, 1.5], colors=[S.LIGHT, S.NAVY_T])
    a.scatter(X[Y == 1, 0], X[Y == 1, 1], s=26, color=S.NAVY); a.scatter(X[Y == 0, 0], X[Y == 0, 1], s=26, marker="^", color=S.GREY)
    a.plot([0, 10], [0, 10], color=S.RED, lw=3, ls="--"); a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_aspect("equal")
    a.set_xlabel("feature 1 (synthetic)"); a.set_ylabel("feature 2 (synthetic)")
    a.set_title(f"tree {st['acc_tree']:.1%} vs line {st['acc_line']:.1%}", fontsize=17, color=S.NAVY, loc="left")
    a2 = f.add_axes((0.50, 0.17, 0.30, 0.56)); k = np.arange(1, Vl["splits"] + 1)
    a2.plot(k, Vl["tree"], "o-", color=S.RED, lw=2.5, ms=8, label=f"pruned tree: {Vl['tree_mean']:.1%}")
    a2.plot(k, Vl["line"], "s-", color=S.NAVY, lw=2.5, ms=8, label=f"logistic regression: {Vl['line_mean']:.1%}")
    a2.set_ylim(0.86, 1.0); a2.set_xlabel("split number"); a2.set_ylabel("test accuracy"); a2.grid(color=S.LIGHT)
    a2.legend(fontsize=14, frameon=False, loc="lower right"); a2.set_xticks([1, 5, 10, 15, 20])
    f.text(0.83, 0.62, "Line wins", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.83, 0.56, f"{Vl['line_wins']} of {Vl['splits']}", fontsize=24, color=S.NAVY, fontweight="bold")
    f.text(0.83, 0.42, "Use instead:", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(0.83, 0.37, "a line (L11),", fontsize=16, color=S.NAVY)
    f.text(0.83, 0.32, "or many trees", fontsize=16, color=S.NAVY)
    f.text(0.83, 0.27, "(forest, L28).", fontsize=16, color=S.NAVY)
    save(f, "2-14-fails-line.png")
