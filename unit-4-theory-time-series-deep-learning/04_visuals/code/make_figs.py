"""make_figs.py: every figure (1920x1080 PNG) of Machine Learning (PEC-CS701E) Unit 4, Lectures 30-39.
Reads u4_numbers.json (made by make_numbers.py). Every number drawn comes from that file or nn_numbers.py.
Each picture: a hook line on top in plain words (big), the formal term small under it, labelled axes, footer.
Run: python3 make_figs.py   (about 20 s)"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/mnt/project-files/course-materials/machine-learning-v2/shared")
sys.path.insert(0, HERE)
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch
import nn_numbers as NN
import nn_draw as D

S.setup()
OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "u4_numbers.json")))
MONO = "DejaVu Sans Mono"
plt.rcParams.update({"xtick.labelsize": 15, "ytick.labelsize": 15, "axes.labelsize": 17, "legend.fontsize": 15})


def fig_(hook, formal, lec):
    f = plt.figure(figsize=S.FIGSIZE, dpi=S.DPI)
    S.title(f, hook, formal)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 4 · Lecture {lec} · SKF")
    return f


def save(f, name):
    S.save(f, os.path.join(OUT, name)); print("wrote", name)


def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=18, bold=True, ec=None):
    f.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure,
                                    facecolor=fc, edgecolor=ec or fc, lw=2))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")


# ============================ L30 PAC ============================
def l30():
    L = N["L30"]; M = L["mango"]
    # the mango rule: true threshold 60, learned threshold = smallest ripe softness seen
    f = fig_("Your rule is wrong only in the gap you never tasted", "PAC learning: error of the learned threshold t̂ = share of mangoes between 60 and t̂", 30)
    a = f.add_axes((0.06, 0.30, 0.88, 0.36))
    x = np.array([8, 29, 38, 44, 49, 57, 66, 71, 81, 85, 88, 93])     # 12 tasted mangoes (example numbers)
    t_hat = x[x >= 60].min()
    a.axvspan(60, t_hat, color=S.RED_T, zorder=0)
    a.axvline(60, color=S.NAVY, lw=3); a.axvline(t_hat, color=S.RED, lw=3, ls="--")
    for v in x:
        ripe = v >= 60
        a.scatter([v], [0], s=420, color=S.NAVY if ripe else S.WHITE, edgecolors=S.NAVY, lw=2.5, zorder=3)
    a.text(59, 0.75, "true rule:\nripe if softness ≥ 60", ha="right", va="center", fontsize=17, color=S.NAVY, fontweight="bold")
    a.text(t_hat + 1, 0.75, f"learned rule:\nripe if softness ≥ {t_hat}", ha="left", va="center", fontsize=17, color=S.RED, fontweight="bold")
    a.text(t_hat + 2, -0.55, f"gap = {t_hat - 60} of 100, so error = {(t_hat - 60) / 100:.2f}", ha="left", fontsize=16, color=S.RED, fontweight="bold")
    a.set_xlim(0, 101); a.set_ylim(-1, 1.2); a.set_yticks([]); a.spines["left"].set_visible(False)
    a.set_xlabel("softness score of a mango (1 = hard, 100 = very soft)")
    f.text(0.06, 0.13, "Filled dot = tasted and ripe.  Empty dot = tasted and not ripe.  12 mangoes (example numbers).",
           fontsize=16, color=S.NAVY)
    save(f, "4-30-mango-rule.png")

    sim = L["sim"]
    f = fig_(f"Taste {M['m']} mangoes and a bad rule is very rare", "PAC simulation: share of 4,000 runs whose error > ε = 0.1, versus m", 30)
    a = f.add_axes((0.08, 0.13, 0.58, 0.66))
    a.plot(sim["m"], sim["share"], "o-", color=S.NAVY, lw=3, ms=9, label="simulation (4,000 runs each)")
    a.plot(sim["m"], sim["theory"], "--", color=S.GREY, lw=2.5, label="exact chance 0.89^m")
    a.axhline(0.05, color=S.RED, lw=2, ls=":"); a.text(98, 0.065, "δ = 0.05", color=S.RED, ha="right", fontsize=16, fontweight="bold")
    a.axvline(sim["m_true"], color=S.RED, lw=2, alpha=0.6)
    a.set_xlabel("m = number of mangoes tasted"); a.set_ylabel("share of runs with error > 0.1")
    a.legend(frameon=False, loc="upper right"); a.grid(color=S.LIGHT)
    f.text(0.70, 0.70, f"Below δ from m = {sim['m_true']}", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.62, "(this one easy rule family)", fontsize=16, color=S.GREY)
    f.text(0.70, 0.48, f"The PAC formula with |H| = 100\nasks for m = {M['m']}:", fontsize=18, color=S.NAVY, linespacing=1.5)
    f.text(0.70, 0.355, "a safe, larger number.", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.17, "Formula = a guarantee\nfor ANY rule family\nof that size.", fontsize=16, color=S.GREY, linespacing=1.4)
    save(f, "4-30-pac-sim.png")


# ============================ L31 VC ============================
def line_for(w, b, ax, col):
    xs = np.linspace(0, 8, 50)
    if abs(w[1]) > 1e-9: ax.plot(xs, -(w[0] * xs + b) / w[1], color=col, lw=2.5)
    else: ax.axvline(-b / w[0], color=col, lw=2.5)


def l31():
    L = N["L31"]; P = np.array(L["three"]["points"])
    f = fig_("3 points: a straight line makes all 8 labellings", "shattering: a line separates every +/− pattern of these 3 points, so VC dimension of lines in 2-D ≥ 3", 31)
    for k, d in enumerate(L["three"]["labs"]):
        a = f.add_axes((0.04 + (k % 4) * 0.24, 0.47 - (k // 4) * 0.345, 0.2, 0.27))
        if d["w"] is not None: line_for(d["w"], d["b"], a, S.GREY)
        for (x, y), l in zip(P, d["lab"]):
            a.scatter([x], [y], s=380, color=S.NAVY if l else S.WHITE, edgecolors=S.NAVY, lw=2.5, zorder=3)
            a.text(x, y, "+" if l else "−", ha="center", va="center", fontsize=17, color="white" if l else S.NAVY, fontweight="bold", zorder=4)
        a.set_xlim(0, 8); a.set_ylim(0, 8); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"pattern {k + 1}: " + "".join("+" if l else "−" for l in d["lab"]), fontsize=16, color=S.NAVY)
    f.text(0.04, 0.06, "Navy (+) one side of the line, white (−) the other. Patterns 1 and 8 need no line.", fontsize=16, color=S.NAVY)
    save(f, "4-31-shatter-three.png")

    P4 = np.array(L["four"]["points"]); lab = L["four"]["lab"]
    f = fig_("4 points in a square: no line can split + from −", f"the XOR pattern; a line makes only {L['four']['made']} of the 16 patterns, so these 4 points are not shattered", 31)
    a = f.add_axes((0.08, 0.13, 0.40, 0.66))
    for (x, y), l in zip(P4, lab):
        a.scatter([x], [y], s=900, color=S.NAVY if l else S.WHITE, edgecolors=S.NAVY, lw=3, zorder=3)
        a.text(x, y, "+" if l else "−", ha="center", va="center", fontsize=24, color="white" if l else S.NAVY, fontweight="bold", zorder=4)
    for xs, ys in [([0.5, 7.5], [7.5, 0.5]), ([0.5, 7.5], [3.0, 5.0]), ([4.0, 4.5], [0.3, 7.7])]:
        a.plot(xs, ys, color=S.RED, lw=2.5, ls="--")
    a.set_xlim(0, 8); a.set_ylim(0, 8); a.set_xlabel("feature 1"); a.set_ylabel("feature 2")
    a.text(7.6, 7.4, "wrong", color=S.RED, fontsize=17, ha="right", fontweight="bold")
    f.text(0.55, 0.70, "Every red line leaves a + and a −", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.55, 0.64, "on the same side.", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.55, 0.50, f"Lines make {L['four']['made']} of 16 patterns here.", fontsize=18, color=S.NAVY)
    f.text(0.55, 0.43, "Missing: + − + − and − + − +.", fontsize=18, color=S.NAVY)
    f.text(0.55, 0.28, "Other 4-point shapes fail too,", fontsize=18, color=S.NAVY)
    f.text(0.55, 0.22, "so VC dimension of lines in 2-D = 3.", fontsize=19, color=S.RED, fontweight="bold")
    save(f, "4-31-four-xor.png")

    f = fig_("On a number line: a cut-off holds 1 point, a range holds 2", "VC dimension: thresholds x ≥ t give 1; intervals a ≤ x ≤ b give 2", 31)
    a = f.add_axes((0.06, 0.48, 0.88, 0.25)); b = f.add_axes((0.06, 0.13, 0.88, 0.25))
    for ax in (a, b):
        ax.set_xlim(0, 10); ax.set_ylim(-1.5, 1.3); ax.set_yticks([]); ax.spines["left"].set_visible(False)
        ax.set_xticks(range(0, 11))
    for x, l in [(2, 1), (5, 0)]:
        a.scatter([x], [0], s=600, color=S.NAVY if l else S.WHITE, edgecolors=S.RED, lw=3, zorder=3)
        a.text(x, 0, "+" if l else "−", ha="center", va="center", fontsize=20, color="white" if l else S.NAVY, fontweight="bold", zorder=4)
    a.annotate("", xy=(9.6, 0.65), xytext=(5.6, 0.65), arrowprops=dict(arrowstyle="->", color=S.GREY, lw=2.5))
    a.text(5.6, 1.0, "a threshold says + only to the RIGHT of t", fontsize=16, color=S.GREY)
    a.text(0.1, -0.95, "2 points labelled (+, −): no threshold can do it. So VC = 1.", fontsize=17, color=S.RED, fontweight="bold")
    for x, l in [(2, 1), (5, 0), (8, 1)]:
        b.scatter([x], [0], s=600, color=S.NAVY if l else S.WHITE, edgecolors=S.RED, lw=3, zorder=3)
        b.text(x, 0, "+" if l else "−", ha="center", va="center", fontsize=20, color="white" if l else S.NAVY, fontweight="bold", zorder=4)
    b.plot([1.5, 8.5], [0.65, 0.65], color=S.GREY, lw=4); b.text(5, 0.95, "one interval [a, b] must cover both + points, so it covers the − too", ha="center", fontsize=16, color=S.GREY)
    b.text(0.1, -0.95, "3 points labelled (+, −, +): no interval can do it. 2 points: all 4 work. So VC = 2.", fontsize=17, color=S.RED, fontweight="bold")
    save(f, "4-31-lines-intervals.png")


# ============================ L32 bias-variance + regularisation ============================
def l32():
    bv = N["L32"]["bv"]; xt = np.array(bv["xt"]); ft = np.array(bv["ft"])
    xs = np.array(bv["xs"])
    f = fig_("Too simple misses the shape; too wiggly changes every time",
             f"bias–variance: 20 fits, each on a fresh set of {bv['n']} noisy points at the same x; true curve sin(2πx) (synthetic)", 32)
    for k, (d, name) in enumerate([(1, "degree 1: high bias"), (3, "degree 3: just right"), (9, "degree 9: high variance")]):
        a = f.add_axes((0.07 + k * 0.32, 0.23, 0.26, 0.53))
        for y in bv["fits"][str(d)]: a.plot(xt, y, color=S.RED if d == 9 else S.NAVY_M, lw=1.2, alpha=0.5)
        a.plot(xt, ft, color=S.NAVY, lw=4)
        a.plot(xt, bv["avg"][str(d)], color=S.RED, lw=2.5, ls="--")
        a.set_ylim(-2.2, 2.2); a.set_xlabel("x"); a.set_title(name, fontsize=18, color=S.RED if d != 3 else S.NAVY)
        if k == 0: a.set_ylabel("y")
    f.text(0.07, 0.06, "thick navy = truth   ·   thin lines = 20 fits   ·   red dashes = average of 300 fits", fontsize=15, color=S.NAVY)
    save(f, "4-32-fits.png")

    degs = bv["degs"]
    f = fig_(f"Total error is lowest at degree {bv['best']}", f"expected test error = bias² + variance + noise σ²  ({bv['runs']} simulated training sets per degree, synthetic)", 32)
    a = f.add_axes((0.09, 0.14, 0.58, 0.64))
    a.plot(degs, bv["bias2"], "o-", color=S.NAVY, lw=3, ms=8, label="bias² (missing the shape)")
    a.plot(degs, bv["var"], "s-", color=S.RED, lw=3, ms=8, label="variance (changing every time)")
    a.plot(degs, bv["total"], "D-", color=S.GREY, lw=3.5, ms=8, label=f"total = bias² + variance + {bv['noise']:.2f}")
    a.plot(degs, bv["train_mse"], "^--", color=S.NAVY_M, lw=2, ms=7, label="training error (keeps falling)")
    a.axvline(bv["best"], color=S.NAVY, ls=":", lw=2); a.set_ylim(-0.02, 0.72); a.set_xticks(degs)
    a.set_xlabel("model complexity: polynomial degree"); a.set_ylabel("error"); a.legend(frameon=False, loc="upper left")
    a.grid(color=S.LIGHT)
    f.text(0.71, 0.70, "Degree 1", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.71, 0.65, f"bias² {bv['bias2'][0]:.4f}, variance {bv['var'][0]:.4f}", fontsize=16, color=S.NAVY)
    f.text(0.71, 0.54, f"Degree {bv['best']}", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.71, 0.49, f"bias² {bv['bias2'][2]:.4f}, variance {bv['var'][2]:.4f}", fontsize=16, color=S.NAVY)
    f.text(0.71, 0.38, "Degree 9", fontsize=19, color=S.RED, fontweight="bold")
    f.text(0.71, 0.33, f"bias² {bv['bias2'][8]:.4f}, variance {bv['var'][8]:.4f}", fontsize=16, color=S.NAVY)
    f.text(0.71, 0.20, f"Noise σ² = {bv['noise']:.2f} stays:\nno model removes it.", fontsize=16, color=S.GREY)
    save(f, "4-32-bv-curve.png")

    P = N["L32"]["paths"]; al = np.array(P["alphas"]); las = np.array(P["lasso"]); rid = np.array(P["ridge"])
    f = fig_("Lasso pushes weights to exactly zero; Ridge only shrinks them", "regularisation paths on the diabetes data (10 features, scaled); λ grows to the right", 32)
    for k, (C, name) in enumerate([(rid, "Ridge (L2): all shrink, none reach 0"), (las, "Lasso (L1): weights hit 0 one by one")]):
        a = f.add_axes((0.08 + k * 0.48, 0.21, 0.40, 0.55))
        for j, row in enumerate(C):
            hot = P["names"][j] in ("bmi", "s5")
            a.semilogx(al, row, color=S.RED if hot else S.NAVY_M, lw=3 if hot else 1.6)
        a.axhline(0, color=S.GREY, lw=1); a.set_xlabel("λ (strength of the penalty)")
        if k == 0: a.set_ylabel("weight of each feature")
        a.set_title(name, fontsize=17, color=S.NAVY)
    f.text(0.08, 0.07, "Red lines: bmi and s5 (blood serum), the two strongest features, kept longest.", fontsize=15, color=S.RED)
    save(f, "4-32-paths.png")


# ============================ L33 time series ============================
def co2_dates():
    t = N["L33"]["series"]["t"]
    return np.array([int(s[:4]) + (int(s[5:]) - 1) / 12 for s in t])


def l33():
    L = N["L33"]; T = co2_dates(); y = np.array(L["series"]["y"])
    f = fig_(f"Air CO₂ rose {L['rise']} ppm in 44 years, with a yearly wave", "Mauna Loa monthly CO₂, March 1958 to December 2001 (NOAA / Scripps)", 33)
    a = f.add_axes((0.08, 0.14, 0.86, 0.64))
    a.plot(T, y, color=S.NAVY, lw=1.8)
    a.set_xlabel("year"); a.set_ylabel("CO₂ (ppm, parts per million)"); a.grid(color=S.LIGHT)
    ins = f.add_axes((0.14, 0.50, 0.27, 0.24))
    sl = slice(len(y) - 36, len(y)); ins.plot(T[sl], y[sl], color=S.RED, lw=2.5, marker="o", ms=4)
    ins.set_title("zoom: last 3 years", fontsize=15, color=S.RED); ins.tick_params(labelsize=13)
    save(f, "4-33-co2.png")

    dec = L["dec"]; tr = np.array(dec["trend"]); tr[tr < 0] = np.nan
    f = fig_("Split the series: a slow climb, a yearly wave, and leftover noise", "additive decomposition: y = trend + seasonal + residual (period 12 months)", 33)
    parts = [(tr, "trend (ppm)", S.NAVY), (np.array(dec["seasonal"]), "seasonal (ppm)", S.NAVY_M), (np.array(dec["resid"]), "residual (ppm)", S.GREY)]
    for k, (v, name, c) in enumerate(parts):
        a = f.add_axes((0.08, [0.60, 0.355, 0.12][k], 0.62, 0.17))
        sl = slice(None) if k != 1 else slice(len(v) - 60, len(v))
        a.plot(T[sl], v[sl], color=c, lw=2.5 if k == 1 else 2, marker="o" if k == 1 else None, ms=4); a.set_ylabel(name, fontsize=15); a.grid(color=S.LIGHT)
        if k == 0: a.set_xticklabels([])
        if k == 1: a.tick_params(axis="x", labelsize=13)
    mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    f.text(0.74, 0.70, "Yearly wave", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.74, 0.64, f"peak in {mon[dec['peak_month'] - 1]}, lowest in {mon[dec['low_month'] - 1]}", fontsize=17, color=S.NAVY)
    f.text(0.74, 0.59, f"swing {dec['swing']} ppm", fontsize=17, color=S.NAVY)
    f.text(0.74, 0.45, "Why? Northern forests", fontsize=17, color=S.GREY)
    f.text(0.74, 0.40, "take in CO₂ in summer.", fontsize=17, color=S.GREY)
    f.text(0.74, 0.27, "Middle panel: zoom on", fontsize=15, color=S.GREY)
    f.text(0.74, 0.23, "the last 5 years (1997–2001).", fontsize=15, color=S.GREY)
    save(f, "4-33-decompose.png")

    f = fig_("Raw CO₂ remembers everything; the monthly change forgets fast", "autocorrelation (ACF) up to lag 36, raw series vs differenced series", 33)
    for k, (v, name) in enumerate([(L["acf"], f"raw: ADF p = {L['adf']['raw']}  (not stationary)"), (L["acf_diff"], f"differenced: ADF p = {L['adf']['diff']}  (stationary)")]):
        a = f.add_axes((0.09 + k * 0.48, 0.21, 0.39, 0.55))
        lags = np.arange(len(v)); a.vlines(lags, 0, v, color=S.NAVY if k else S.RED, lw=3); a.axhline(0, color=S.GREY, lw=1)
        for j in (12, 24, 36): a.axvline(j, color=S.LIGHT, lw=1.5, zorder=0)
        a.set_ylim(-1, 1.05); a.set_xlabel("lag (months back)"); a.set_title(name, fontsize=17, color=S.RED if k == 0 else S.NAVY)
        if k == 0: a.set_ylabel("correlation with itself")
    f.text(0.09, 0.07, "Peaks at lags 12, 24, 36 on the right: the yearly wave.", fontsize=16, color=S.NAVY)
    save(f, "4-33-acf.png")


# ============================ L34 lags + ARIMA ============================
def l34():
    L = N["L34"]
    f = fig_("Slide a window along the series; each stop gives one table row", "sliding window: lag features (past values) as inputs, the next value as the target (example numbers)", 34)
    x = L["toy"]["x"]
    for i, v in enumerate(x):
        box(f, 0.06 + i * 0.1, 0.62, 0.08, 0.09, str(v), fc=S.LIGHT, tc=S.NAVY, fs=24)
        f.text(0.10 + i * 0.1, 0.575, f"day {i + 1}", ha="center", fontsize=15, color=S.GREY)
    f.patches.append(Rectangle((0.055, 0.613), 0.29, 0.105, transform=f.transFigure, fill=False, edgecolor=S.RED, lw=3, ls="--"))
    f.text(0.06, 0.75, "window: 2 days in, the next day out", fontsize=17, color=S.RED, fontweight="bold")
    hdr = ["lag 2", "lag 1", "target"]
    for j, h in enumerate(hdr): box(f, 0.12 + j * 0.13, 0.44, 0.12, 0.07, h, fs=18)
    for i, r in enumerate(L["toy"]["rows"]):
        for j, v in enumerate(r):
            box(f, 0.12 + j * 0.13, 0.36 - i * 0.075, 0.12, 0.065, str(v), fc=S.RED_T if (i == 0) else S.LIGHT, tc=S.NAVY, fs=20)
    f.text(0.56, 0.50, "Tea stall, cups sold per day (example)", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.56, 0.43, "Row 1 = the first window stop:", fontsize=17, color=S.NAVY)
    f.text(0.56, 0.38, "inputs 1, 2  →  target 3", fontsize=19, color=S.RED, fontweight="bold", family=MONO)
    f.text(0.56, 0.29, "6 days give 4 rows.", fontsize=17, color=S.NAVY)
    f.text(0.56, 0.23, "Now ANY regression model", fontsize=17, color=S.NAVY)
    f.text(0.56, 0.18, "from Unit 2 can forecast.", fontsize=17, color=S.NAVY)
    save(f, "4-34-sliding-window.png")

    A = L["arima"]; T = co2_dates(); y = np.array(N["L33"]["series"]["y"])
    tt = T[-24:]
    f = fig_("The model with a yearly part follows the wave; plain ARIMA misses it", "24-month forecast of Mauna Loa CO₂ (2000–2001), trained on 1958–1999", 34)
    a = f.add_axes((0.08, 0.14, 0.62, 0.64))
    a.plot(T[-84:-24], y[-84:-24], color=S.GREY, lw=2, label="training data (last 5 years)")
    a.plot(tt, A["test"], color=S.NAVY, lw=4, label="real (held back)")
    a.plot(tt, A["plain"], color=S.RED, lw=2.5, ls="--", label=f"ARIMA(1,1,1): error {A['mae_plain']} ppm")
    a.plot(tt, A["seas"], color=S.NAVY_M, lw=2.5, ls=":", marker="o", ms=5, label=f"+ yearly part: error {A['mae_seas']} ppm")
    a.set_xlabel("year"); a.set_ylabel("CO₂ (ppm)"); a.legend(frameon=False, loc="upper left", fontsize=14); a.grid(color=S.LIGHT)
    f.text(0.74, 0.70, "Mean error (ppm)", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.74, 0.64, "24 months ahead:", fontsize=16, color=S.GREY)
    f.text(0.74, 0.59, f"plain ARIMA: {A['mae_plain']}", fontsize=17, color=S.RED)
    f.text(0.74, 0.54, f"ARIMA + yearly part: {A['mae_seas']}", fontsize=17, color=S.NAVY)
    f.text(0.74, 0.45, "1 month ahead (easier):", fontsize=16, color=S.GREY)
    f.text(0.74, 0.40, f"lag table + regression: {L['lag']['mae']}", fontsize=17, color=S.NAVY)
    f.text(0.74, 0.29, "Lower is better.", fontsize=16, color=S.GREY)
    f.text(0.74, 0.24, "Yearly part = seasonal terms.", fontsize=16, color=S.GREY)
    save(f, "4-34-forecast.png")


# ============================ L35 neuron, activations ============================
def l35():
    U = N["L35"]["umb"]
    f = fig_("One neuron: multiply, add, then squash", "artificial neuron: z = w₁x₁ + w₂x₂ + b, output a = σ(z)  (rain example, example numbers)", 35)
    a = f.add_axes((0.03, 0.08, 0.94, 0.72)); a.set_xlim(0, 10); a.set_ylim(0, 6); a.axis("off")
    for (yy, lab, v) in [(4.5, "x₁ cloud cover", U["x"][0]), (1.5, "x₂ humidity", U["x"][1])]:
        a.add_patch(Circle((1.4, yy), 0.55, color=S.NAVY)); a.text(1.4, yy, f"{v}", color="white", ha="center", va="center", fontsize=22, fontweight="bold")
        a.text(1.4, yy + 0.85, lab, ha="center", fontsize=17, color=S.NAVY)
    for (yy, w) in [(4.5, U["w"][0]), (1.5, U["w"][1])]:
        a.annotate("", xy=(4.4, 3.0), xytext=(1.95, yy), arrowprops=dict(arrowstyle="->", color=S.NAVY, lw=2.5))
        a.text(3.0, (yy + 3) / 2 + (0.35 if yy > 3 else -0.45), f"× {w}", fontsize=20, color=S.RED, fontweight="bold")
    a.add_patch(Circle((5.0, 3.0), 0.75, color=S.NAVY_T)); a.text(5.0, 3.0, "Σ + b", ha="center", va="center", fontsize=20, color=S.NAVY, fontweight="bold")
    a.text(5.0, 1.9, f"b = {U['b']}", ha="center", fontsize=17, color=S.NAVY)
    a.annotate("", xy=(6.9, 3.0), xytext=(5.8, 3.0), arrowprops=dict(arrowstyle="->", color=S.NAVY, lw=2.5))
    a.text(6.35, 3.25, f"z = {U['z']:.2f}", ha="center", fontsize=18, color=S.NAVY, fontweight="bold")
    a.add_patch(FancyBboxPatch((6.95, 2.5), 1.2, 1.0, boxstyle="round,pad=0.05", color=S.LIGHT)); a.text(7.55, 3.0, "σ(z)", ha="center", va="center", fontsize=20, color=S.NAVY, fontweight="bold")
    a.annotate("", xy=(9.0, 3.0), xytext=(8.25, 3.0), arrowprops=dict(arrowstyle="->", color=S.NAVY, lw=2.5))
    a.text(9.45, 3.0, f"{U['h']:.4f}", ha="center", va="center", fontsize=22, color=S.RED, fontweight="bold")
    a.text(9.45, 2.4, "chance of rain", ha="center", fontsize=15, color=S.GREY)
    a.text(0.2, 0.2, f"z = {U['w'][0]}×{U['x'][0]} + ({U['w'][1]})×{U['x'][1]} + {U['b']} = {U['z']:.2f}      a = σ({U['z']:.2f}) = 1 / (1 + e^−{U['z']:.2f}) = {U['h']:.4f}",
           fontsize=17, color=S.NAVY, family=MONO)
    save(f, "4-35-neuron.png")

    z = np.array(N["L35"]["act"]["z"]); sg = 1 / (1 + np.exp(-z))
    f = fig_("Three squash functions, and how steep each one is", "activation functions (solid) and their slopes, the derivatives (dashed)", 35)
    acts = [("sigmoid  σ(z) = 1/(1+e^−z)", sg, sg * (1 - sg), (-0.1, 1.1), "slope ≤ 0.25"),
            ("tanh(z)", np.tanh(z), 1 - np.tanh(z) ** 2, (-1.1, 1.1), "slope ≤ 1"),
            ("ReLU(z) = max(0, z)", np.maximum(0, z), (z > 0).astype(float), (-0.5, 6), "slope 0 or 1")]
    for k, (name, v, d, yl, note) in enumerate(acts):
        a = f.add_axes((0.06 + k * 0.32, 0.15, 0.27, 0.6))
        a.plot(z, v, color=S.NAVY, lw=3.5, label="value"); a.plot(z, d, color=S.RED, lw=2.5, ls="--", label="slope")
        a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1); a.set_ylim(*yl); a.set_xlabel("z (weighted sum)")
        a.set_title(name, fontsize=17, color=S.NAVY); a.text(-5.8, yl[1] * 0.85, note, fontsize=16, color=S.RED, fontweight="bold")
        if k == 0: a.legend(frameon=False, loc="center left")
    save(f, "4-35-activations.png")

    V = N["L35"]["vanish"]; Dp = N["L35"]["deep"]
    f = fig_("8 sigmoid layers do not learn; tanh and ReLU do", "vanishing gradients: slopes multiply layer by layer (8×8 digits, 8 hidden layers of 16)", 35)
    a = f.add_axes((0.07, 0.15, 0.38, 0.6))
    a.semilogy(V["layers"], V["sig"], "o-", color=S.RED, lw=3, ms=8)
    a.set_xlabel("number of sigmoid layers"); a.set_ylabel("best-case slope product 0.25ⁿ"); a.grid(color=S.LIGHT)
    a.text(1.2, 1e-5, f"10 layers:\n{V['s10']:.1e}", ha="left", fontsize=16, color=S.RED, fontweight="bold")
    b = f.add_axes((0.55, 0.15, 0.40, 0.6))
    for act, c, ls in [("logistic", S.RED, "-"), ("tanh", S.NAVY_M, "--"), ("relu", S.NAVY, "-")]:
        cu = Dp[act]["curve"]; b.plot(range(1, len(cu) + 1), cu, color=c, lw=3, ls=ls,
                                      label=f"{'sigmoid' if act == 'logistic' else act}: test accuracy {Dp[act]['acc'] * 100:.1f}%")
    b.set_xlabel("training pass (epoch)"); b.set_ylabel("training loss"); b.legend(frameon=False, loc="upper right", fontsize=14); b.grid(color=S.LIGHT)
    b.set_ylim(0, 2.6)
    save(f, "4-35-vanishing.png")

    # picture of the interactive (same numbers as the HTML)
    vals = N["L35"]["vals"]; zz = 1.5
    f = fig_("Move z and watch each squash and its slope", "4-35-activation-interactive.html: slider for z from −6 to 6 (picture at z = 1.5)", 35)
    f.patches.append(FancyBboxPatch((0.05, 0.12), 0.9, 0.68, boxstyle="round,pad=0,rounding_size=0.01", transform=f.transFigure,
                                    facecolor="#F9FAFB", edgecolor=S.LIGHT, lw=2, zorder=-10))
    f.text(0.08, 0.74, "z =", fontsize=20, color=S.NAVY, fontweight="bold")
    sl = f.add_axes((0.13, 0.725, 0.6, 0.04)); sl.set_xlim(-6, 6); sl.set_ylim(0, 1); sl.axis("off")
    sl.plot([-6, 6], [0.5, 0.5], color=S.LIGHT, lw=8, solid_capstyle="round"); sl.plot([-6, zz], [0.5, 0.5], color=S.NAVY, lw=8, solid_capstyle="round")
    sl.scatter([zz], [0.5], s=500, color=S.RED, zorder=3)
    f.text(0.76, 0.74, f"{zz}", fontsize=22, color=S.RED, fontweight="bold")
    v = vals["1.5"]
    for k, (name, val, dv) in enumerate([("sigmoid", v["sig"], v["dsig"]), ("tanh", v["tanh"], v["dtanh"]), ("ReLU", v["relu"], v["drelu"])]):
        a = f.add_axes((0.08 + k * 0.30, 0.2, 0.24, 0.42))
        fn = [lambda t: 1 / (1 + np.exp(-t)), np.tanh, lambda t: np.maximum(0, t)][k]
        a.plot(z, fn(z), color=S.NAVY, lw=3); a.scatter([zz], [val], s=200, color=S.RED, zorder=3)
        a.plot([zz - 1.5, zz + 1.5], [val - 1.5 * dv, val + 1.5 * dv], color=S.RED, lw=2.5, ls="--")
        a.set_title(f"{name}: value {val:.4f}, slope {dv:.4f}", fontsize=15, color=S.NAVY); a.set_ylim(-1.2, 1.6 if k < 2 else 6.2)
        a.tick_params(labelsize=13)
    save(f, "4-35-activation-interactive-preview.png")


# ============================ L36 network ============================
def l36():
    f = fig_("Our tiny network: 2 inputs, 2 hidden neurons, 1 output", "a 2-2-1 multilayer perceptron with sigmoid neurons; all starting numbers", 36)
    D.draw_net(f, (0.02, 0.08, 0.74, 0.72), **D.full_values())
    F = NN.F1
    f.text(0.78, 0.70, "Target y = 1 (it rained)", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.78, 0.62, f"Output ŷ = {F['yh']:.4f}", fontsize=18, color=S.NAVY)
    f.text(0.78, 0.54, "Loss L = ½(y − ŷ)²", fontsize=18, color=S.NAVY)
    f.text(0.78, 0.47, f"   = {F['L']:.4f}", fontsize=22, color=S.RED, fontweight="bold", family=MONO)
    f.text(0.78, 0.34, "All neurons: sigmoid σ.", fontsize=16, color=S.GREY)
    f.text(0.78, 0.29, "Example numbers.", fontsize=16, color=S.GREY)
    save(f, "4-36-network-forward.png")
    ls = N["L36"]["losses"]
    f = fig_(f"Repeat forward and backward: loss {ls[0]} → {ls[-1]} in 60 steps", "training = forward pass, backward pass, update, again (same network, same rain example)", 36)
    a = f.add_axes((0.09, 0.14, 0.62, 0.64))
    a.plot(range(len(ls)), ls, "o-", color=S.NAVY, lw=2.5, ms=5); a.scatter([0, 1], ls[:2], s=160, color=S.RED, zorder=3)
    a.set_xlabel("update step"); a.set_ylabel("loss L = ½(y − ŷ)²"); a.grid(color=S.LIGHT)
    f.text(0.75, 0.70, "By hand today:", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.75, 0.64, f"{ls[0]} → {ls[1]}", fontsize=22, color=S.RED, fontweight="bold", family=MONO)
    f.text(0.75, 0.58, f"{N['L36']['drop_pct']}% lower", fontsize=17, color=S.NAVY)
    f.text(0.75, 0.44, f"After 60 steps: {ls[-1]}", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.75, 0.38, f"ŷ near 1: it rained.", fontsize=17, color=S.NAVY)
    save(f, "4-36-loss-steps.png")


# ============================ L37 ============================
def l37():
    E = N["L37"]["loss_ex"]; yh = np.linspace(0.01, 0.99, 200)
    f = fig_("Cross-entropy shouts at a confident wrong answer; MSE only whispers", "loss for one example whose true label is y = 1, as the predicted chance ŷ changes", 37)
    a = f.add_axes((0.08, 0.14, 0.52, 0.64))
    a.plot(yh, 0.5 * (1 - yh) ** 2, color=S.NAVY_M, lw=3.5, label="MSE: ½(1 − ŷ)²")
    a.plot(yh, -np.log(yh), color=S.NAVY, lw=3.5, label="cross-entropy: −ln ŷ")
    for e in E: a.scatter([e["yh"], e["yh"]], [e["mse"], e["ce"]], s=140, color=S.RED, zorder=3)
    a.set_ylim(0, 4.7); a.set_xlabel("ŷ = predicted chance of class 1"); a.set_ylabel("loss"); a.legend(frameon=False); a.grid(color=S.LIGHT)
    f.text(0.65, 0.72, "ŷ      MSE     cross-ent.", fontsize=17, color=S.GREY, family=MONO)
    for k, e in enumerate(E):
        f.text(0.65, 0.65 - k * 0.07, f"{e['yh']:<6} {e['mse']:<7.3f} {e['ce']:.3f}", fontsize=18, color=S.RED if k == 2 else S.NAVY, family=MONO, fontweight="bold")
    f.text(0.65, 0.35, "At ŷ = 0.1 (sure and wrong),", fontsize=16, color=S.NAVY)
    f.text(0.65, 0.30, f"cross-entropy is {E[2]['ce'] / E[2]['mse']:.1f}× bigger.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "4-37-loss-compare.png")

    O = N["L37"]["opt"]
    f = fig_("Same network, same step size: Adam learns much faster than plain SGD", "training loss per pass on 8×8 digits; 32 hidden neurons; step size 0.01; 30 passes", 37)
    a = f.add_axes((0.08, 0.14, 0.60, 0.64))
    for s, c, ls in [("sgd", S.RED, "--"), ("adam", S.NAVY, "-")]:
        cu = O[s]["curve"]; a.plot(range(1, len(cu) + 1), cu, color=c, lw=3.5, ls=ls, label=f"{s.upper()}: test accuracy {O[s]['acc'] * 100:.1f}%")
    a.set_xlabel("pass over the training data (epoch)"); a.set_ylabel("training loss (cross-entropy)"); a.legend(frameon=False); a.grid(color=S.LIGHT)
    f.text(0.72, 0.70, "After 30 passes", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.72, 0.63, f"SGD loss  {O['sgd']['curve'][-1]:.3f}", fontsize=18, color=S.RED, family=MONO)
    f.text(0.72, 0.57, f"Adam loss {O['adam']['curve'][-1]:.3f}", fontsize=18, color=S.NAVY, family=MONO)
    f.text(0.72, 0.43, "SGD is not wrong: it needs", fontsize=16, color=S.GREY)
    f.text(0.72, 0.39, "more passes or a bigger step.", fontsize=16, color=S.GREY)
    save(f, "4-37-sgd-adam.png")

    Dr = N["L37"]["drop"]
    f = fig_("Dropout: switch off random neurons while training", f"dropout with p = {Dr['p']}: kept values are divided by (1 − p) = 0.5, so the total stays the same on average", 37)
    for i, (h, m, o) in enumerate(zip(Dr["h"], Dr["mask"], Dr["out"])):
        x = 0.08 + i * 0.145
        f.patches.append(Circle((x + 0.04, 0.62), 0.045, transform=f.transFigure, facecolor=S.NAVY if m else S.WHITE, edgecolor=S.NAVY if m else S.RED, lw=3, ls="-" if m else "--"))
        f.text(x + 0.04, 0.62, f"{h}", ha="center", va="center", fontsize=20, color="white" if m else S.RED, fontweight="bold")
        f.text(x + 0.04, 0.50, "keep" if m else "off", ha="center", fontsize=18, color=S.NAVY if m else S.RED, fontweight="bold")
        f.text(x + 0.04, 0.42, f"{h} × {m} ÷ 0.5", ha="center", fontsize=15, color=S.GREY, family=MONO)
        f.text(x + 0.04, 0.33, f"= {o}", ha="center", fontsize=20, color=S.NAVY, fontweight="bold", family=MONO)
    f.text(0.08, 0.72, "6 hidden values (example numbers):", fontsize=17, color=S.NAVY)
    f.text(0.08, 0.18, "A new random pattern each step. At test time nothing is switched off.", fontsize=18, color=S.NAVY, fontweight="bold")
    save(f, "4-37-dropout.png")


# ============================ L38 ============================
DIGIT_SHADE = ["#1B2A4A", "#CC2027", "#4A5A7A", "#E0757A", "#6B7280", "#0B1220", "#8C1218", "#9AA4B8", "#2F3E5C", "#374151"]


def l38():
    E = N["L38"]["emb"]
    f = fig_("An embedding: each item becomes a short list of numbers", "embedding vectors: similar items sit close together (2 numbers each, example numbers)", 38)
    a = f.add_axes((0.08, 0.14, 0.46, 0.64))
    for w, (x, y) in zip(E["words"], E["vec"]):
        c = S.NAVY if w in ("Howrah", "Sealdah") else S.RED
        dx, dy, ha = {"Howrah": (0.04, -0.06, "left"), "Sealdah": (-0.04, 0.05, "right")}.get(w, (0.04, 0.03, "left"))
        a.scatter([x], [y], s=500, color=c); a.text(x + dx, y + dy, w, fontsize=20, color=c, fontweight="bold", ha=ha)
    a.set_xlim(0, 1.25); a.set_ylim(0, 1.1); a.set_xlabel("number 1 (\"is it a place?\")"); a.set_ylabel("number 2 (\"is it a food?\")"); a.grid(color=S.LIGHT)
    f.text(0.60, 0.70, "word        vector", fontsize=18, color=S.GREY, family=MONO)
    for k, (w, v) in enumerate(zip(E["words"], E["vec"])):
        f.text(0.60, 0.63 - k * 0.065, f"{w:<11} ({v[0]}, {v[1]})", fontsize=18, color=S.NAVY, family=MONO)
    f.text(0.60, 0.30, "A real network learns its own numbers,", fontsize=16, color=S.GREY)
    f.text(0.60, 0.26, "often 100 to 1,000 of them per item.", fontsize=16, color=S.GREY)
    f.text(0.60, 0.20, "Nobody names what each number means.", fontsize=16, color=S.GREY)
    save(f, "4-38-embeddings.png")

    A = N["L38"]["ae"]
    f = fig_("Squeeze 64 pixels into 2 numbers, then rebuild the digit", "autoencoder: encoder 64 → 32 → 2 (the bottleneck code) → decoder 32 → 64; trained to copy its input", 38)
    sizes = [64, 32, 2, 32, 64]; xs = [0.30, 0.40, 0.50, 0.60, 0.70]
    for x, s in zip(xs, sizes):
        h = 0.42 * s / 64 + 0.05
        f.patches.append(FancyBboxPatch((x - 0.025, 0.47 - h / 2), 0.05, h, boxstyle="round,pad=0,rounding_size=0.008", transform=f.transFigure,
                                        facecolor=S.RED if s == 2 else S.NAVY_M, edgecolor="none"))
        f.text(x, 0.47 - h / 2 - 0.05, str(s), ha="center", fontsize=18, color=S.RED if s == 2 else S.NAVY, fontweight="bold")
    f.text(0.35, 0.80 - 0.05, "encoder", ha="center", fontsize=18, color=S.NAVY); f.text(0.65, 0.75, "decoder", ha="center", fontsize=18, color=S.NAVY)
    f.text(0.50, 0.19, f"code of this digit: ({A['first'][0]}, {A['first'][1]})", ha="center", fontsize=17, color=S.RED, fontweight="bold")
    for k, (img, t) in enumerate([(A["orig"][0], "input"), (A["rebuilt"][0], "rebuilt")]):
        a = f.add_axes((0.04 if k == 0 else 0.77, 0.25, 0.19, 0.44)); a.imshow(np.array(img).reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([]); a.set_title(t, fontsize=18, color=S.NAVY)
    f.text(0.04, 0.10, f"Mean squared rebuild error on 540 test digits: {A['err']}", fontsize=15, color=S.GREY)
    save(f, "4-38-autoencoder.png")

    code = np.array(A["code"]); y = np.array(A["y"])
    f = fig_("In the 2-number code, the same digits land near each other", f"bottleneck codes of 540 test digits; KNN on the 2 numbers: {A['knn'] * 100:.1f}% right (PCA to 2: {A['pca_knn'] * 100:.1f}%)", 38)
    a = f.add_axes((0.08, 0.16, 0.55, 0.62))
    for d in range(10):
        m = y == d
        a.scatter(code[m, 0], code[m, 1], s=0)
        for (u, v) in code[m]: a.text(u, v, str(d), fontsize=11, color=DIGIT_SHADE[d], ha="center", va="center", alpha=0.75)
        cx, cy = code[m].mean(0)
        a.text(cx, cy, str(d), fontsize=30, fontweight="bold", color=DIGIT_SHADE[d], ha="center", va="center",
               bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=DIGIT_SHADE[d], lw=2.5))
    a.set_xlim(-1.08, 1.08); a.set_ylim(-1.08, 1.08); a.set_xlabel("code number 1"); a.set_ylabel("code number 2")
    f.text(0.67, 0.68, "Each small digit = one test image", fontsize=17, color=S.NAVY)
    f.text(0.67, 0.63, "Big digit = middle of its group", fontsize=17, color=S.NAVY)
    f.text(0.67, 0.50, "Nobody gave the labels to", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.45, "the autoencoder: it learned", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.40, "this map only by copying.", fontsize=17, color=S.NAVY, fontweight="bold")
    f.text(0.67, 0.26, "Rebuild error: autoencoder", fontsize=15, color=S.GREY)
    f.text(0.67, 0.22, f"{A['err']}, PCA {A['pca_err']}", fontsize=15, color=S.GREY)
    save(f, "4-38-codes.png")

    T = N["L38"]["transfer"]
    f = fig_("Reusing a small net's features did not help here", "transfer learning test: features from a net trained on digits 0–4, reused for digits 5–9 (mean of 5 runs)", 38)
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    xs = np.arange(2); w = 0.35
    a.bar(xs - w / 2, [T["3"]["raw"] * 100, T["10"]["raw"] * 100], w, color=S.NAVY, label="raw pixels")
    a.bar(xs + w / 2, [T["3"]["reuse"] * 100, T["10"]["reuse"] * 100], w, color=S.RED, label="reused features")
    for i, n in enumerate(("3", "10")):
        a.text(i - w / 2, T[n]["raw"] * 100 + 1, f"{T[n]['raw'] * 100:.1f}%", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
        a.text(i + w / 2, T[n]["reuse"] * 100 + 1, f"{T[n]['reuse'] * 100:.1f}%", ha="center", fontsize=16, color=S.RED, fontweight="bold")
    a.set_xticks(xs); a.set_xticklabels(["3 labelled per digit", "10 labelled per digit"]); a.set_ylim(0, 120); a.set_ylabel("test accuracy on digits 5–9 (%)")
    a.legend(frameon=False, loc="upper left", ncol=2)
    f.text(0.64, 0.70, "Why it failed:", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.64, 0.63, "• source net was tiny (one layer)", fontsize=16, color=S.NAVY)
    f.text(0.64, 0.57, "• it saw only 5 kinds of digit", fontsize=16, color=S.NAVY)
    f.text(0.64, 0.51, "• raw 8×8 pixels are already easy", fontsize=16, color=S.NAVY)
    f.text(0.64, 0.38, "Transfer pays when the source", fontsize=16, color=S.NAVY, fontweight="bold")
    f.text(0.64, 0.33, "is big and varied (ImageNet, BERT).", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "4-38-transfer.png")


# ============================ L39 ============================
def l39():
    Nt = N["L39"]["net"]; O = N["L39"]["one"]
    f = fig_(f"The network reads 540 test digits: {Nt['acc'] * 100:.1f}% right", f"MLPClassifier, 64 → 64 ReLU → 10; {Nt['wrong']} mistakes; 6 of them shown (true → predicted)", 39)
    for k, e in enumerate(Nt["ex_wrong"]):
        a = f.add_axes((0.05 + k * 0.155, 0.30, 0.13, 0.40)); a.imshow(np.array(e["img"]).reshape(8, 8), cmap="Greys", vmin=0, vmax=1)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_visible(True); sp.set_color(S.RED); sp.set_linewidth(3)
        a.set_title(f"{e['true']} → {e['pred']}", fontsize=22, color=S.RED, fontweight="bold")
    f.text(0.05, 0.16, "Red frame = wrong answer. Ask: would you read these the same way at 8×8 pixels?", fontsize=17, color=S.NAVY)
    save(f, "4-39-wrong.png")

    cu = Nt["curve"]
    f = fig_("Training loss falls fast, then flattens", f"loss curve of the digit network (Adam, {len(cu)} passes); train accuracy {Nt['train'] * 100:.1f}%, test {Nt['acc'] * 100:.1f}%", 39)
    a = f.add_axes((0.09, 0.14, 0.60, 0.64))
    a.plot(range(1, len(cu) + 1), cu, color=S.NAVY, lw=3); a.set_xlabel("pass over the training data (epoch)"); a.set_ylabel("training loss (cross-entropy)"); a.grid(color=S.LIGHT)
    a.set_yscale("log")
    sw = N["L39"]["sweep"]
    f.text(0.73, 0.70, "Hidden size → test accuracy", fontsize=16, color=S.NAVY, fontweight="bold")
    for k, h in enumerate(("4", "16", "64")):
        f.text(0.73, 0.62 - k * 0.07, f"{h:>3} hidden → {sw[h] * 100:.1f}%", fontsize=19, color=S.RED if h == "4" else S.NAVY, family=MONO)
    f.text(0.73, 0.33, "Small train–test gap:", fontsize=16, color=S.GREY)
    f.text(0.73, 0.29, "little overfitting here.", fontsize=16, color=S.GREY)
    save(f, "4-39-curve.png")

    f = fig_("Unit 4 in one picture", "theory → time series → neural networks", 39)
    rows = [("Theory\n(L30–32)", ["PAC:\nhow many\nexamples", "VC:\nhow rich\nthe rules", "bias–variance,\nL1 / L2"]),
            ("Time series\n(L33–34)", ["trend, season,\nACF, ADF", "lags →\na table", "ARIMA\n(p, d, q)"]),
            ("Neural networks\n(L35–39)", ["neuron →\nMLP", "forward,\nbackprop", "loss, Adam,\ndropout", "embeddings,\nautoencoder", "digits in\nPython"])]
    for r, (head, items) in enumerate(rows):
        y = 0.60 - r * 0.21
        box(f, 0.04, y, 0.22, 0.17, head, fs=18)
        for k, it in enumerate(items):
            box(f, 0.29 + k * 0.137, y, 0.128, 0.17, it, fc=S.LIGHT, tc=S.NAVY, fs=15, bold=False)
    f.text(0.04, 0.09, "One thread: learn from data, but check that it will work on new data.", fontsize=18, color=S.RED, fontweight="bold")
    save(f, "4-39-unit-map.png")

    f = fig_("One test digit in, ten chances out", "softmax output layer: one chance per digit, adding to 1", 39)
    a = f.add_axes((0.06, 0.18, 0.28, 0.56)); a.imshow(np.array(O["img"]).reshape(8, 8), cmap="Greys", vmin=0, vmax=1); a.axis("off")
    a.set_title(f"true label: {O['true']}", fontsize=18, color=S.NAVY)
    b = f.add_axes((0.44, 0.18, 0.52, 0.56))
    b.bar(range(10), O["probs"], color=[S.NAVY if i == O["pred"] else S.LIGHT for i in range(10)], edgecolor=S.NAVY)
    b.set_xticks(range(10)); b.set_xlabel("digit"); b.set_ylabel("chance"); b.set_ylim(0, 1.1)
    b.text(O["pred"], O["probs"][O["pred"]] + 0.03, f"{O['probs'][O['pred']]:.3f}", ha="center", fontsize=17, color=S.NAVY, fontweight="bold")
    save(f, "4-39-one-digit.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["l30", "l31", "l32", "l33", "l34", "l35", "l36", "l37", "l38", "l39"]
    for w in which: globals()[w]()
