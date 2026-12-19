"""make_bv_animation.py: Lecture 32 animation, bias and variance built up one training set at a time.

One example all the way (synthetic, said on screen): true curve f(x) = sin(2*pi*x), noise sigma = 0.3, 10 fixed x positions
from 0 to 1; each training set = new noise at the same 10 x. A simple model (degree-1 line) and a complex model (degree-9
curve) are fitted to every set. Bias^2, variance and the U-curve come from 300 sets; the first 20 sets are drawn on screen.
Ridge on degree 9 shows how a penalty moves the model along the curve. Numbers: make_numbers.py (u4_numbers.json, L32).
Usage: python3 make_bv_animation.py numbers | check | storyboard | contact | video
Follows the lecturer's SOP for teaching animations (19 Dec 2026), with his ML rule (one per key idea)."""
import os, sys, json
import numpy as np
from anim_base import Anim, S, L, panel, reveal, ease, MONO, OUT, HERE

B = json.load(open(os.path.join(HERE, "u4_numbers.json")))["L32"]
bv, rb = B["bv"], B["ridge_bv"]
xs, xt, ft = np.array(bv["xs"]), np.array(bv["xt"]), np.array(bv["ft"])
SETS = np.array(bv["sets"]); FITS = {d: np.array(bv["fits"][d]) for d in ("1", "3", "9")}; AVG = {d: np.array(bv["avg"][d]) for d in ("1", "3", "9")}
b2, var, tot, trm = bv["bias2"], bv["var"], bv["total"], bv["train_mse"]
NOISE = bv["noise"]
f4 = lambda v: f"{v:.4f}"
# on-screen sums, asserted
for d in (1, 3, 9):
    assert abs(b2[d - 1] + var[d - 1] + NOISE - tot[d - 1]) < 1.5e-4, d
assert (f4(b2[0]), f4(var[0]), f4(tot[0])) == ("0.2271", "0.0158", "0.3329")
assert (f4(b2[8]), f4(var[8]), f4(tot[8])) == ("0.0032", "0.5555", "0.6487")
assert (f4(b2[2]), f4(var[2]), f4(tot[2])) == ("0.0062", "0.0293", "0.1255") and bv["best"] == 3
# set 1: training error of both models (recomputed here from the stored points)
TR1 = {d: float(((np.polyval(np.polyfit(xs, SETS[0], d), xs) - SETS[0]) ** 2).mean()) for d in (1, 9)}
assert TR1[9] < 1e-6 and TR1[1] > 0.2
assert np.allclose(FITS["1"][0], np.polyval(np.polyfit(xs, SETS[0], 1), xt), atol=2e-3)
RBEST = rb["best"]; RI = rb["lams"].index(RBEST)
assert RBEST == 0.01 and f4(rb["total"][RI]) == "0.1369"

FOOT = "Machine Learning (PEC-CS701E) · Unit 4 · Lecture 32 · SKF"
LEFT, RIGHT = (0.06, 0.12, 0.40, 0.56), (0.56, 0.12, 0.40, 0.56)
C_FIT = S.NAVY_M

SCENES = [
    ("truth", 8, "The truth", "We made the data, so we know the true wave",
     "synthetic data: true curve f(x) = sin(2πx); 10 fixed x positions from 0 to 1; noise σ (sigma) = 0.3"),
    ("oneset", 8, "One set", "One training set: the wave plus noise at the 10 points",
     "training set 1: y = f(x) + noise; the noise is new every time, the x positions stay"),
    ("fit1", 9, "Fit both", "Fit a straight line and a degree-9 curve to the same 10 points",
     "simple model: degree 1 (2 weights);  complex model: degree 9 (10 weights)"),
    ("many", 10, "20 sets", "New set, new fits: 20 training sets, one by one",
     "each thin line = the model fitted to one training set"),
    ("bias", 9, "Bias", "Straight lines agree, but their average misses the wave",
     "bias² = (average fit − truth)², averaged over x;  from 300 training sets"),
    ("variance", 9, "Variance", "Degree-9 curves are right on average, but jump around",
     "variance = how far one fit sits from the average fit, squared and averaged"),
    ("sum", 9, "Add up", "Test error = bias² + variance + noise",
     "expected squared test error;  noise σ² = 0.3² = 0.09 stays for every model"),
    ("ucurve", 9, "U-curve", "Every degree from 1 to 9: one falls, one rises, the total is a U",
     "bias–variance trade-off;  training error keeps falling and lies about the test error"),
    ("sweet", 9, "Sweet spot", "Degree 3: steady AND on target",
     "lowest total error at degree 3:  0.0062 + 0.0293 + 0.09 = 0.1255"),
    ("ridge", 9, "Pull back", "Or keep degree 9 and pull its weights back (Ridge)",
     "Ridge (L2) penalty λ (lambda): bigger λ → more bias, less variance;  best λ = 0.01"),
    ("summary", 5, "", "Simple: the same miss. Complex: a new miss every time",
     "Test error = bias² + variance + noise: pick the degree (or λ) where the total is lowest."),
]
CHAIN = [("truth", "sin(2πx)"), ("+ noise", "σ = 0.3"), ("many sets", "300"), ("degree 1", "bias² 0.2271"),
         ("degree 9", "var 0.5555"), ("add up", "+ 0.09"), ("U-curve", "best = 3"), ("Ridge", "λ = 0.01")]


def ax_curve(fig, rect, title, tcol=S.NAVY):
    a = fig.add_axes(rect)
    a.set_xlim(-0.02, 1.02); a.set_ylim(-2.2, 2.2); a.set_xlabel("x", fontsize=15); a.set_ylabel("y", fontsize=15)
    a.tick_params(labelsize=13); a.set_title(title, fontsize=17, color=tcol, loc="left", fontweight="bold")
    return a


def truth(a, lw=4, label=True):
    a.plot(xt, ft, color=S.NAVY, lw=lw, zorder=4, label="truth f(x)" if label else None)


def points(a, k):
    a.scatter(xs, SETS[k], s=90, color=S.RED, edgecolor="white", lw=1.5, zorder=6)


def sc_truth(fig, p):
    a = ax_curve(fig, (0.08, 0.12, 0.55, 0.58), "the true curve (we know it because we made it)")
    m = int(ease(min(1, p / 0.5)) * len(xt))
    a.plot(xt[:max(m, 2)], ft[:max(m, 2)], color=S.NAVY, lw=4)
    if p > 0.5:
        for xv in xs: a.axvline(xv, color=S.LIGHT, lw=1.5, zorder=0)
    rows = [L("f(x) = sin(2πx)", 20, S.NAVY, True, True), L(""), L("10 x positions:", 17, S.NAVY, True),
            L("0, 0.11, 0.22, … 1", 16, S.NAVY, False, True), L(""), L("Synthetic data:", 17, S.RED, True),
            L("real data never shows", 16, S.NAVY), L("us the truth.", 16, S.NAVY)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.1, end=0.65)], x=0.68, y0=0.68)


def sc_oneset(fig, p):
    a = ax_curve(fig, (0.08, 0.12, 0.55, 0.58), "training set 1")
    truth(a)
    if p > 0.2:
        q = min(1, (p - 0.2) / 0.4)
        for xv, yv, fv in zip(xs, SETS[0], np.sin(2 * np.pi * xs)):
            a.plot([xv, xv], [fv, fv + (yv - fv) * q], color=S.RED, lw=2, zorder=5)
        if p > 0.6: points(a, 0)
    rows = [L("y = f(x) + noise", 20, S.NAVY, True, True), L(""), L("noise: a random push", 16, S.NAVY),
            L("up or down, size about 0.3", 16, S.NAVY), L(""), L("Red sticks = the noise", 16, S.RED, True)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.1, end=0.65)], x=0.68, y0=0.68)


def sc_fit1(fig, p):
    for k, (d, rect) in enumerate((("1", LEFT), ("9", RIGHT))):
        a = ax_curve(fig, rect, "degree 1: a straight line" if d == "1" else "degree 9: a wiggly curve")
        truth(a, lw=3); points(a, 0)
        if p > 0.25 + 0.2 * k:
            a.plot(xt, FITS[d][0], color=S.RED, lw=3.5, zorder=5)
            a.text(0.02, -1.95, f"training error {TR1[int(d)]:.4f}" if d == "1" else "training error 0.0000 (hits every point)",
                   fontsize=15, color=S.RED, fontweight="bold")


def sc_many(fig, p):
    n = 1 + int(ease(min(1, p / 0.7)) * 19)
    for d, rect in (("1", LEFT), ("9", RIGHT)):
        a = ax_curve(fig, rect, f"degree {d}:  {n} training set{'s' if n > 1 else ''}")
        for k in range(n - 1): a.plot(xt, FITS[d][k], color=C_FIT, lw=1.2, alpha=0.55)
        a.plot(xt, FITS[d][n - 1], color=S.RED, lw=3, zorder=5)
        truth(a, lw=3); points(a, n - 1)


def sc_bias(fig, p):
    a = ax_curve(fig, LEFT, "degree 1: 20 fits and their average")
    for k in range(20): a.plot(xt, FITS["1"][k], color=C_FIT, lw=1.1, alpha=0.45)
    truth(a, lw=3)
    if p > 0.25:
        a.plot(xt, AVG["1"], color=S.RED, lw=4, ls="--", zorder=5, label="average fit")
        if p > 0.45: a.fill_between(xt, AVG["1"], ft, color=S.RED_T, alpha=0.8, zorder=1)
        a.legend(fontsize=14, frameon=False, loc="upper right")
    rows = [L("Lines agree with each other:", 17, S.NAVY, True), L("variance is small (0.0158).", 17, S.NAVY), L(""),
            L("But the average line misses", 17, S.NAVY, True), L("the wave (red area):", 17, S.NAVY),
            L("bias² = 0.2271", 22, S.RED, True, True), L(""), L("Too simple = high bias = underfitting", 17, S.RED, True)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.15, end=0.65)], x=0.56, y0=0.68)


def sc_variance(fig, p):
    a = ax_curve(fig, LEFT, "degree 9: 20 fits and their average")
    for k in range(20): a.plot(xt, FITS["9"][k], color=C_FIT, lw=1.1, alpha=0.45)
    truth(a, lw=3)
    if p > 0.25:
        sd = FITS["9"].std(0)
        a.fill_between(xt, AVG["9"] - sd, AVG["9"] + sd, color=S.RED_T, alpha=0.7, zorder=1, label="spread of the fits")
        a.plot(xt, AVG["9"], color=S.RED, lw=4, ls="--", zorder=5, label="average fit")
        a.legend(fontsize=14, frameon=False, loc="upper right")
    rows = [L("Average curve sits on the wave:", 17, S.NAVY, True), L("bias² is tiny (0.0032).", 17, S.NAVY), L(""),
            L("But each curve jumps around", 17, S.NAVY, True), L("its average (red band):", 17, S.NAVY),
            L("variance = 0.5555", 22, S.RED, True, True), L(""), L("Too complex = high variance = overfitting", 17, S.RED, True)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.15, end=0.65)], x=0.56, y0=0.68)


def sc_sum(fig, p):
    a = fig.add_axes((0.08, 0.14, 0.42, 0.55))
    parts = [("bias²", [b2[0], b2[8]], S.NAVY), ("variance", [var[0], var[8]], S.RED), ("noise", [NOISE, NOISE], S.LIGHT)]
    bottom = np.zeros(2); grow = ease(min(1, p / 0.55))
    for k, (nm, v, c) in enumerate(parts):
        vv = np.array(v) * np.clip(grow * 3 - k, 0, 1)
        a.bar([0, 1], vv, bottom=bottom, color=c, width=0.55, label=nm, edgecolor="white"); bottom += vv
    a.set_xticks([0, 1], ["degree 1", "degree 9"], fontsize=16); a.set_ylim(0, 0.75); a.set_ylabel("expected test error", fontsize=15)
    a.tick_params(axis="y", labelsize=13); a.legend(fontsize=14, frameon=False, loc="upper left")
    if p > 0.55:
        a.text(0, tot[0] + 0.015, f4(tot[0]), ha="center", fontsize=17, fontweight="bold", color=S.NAVY)
        a.text(1, tot[8] + 0.015, f4(tot[8]), ha="center", fontsize=17, fontweight="bold", color=S.RED)
    rows = [L("degree 1", 18, S.NAVY, True), L(f"{f4(b2[0])} + {f4(var[0])} + 0.0900", 16, S.NAVY, False, True),
            L(f"= {f4(tot[0])}", 19, S.NAVY, True, True), L(""), L("degree 9", 18, S.RED, True),
            L(f"{f4(b2[8])} + {f4(var[8])} + 0.0900", 16, S.NAVY, False, True), L(f"= {f4(tot[8])}", 19, S.RED, True, True), L(""),
            L("Noise 0.09 stays for every model.", 16, S.GREY)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.15, end=0.7)], x=0.57, y0=0.68)


def sc_ucurve(fig, p):
    a = fig.add_axes((0.08, 0.14, 0.52, 0.56)); d = np.arange(1, 10); m = 1 + int(ease(min(1, p / 0.6)) * 8)
    a.plot(d[:m], b2[:m], "o-", color=S.NAVY, lw=3, ms=8, label="bias² (misses the shape)")
    a.plot(d[:m], var[:m], "s-", color=S.RED, lw=3, ms=8, label="variance (changes every time)")
    a.plot(d[:m], tot[:m], "D-", color=S.GREY, lw=3.5, ms=8, label="total test error")
    a.plot(d[:m], trm[:m], "^--", color=S.NAVY_M, lw=2, ms=7, label="training error")
    if p > 0.6: a.axvline(3, color=S.NAVY, ls=":", lw=2); a.text(3.15, 0.40, "sweet spot", fontsize=15, color=S.NAVY, fontweight="bold")
    a.set_xlim(0.7, 9.3); a.set_ylim(-0.02, 0.7); a.set_xticks(d); a.set_xlabel("model complexity: polynomial degree", fontsize=15)
    a.set_ylabel("error", fontsize=15); a.tick_params(labelsize=13); a.legend(fontsize=13, frameon=False, loc="upper left")
    rows = [L("Training error:", 17, S.NAVY, True), L(f"{trm[0]:.4f} → {trm[8]:.4f}", 17, S.NAVY, False, True),
            L("always falls.", 16, S.NAVY), L(""), L("Test error:", 17, S.RED, True), L(f"{tot[0]:.4f} → {tot[2]:.4f} → {tot[8]:.4f}", 17, S.RED, True, True),
            L("down, then up: a U.", 16, S.NAVY)]
    if p > 0.55: panel(fig, rows, x=0.65, y0=0.68)


def sc_sweet(fig, p):
    a = ax_curve(fig, (0.08, 0.12, 0.50, 0.58), "degree 3: 20 fits and their average")
    n = 1 + int(ease(min(1, p / 0.45)) * 19)
    for k in range(n): a.plot(xt, FITS["3"][k], color=C_FIT, lw=1.2, alpha=0.5)
    truth(a, lw=3)
    if p > 0.45: a.plot(xt, AVG["3"], color=S.RED, lw=3.5, ls="--", zorder=5, label="average fit"); a.legend(fontsize=14, frameon=False, loc="upper right")
    rows = [L("bias²    0.0062", 18, S.NAVY, True, True), L("variance 0.0293", 18, S.NAVY, True, True), L("noise    0.0900", 18, S.GREY, True, True),
            L("total    0.1255", 21, S.NAVY, True, True), L(""), L("Lowest of all 9 degrees.", 17, S.NAVY, True),
            L("Like a good bowler:", 16, S.NAVY), L("on the stumps, every ball.", 16, S.NAVY)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, len(rows), start=0.4, end=0.75)], x=0.64, y0=0.68)


def sc_ridge(fig, p):
    a = fig.add_axes((0.08, 0.14, 0.52, 0.56)); lam = np.array(rb["lams"]); m = 1 + int(ease(min(1, p / 0.6)) * (len(lam) - 1))
    a.semilogx(lam[:m], rb["bias2"][:m], "o-", color=S.NAVY, lw=3, ms=8, label="bias²")
    a.semilogx(lam[:m], rb["var"][:m], "s-", color=S.RED, lw=3, ms=8, label="variance")
    a.semilogx(lam[:m], rb["total"][:m], "D-", color=S.GREY, lw=3.5, ms=8, label="total test error")
    if p > 0.6: a.axvline(RBEST, color=S.NAVY, ls=":", lw=2); a.text(RBEST * 1.3, 0.33, "best λ", fontsize=15, color=S.NAVY, fontweight="bold")
    a.set_xlim(5e-7, 20); a.set_ylim(-0.02, 0.52); a.set_xlabel("Ridge penalty λ on the degree-9 model (log scale)", fontsize=15)
    a.set_ylabel("error", fontsize=15); a.tick_params(labelsize=13); a.legend(fontsize=14, frameon=False, loc="upper left")
    rows = [L("degree 9, no penalty:", 17, S.NAVY, True), L(f"total {f4(tot[8])}", 17, S.RED, True, True), L(""),
            L(f"degree 9, λ = {RBEST}:", 17, S.NAVY, True), L(f"total {f4(rb['total'][RI])}", 17, S.NAVY, True, True), L(""),
            L("Small λ: wiggly (variance).", 16, S.NAVY), L("Big λ: stiff (bias).", 16, S.NAVY)]
    if p > 0.55: panel(fig, rows, x=0.65, y0=0.68)


DRAW = {"truth": sc_truth, "oneset": sc_oneset, "fit1": sc_fit1, "many": sc_many, "bias": sc_bias, "variance": sc_variance,
        "sum": sc_sum, "ucurve": sc_ucurve, "sweet": sc_sweet, "ridge": sc_ridge}
A = Anim(SCENES, DRAW, FOOT, "4-32-bias-variance", CHAIN)


def numbers():
    t = ["4-32 bias-variance animation: numbers on screen (from make_numbers.py L32, asserted in make_bv_animation.py)", "",
         "Synthetic data (made by the course script): true curve f(x) = sin(2 pi x), noise sigma = 0.3 (sigma^2 = 0.09),",
         f"10 fixed x positions {bv['xs']}; {bv['runs']} training sets (new noise each time, random seed 1); the first 20 are drawn.", "",
         "Training set 1 (y values): " + ", ".join(f"{v:.3f}" for v in SETS[0]),
         f"  training error (MSE) on set 1: degree 1 = {TR1[1]:.4f}, degree 9 = {TR1[9]:.4f} (passes through all 10 points)", "",
         "degree  bias^2   variance  noise   total    avg training error"]
    for d in range(1, 10):
        t.append(f"  {d}     {b2[d - 1]:.4f}   {var[d - 1]:.4f}    0.0900  {tot[d - 1]:.4f}   {trm[d - 1]:.4f}")
    t += [f"Lowest total: degree {bv['best']}.", "", "Ridge (L2) on the degree-9 model (powers of t = 2x - 1), same 300 sets:",
          "lambda      bias^2   variance  total"]
    for k, lam in enumerate(rb["lams"]):
        t.append(f"  {lam:<9g} {rb['bias2'][k]:.4f}   {rb['var'][k]:.4f}    {rb['total'][k]:.4f}")
    t += [f"Lowest total at lambda = {RBEST}.", "", "Check: for every degree, bias^2 + variance equals the average squared distance of the",
          "fits from the truth (asserted in make_numbers.py to 1e-9).", f"Length {A.TOTAL} s: {len(A.STEPS)} steps + {SCENES[-1][1]} s recap."]
    out = os.path.join(OUT, "4-32-bias-variance-animation-numbers.txt"); open(out, "w").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard",
           ["oneset", "many", "bias", "variance", "ucurve", "ridge"], numbers)
