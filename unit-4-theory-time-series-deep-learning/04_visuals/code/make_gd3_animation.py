"""make_gd3_animation.py: Lecture 37 animation, three kinds of gradient descent (batch, stochastic, mini-batch).

One example all the way: the six real diabetes patients of Lectures 9-10 (scikit-learn diabetes rows
[189, 4, 50, 76, 249, 215]), x = BMI - 27.5, cost J(theta0, theta1) = mean of (theta0 + theta1*x - y)^2, the same bowl as
Lecture 10. Start theta0 = theta1 = 0, step size alpha = 0.01 for all three, 30 passes over the data, one shuffle per pass
(the same shuffle for stochastic and mini-batch). Numbers from make_numbers_v2.py (u4_v2_numbers.json), asserted there.
Usage: python3 make_gd3_animation.py numbers | check | storyboard | contact | video
Follows the lecturer's SOP for teaching animations (19 Dec 2026), with his ML rule (one per key idea)."""
import os, sys, json
import numpy as np
from anim_base import Anim, S, L, panel, reveal, ease, MONO, OUT, HERE

G = json.load(open(os.path.join(HERE, "u4_v2_numbers.json")))["gd3"]
x, y, bmi = np.array(G["x"]), np.array(G["y"]), np.array(G["bmi"])
XB = G["xbar"]
P = {k: np.array(G[k]["path"]) for k in ("batch", "mini", "sgd")}
COL = {"batch": S.NAVY, "mini": S.NAVY_M, "sgd": S.RED}
NAME = {"batch": "batch (all 6)", "mini": "mini-batch (2)", "sgd": "stochastic (1)"}
th = lambda v: f"{v:,.1f}"
# on-screen numbers, asserted against the numbers file
b1, m1, s1 = G["batch"]["first"], G["mini"]["first"], G["sgd"]["first"]
assert b1["t"] == [3.39, 5.86] and G["J0"] == 32130.8 and abs(G["J_ne"] - 120.2) < 0.05
assert s1["rows"] == [3] and s1["e"] == [-170.0] and s1["g"] == [-340.0, -510.0] and s1["t"] == [3.4, 5.1]
assert m1["rows"] == [3, 2] and m1["g"] == [-325.0, 24.0] and m1["t"] == [3.25, -0.24]
assert (G["batch"]["updates"], G["mini"]["updates"], G["sgd"]["updates"]) == (30, 90, 180)
END = {k: G[k]["end_cost"] for k in P}; assert (END["batch"], END["mini"], END["sgd"]) == (8669.0, 725.4, 194.5)
SGD_MAX = max(G["sgd"]["cost"])

FOOT = "Machine Learning (PEC-CS701E) · Unit 4 · Lecture 37 · SKF"
WS = (0.075, 0.10, 0.45, 0.60)          # weight-space axes
T0 = np.linspace(-15, 195, 220); T1 = np.linspace(-26, 50, 200)
GX, GY = np.meshgrid(T0, T1)
JJ = ((GX[..., None] + GY[..., None] * x - y) ** 2).mean(-1)
LEV = np.geomspace(130, 60000, 13)

SCENES = [
    ("setup", 8, "Same bowl", "Same six patients, same cost bowl as Lecture 10",
     "cost J(θ₀, θ₁) = mean of (θ₀ + θ₁x − y)²,  x = BMI − 27.5;  start θ₀ = θ₁ = 0,  J = 32,130.8"),
    ("batch1", 9, "Batch step", "Batch: look at ALL 6 patients, then take one step",
     "batch gradient descent: the slope is the average over all examples;  step size α (alpha) = 0.01"),
    ("batchrun", 9, "Batch walk", "Smooth and sure, but only one step per pass",
     "1 update per pass (epoch);  30 passes = 30 updates"),
    ("sgd1", 9, "SGD step", "Stochastic: look at ONE patient, step at once",
     "stochastic gradient descent (SGD): slope from one example; the order is shuffled every pass"),
    ("sgdrun", 9, "SGD walk", "Six steps per pass: it gets close fast, but it zig-zags",
     "6 updates per pass;  30 passes = 180 updates"),
    ("mini1", 8, "Mini step", "Mini-batch: look at 2 patients, then step",
     "mini-batch gradient descent, batch size 2: 3 updates per pass"),
    ("minirun", 9, "Mini walk", "Three steps per pass: steadier than one, faster than six",
     "30 passes = 90 updates"),
    ("overlay", 9, "All three", "Same bowl, same 30 passes, three different walks",
     "same start, same α = 0.01; only the number of patients per step changes"),
    ("cost", 9, "Cost", "After 30 passes: 8,669 vs 725 vs 195 (best possible 120.2)",
     "cost J after each pass over the data (log scale); the bottom of the bowl is the normal-equation answer"),
    ("tradeoff", 9, "Trade-off", "Choose by data size: smooth, fast, or a bit of both",
     "batch vs stochastic vs mini-batch: updates per pass, noise, memory per step"),
    ("summary", 5, "", "Three ways to walk down the same bowl", "Same bowl, same step: batch = all, stochastic = one, mini-batch = a few patients per step."),
]
CHAIN = [("6 patients", "same bowl"), ("batch", "1 step/pass"), ("smooth", "J 8,669"), ("stochastic", "6 steps/pass"),
         ("zig-zag", "J 194.5"), ("mini-batch", "3 steps/pass"), ("in between", "J 725.4"), ("choose", "by data size")]


def bowl(fig, paths=(), upto=None, mark=None, legend=False, arrow=None):
    a = fig.add_axes(WS)
    a.contour(GX, GY, JJ, levels=LEV, colors=S.GREY, linewidths=1.0, alpha=0.55)
    a.scatter([0], [0], s=110, color=S.GREY, zorder=4); a.text(3, -4.5, "start", fontsize=14, color=S.GREY)
    a.scatter([G["ne"][0]], [G["ne"][1]], marker="*", s=420, color=S.NAVY, zorder=5)
    a.text(G["ne"][0] - 4, G["ne"][1] + 4.5, "bottom\nJ = 120.2", fontsize=14, color=S.NAVY, ha="right", fontweight="bold")
    for k in paths:
        pth = P[k] if upto is None else P[k][: max(1, int(upto[k])) + 1]
        lw = 2.8 if k == "batch" else (2.0 if k == "mini" else 1.4)
        a.plot(pth[:, 0], pth[:, 1], color=COL[k], lw=lw, marker="o", ms=4 if k != "sgd" else 2.5, zorder=3, label=NAME[k])
        a.scatter([pth[-1, 0]], [pth[-1, 1]], s=120, color=COL[k], edgecolor="white", zorder=6)
    if arrow is not None:
        a.annotate("", xy=arrow[1], xytext=arrow[0], arrowprops=dict(arrowstyle="-|>", color=S.RED, lw=3, mutation_scale=26), zorder=7)
    a.set_xlim(T0[0], T0[-1]); a.set_ylim(T1[0], T1[-1])
    a.set_xlabel("θ₀ (height of the line at BMI 27.5)", fontsize=15); a.set_ylabel("θ₁ (slope)", fontsize=15)
    a.tick_params(labelsize=13)
    a.set_title("weight space: the cost bowl from above", fontsize=15, color=S.NAVY, loc="left")
    if legend: a.legend(fontsize=14, frameon=True, loc="upper left")
    return a


def data(fig, thetas, rect=(0.635, 0.45, 0.335, 0.25), hot=None):
    a = fig.add_axes(rect)
    a.scatter(bmi, y, s=80, color=S.NAVY, zorder=3)
    if hot is not None:
        a.scatter(bmi[hot], y[hot], s=260, facecolor="none", edgecolor=S.RED, lw=3, zorder=4)
    bb = np.array([18, 37])
    for k, t in thetas:
        a.plot(bb, t[0] + t[1] * (bb - XB), color=COL[k], lw=2.5)
    a.set_xlim(18, 37); a.set_ylim(-60, 300); a.set_xlabel("BMI", fontsize=14); a.set_ylabel("disease score y", fontsize=14)
    a.tick_params(labelsize=12); a.set_title("data space: the line now", fontsize=15, color=S.NAVY, loc="left")
    return a


def prog(p, n, end=0.68):
    return min(n, ease(p / end) * n) if p < end else n


def cost_now(k, i):
    return G[k]["cost"][int(i)]


def run_scene(fig_, k, p, note):
    n = G[k]["updates"]; i = prog(p, n)
    bowl(fig_, paths=(k,), upto={k: i})
    data(fig_, [(k, P[k][int(i)])])
    passes = int(i) // {"batch": 1, "mini": 3, "sgd": 6}[k]
    rows = [L(f"pass {passes} of 30,  update {int(i)} of {n}", 17, S.NAVY, True, True),
            L(f"θ₀ = {P[k][int(i)][0]:7.2f}   θ₁ = {P[k][int(i)][1]:6.2f}", 16, S.NAVY, False, True),
            L(f"cost J = {th(cost_now(k, i))}", 18, S.RED if p < 0.68 else S.NAVY, True, True)]
    panel(fig_, rows, x=0.585, y0=0.36)
    if p >= 0.68: fig_.text(0.585, 0.175, note, fontsize=16, color=S.NAVY, fontweight="bold", linespacing=1.4, va="top")


def sc_setup(fig, p):
    bowl(fig)
    data(fig, [("batch", (0.0, 0.0))] if p > 0.35 else [])
    rows = [L("x = BMI−27.5: −7.3 −4.5 −1.8 1.5 4.5 7.6", 15, S.NAVY, False, True),
            L("y =  79  135  155  170  215  263", 15, S.NAVY, False, True),
            L("start: θ₀ = 0, θ₁ = 0 (flat line at 0)", 15, S.NAVY, False, True),
            L("J = 32,130.8", 18, S.RED, True, True)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, 4, start=0.1, end=0.6)], x=0.585, y0=0.36)


def sc_batch1(fig, p):
    t = b1["t"]
    bowl(fig, arrow=((0, 0), (t[0], t[1])) if p > 0.55 else None)
    data(fig, [("batch", t if p > 0.55 else (0.0, 0.0))], hot=list(range(6)) if p < 0.55 else None)
    rows = [L("errors e = −79 −135 −155 −170 −215 −263", 15, S.NAVY, False, True),
            L("slope θ₀: 2 × mean(e)   = −339.00", 15, S.NAVY, False, True),
            L("slope θ₁: 2 × mean(e·x) = −586.03", 15, S.NAVY, False, True),
            L("θ₀ = 0 − 0.01 × (−339.00) = 3.39", 15, S.NAVY, True, True),
            L("θ₁ = 0 − 0.01 × (−586.03) = 5.86", 15, S.RED, True, True)]
    panel(fig, [r for j, r in enumerate(rows) if reveal(p, j, 5, start=0.08, end=0.62)], x=0.585, y0=0.36)


def sc_sgd1(fig, p):
    t = s1["t"]; r = s1["rows"][0]
    bowl(fig, arrow=((0, 0), (t[0], t[1])) if p > 0.55 else None)
    data(fig, [("sgd", t if p > 0.55 else (0.0, 0.0))], hot=[r])
    rows = [L(f"picked BMI {bmi[r]:.1f}, y {y[r]:.0f}: e = 0 − 170 = −170", 14, S.NAVY, False, True),
            L("slope θ₀: 2e   = −340", 15, S.NAVY, False, True),
            L(f"slope θ₁: 2e·x = 2 × (−170) × {x[r]:.1f} = −510", 15, S.NAVY, False, True),
            L("θ₀ = 0 − 0.01 × (−340) = 3.40", 15, S.NAVY, True, True),
            L("θ₁ = 0 − 0.01 × (−510) = 5.10", 15, S.RED, True, True)]
    panel(fig, [r_ for j, r_ in enumerate(rows) if reveal(p, j, 5, start=0.08, end=0.62)], x=0.585, y0=0.36)


def sc_mini1(fig, p):
    t = m1["t"]; rr = m1["rows"]
    bowl(fig, arrow=((0, 0), (t[0], t[1])) if p > 0.55 else None)
    data(fig, [("mini", t if p > 0.55 else (0.0, 0.0))], hot=rr)
    rows = [L(f"picked BMI {bmi[rr[0]]:.1f}, {bmi[rr[1]]:.1f}: e = −170, −155", 15, S.NAVY, False, True),
            L("slope θ₀: 2 × mean(e)   = −325", 15, S.NAVY, False, True),
            L("slope θ₁: 2 × mean(e·x) = 24", 15, S.NAVY, False, True),
            L("θ₀ = 0 − 0.01 × (−325) = 3.25", 15, S.NAVY, True, True),
            L("θ₁ = 0 − 0.01 × 24 = −0.24", 15, S.RED, True, True)]
    panel(fig, [r_ for j, r_ in enumerate(rows) if reveal(p, j, 5, start=0.08, end=0.62)], x=0.585, y0=0.36)


def sc_batchrun(fig, p): run_scene(fig, "batch", p, "One step per pass:\nafter 30 passes still far away.")
def sc_sgdrun(fig, p): run_scene(fig, "sgd", p, f"Close after 30 passes, but noisy:\nJ even jumped UP to {th(SGD_MAX)}.")
def sc_minirun(fig, p): run_scene(fig, "mini", p, "Less noise than stochastic,\nmore progress than batch.")


def sc_overlay(fig, p):
    n = {k: prog(p, G[k]["updates"], end=0.6) for k in P}
    bowl(fig, paths=("batch", "mini", "sgd"), upto=n, legend=True)
    data(fig, [(k, P[k][int(n[k])]) for k in P])
    rows = [L("after 30 passes", 17, S.NAVY, True), L(f"batch       J = {th(END['batch'])}", 16, S.NAVY, True, True),
            L(f"mini-batch  J = {th(END['mini'])}", 16, S.NAVY_M, True, True), L(f"stochastic  J = {th(END['sgd'])}", 16, S.RED, True, True)]
    if p > 0.6: panel(fig, rows, x=0.585, y0=0.36)


def sc_cost(fig, p):
    a = fig.add_axes((0.08, 0.12, 0.50, 0.58))
    e = np.arange(31); m = prog(p, 30, end=0.6)
    for k in ("batch", "mini", "sgd"):
        c = np.array(G[k]["per_pass"]); j = int(m) + 1
        a.semilogy(e[:j], c[:j], color=COL[k], lw=3, marker="o", ms=5, label=NAME[k])
    a.axhline(G["J_ne"], color=S.NAVY, ls=":", lw=2); a.text(0.5, G["J_ne"] * 0.72, "best possible 120.2", ha="left", fontsize=14, color=S.NAVY)
    a.set_xlim(0, 30.5); a.set_ylim(80, 60000); a.set_xlabel("pass over the 6 patients (epoch)", fontsize=15)
    a.set_ylabel("cost J (log scale)", fontsize=15); a.tick_params(labelsize=13); a.legend(fontsize=14, frameon=False, loc="upper right")
    rows = [L("cost after 30 passes", 18, S.NAVY, True), L(""),
            L(f"batch        {th(END['batch']):>8}", 17, S.NAVY, True, True),
            L(f"mini-batch   {th(END['mini']):>8}", 17, S.NAVY_M, True, True),
            L(f"stochastic   {th(END['sgd']):>8}", 17, S.RED, True, True), L(""),
            L("More updates per pass →", 16, S.NAVY), L("closer after the same passes.", 16, S.NAVY)]
    if p > 0.55: panel(fig, rows, x=0.64, y0=0.68)


def sc_tradeoff(fig, p):
    hdr = ["", "batch", "mini-batch", "stochastic"]
    rows = [["patients per step", "all 6", "2", "1"], ["updates per pass", "1", "3", "6"],
            ["path", "smooth", "a little noisy", "zig-zag"], ["memory per step", "all data", "a few", "one example"],
            ["used for", "small data", "deep learning", "data streams"]]
    X0 = [0.05, 0.33, 0.55, 0.77]
    for j, h in enumerate(hdr):
        fig.text(X0[j], 0.68, h, fontsize=20, fontweight="bold", color=[S.NAVY, COL["batch"], COL["mini"], COL["sgd"]][j])
    for i, r in enumerate(rows):
        if not reveal(p, i, len(rows), start=0.05, end=0.6): break
        yy = 0.58 - i * 0.085
        for j, c in enumerate(r):
            fig.text(X0[j], yy, c, fontsize=19 if j else 18, color=S.NAVY if j == 0 else "#111827",
                     fontweight="bold" if j == 0 else "normal")
    if p > 0.65:
        fig.text(0.05, 0.10, "Most deep learning uses mini-batches (often 32 to 256 examples).  Streams: Lecture 40.",
                 fontsize=17, color=S.RED, fontweight="bold")


DRAW = {"setup": sc_setup, "batch1": sc_batch1, "batchrun": sc_batchrun, "sgd1": sc_sgd1, "sgdrun": sc_sgdrun,
        "mini1": sc_mini1, "minirun": sc_minirun, "overlay": sc_overlay, "cost": sc_cost, "tradeoff": sc_tradeoff}
A = Anim(SCENES, DRAW, FOOT, "4-37-gd-three-types", CHAIN)


def numbers():
    t = ["4-37 three kinds of gradient descent: numbers on screen (from make_numbers_v2.py, asserted in make_gd3_animation.py)", "",
         "Six real patients (scikit-learn diabetes, rows [189, 4, 50, 76, 249, 215]), the same as Lectures 9 and 10:",
         f"  BMI: {G['bmi']}", f"  y:   {[int(v) for v in G['y']]}", f"  x = BMI - 27.5 = {G['x']}",
         f"Cost J = mean((theta0 + theta1*x - y)^2). Start (0, 0): J = {th(G['J0'])}. Bottom (normal equation): "
         f"theta0 = {G['ne'][0]}, theta1 = {G['ne'][1]}, J = {G['J_ne']}.",
         f"Step size alpha = {G['alpha']} for all three; {G['epochs']} passes; one shuffle per pass (seed 0), shared by stochastic and mini-batch.", "",
         "First step:",
         f"  batch      (all 6):  slopes {b1['g']}  ->  theta = {b1['t']}",
         f"  stochastic (BMI {bmi[s1['rows'][0]]}): error {s1['e']}, slopes {s1['g']}  ->  theta = {s1['t']}",
         f"  mini-batch (BMI {bmi[m1['rows'][0]]}, {bmi[m1['rows'][1]]}): errors {m1['e']}, slopes {m1['g']}  ->  theta = {m1['t']}", "",
         "After 30 passes:"]
    for k in ("batch", "mini", "sgd"):
        t.append(f"  {NAME[k]:15s} updates {G[k]['updates']:3d}  theta = {G[k]['end']}  J = {th(G[k]['end_cost'])}  highest J on the way = {th(max(G[k]['cost']))}")
    t += ["", "Cost after passes 1, 5, 10, 20, 30:"]
    for k in ("batch", "mini", "sgd"):
        t.append(f"  {NAME[k]:15s} " + ", ".join(th(G[k]["per_pass"][e]) for e in (1, 5, 10, 20, 30)))
    t += ["", f"Length {A.TOTAL} s: {len(A.STEPS)} steps + {SCENES[-1][1]} s recap."]
    out = os.path.join(OUT, "4-37-gd-three-types-animation-numbers.txt"); open(out, "w").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard",
           ["batch1", "batchrun", "sgdrun", "minirun", "overlay", "tradeoff"], numbers)
