"""make_lik_animation_a.py — Lecture 11 animation (v2): likelihood, and why we take the log.

One example all the way through: 10 real tumours from the breast cancer data (4 malignant, 6 benign; picked with a
fixed random seed). Model: "each tumour is malignant with chance p" (one number, like a coin). The DATA stays fixed;
we slide the PARAMETER p, give each tumour the chance of its own label, multiply the 10 chances (the likelihood),
and watch the likelihood curve build. Then: the product gets tiny (underflow), log turns the product into a sum,
the log curve has the same peak, flipping the sign gives a bowl, and −log likelihood ÷ 10 is the log loss.
Every number comes from numbers_a.json (make_numbers_a.py) and is re-checked here. Follows his SOP for teaching
animations (19 Dec 2026), ML override.

Usage: python3 make_lik_animation_a.py numbers | check | contact | cover | storyboard | video
Data: Breast Cancer Wisconsin (Diagnostic), UCI via scikit-learn, CC BY 4.0. Watermark: the lecturer's own photo.
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from anim_base_a import S, plt, Anim, ease, seg, OUT, MONO
from matplotlib.patches import FancyBboxPatch

N = json.load(open(os.path.join(HERE, "numbers_a.json")))
Co, Ti = N["L11"]["coin"], N["L11"]["tiny"]
LAB = np.array(Co["labels"]); RAD = Co["radius"]; K = int(LAB.sum()); NN = len(LAB)

# ---------- recompute and check every number on screen ----------
def lik(p): return float(np.prod(np.where(LAB == 1, p, 1 - p)))
assert K == 4 and NN == 10
assert abs(lik(0.2) - Co["L02"]) / Co["L02"] < 1e-3 and abs(lik(0.4) - Co["L04"]) / Co["L04"] < 1e-3
assert round(np.log(lik(0.4)), 3) == Co["logL04"] and round(np.log(0.4), 3) == Co["log04"] and round(np.log(0.6), 3) == Co["log06"]
assert round(-np.log(lik(0.4)) / NN, 3) == Co["mean_nll"]
assert round(K * np.log(0.4) + (NN - K) * np.log(0.6), 3) == Co["logL04"]
PG = np.linspace(0.02, 0.98, 400); LG = np.array([lik(p) for p in PG])
assert abs(PG[np.argmax(LG)] - 0.4) < 0.005 and abs(PG[np.argmax(np.log(LG))] - 0.4) < 0.005
LMAX = LG.max() * 1000

# ---------- drawing helpers ----------
X0, CW, GAP = 0.07, 0.075, 0.0123
def chips(fig, n=10, p=None, logs=False, hot=None):
    for i in range(n):
        x = X0 + i * (CW + GAP); m = LAB[i] == 1
        fig.patches.append(FancyBboxPatch((x, 0.60), CW, 0.075, boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure,
                                          facecolor=S.NAVY if m else S.LIGHT, edgecolor=S.RED if hot == i else "none", linewidth=3))
        fig.text(x + CW / 2, 0.6375, "M" if m else "B", ha="center", va="center", fontsize=22, fontweight="bold", color="white" if m else S.NAVY)
        fig.text(x + CW / 2, 0.695, f"r {RAD[i]:.1f}", ha="center", va="center", fontsize=12, color=S.GREY)
        if p is not None:
            c = p if m else 1 - p
            fig.text(x + CW / 2, 0.565, f"{c:.2f}", ha="center", va="center", fontsize=17, color=S.NAVY, fontweight="bold", family=MONO)
            if logs:
                fig.text(x + CW / 2, 0.522, f"{np.log(c):.3f}".replace("-", "−"), ha="center", va="center", fontsize=14, color=S.RED, family=MONO)
    if p is not None:
        fig.text(X0 - 0.005, 0.565, "chance", ha="right", va="center", fontsize=13, color=S.GREY)
        if logs: fig.text(X0 - 0.005, 0.522, "log", ha="right", va="center", fontsize=13, color=S.RED)

GRAPH = (0.07, 0.12, 0.40, 0.33); GRAPH2 = (0.56, 0.12, 0.40, 0.33)
def lik_ax(fig, upto=None, cur=None, box=GRAPH, alpha=1.0):
    a = fig.add_axes(box)
    a.set_xlim(0, 1); a.set_ylim(0, LMAX * 1.25); a.grid(color=S.LIGHT, lw=0.8)
    a.set_xlabel("p (the value we try)", fontsize=14); a.set_ylabel("L(p) × 10⁻³", fontsize=14); a.tick_params(labelsize=12)
    if upto is not None:
        m = PG <= upto; a.plot(PG[m], LG[m] * 1000, color=S.NAVY, lw=3.5, alpha=alpha)
    if cur is not None: a.scatter([cur], [lik(cur) * 1000], s=150, color=S.RED, zorder=5)
    fig.text(box[0], box[1] + box[3] + 0.012, "likelihood: multiply the 10 chances", fontsize=15, color=S.NAVY, fontweight="bold")
    return a

def log_ax(fig, upto=None, cur=None, flip=False, box=GRAPH2):
    a = fig.add_axes(box); sg = -1 if flip else 1
    a.set_xlim(0, 1); a.set_ylim((0, 25) if flip else (-25, 0)); a.grid(color=S.LIGHT, lw=0.8)
    a.set_xlabel("p (the value we try)", fontsize=14); a.set_ylabel("−log L(p)" if flip else "log L(p)", fontsize=14); a.tick_params(labelsize=12)
    if upto is not None:
        m = PG <= upto; a.plot(PG[m], sg * np.log(LG[m]), color=S.NAVY, lw=3.5)
    if cur is not None: a.scatter([cur], [sg * np.log(lik(cur))], s=150, color=S.RED, zorder=5)
    fig.text(box[0], box[1] + box[3] + 0.012, "flip the sign: a bowl" if flip else "log-likelihood: add the 10 logs", fontsize=15, color=S.NAVY, fontweight="bold")
    return a

def side(fig, rows, x=0.56, y0=0.43, dy=0.055):
    y = y0
    for t, fs, c, b, mono in rows:
        fig.text(x, y, t, fontsize=fs, color=c, fontweight="bold" if b else "normal", family=MONO if mono else None, va="top"); y -= dy * fs / 16
def R(t, fs=17, c=S.NAVY, b=False, mono=False): return (t, fs, c, b, mono)
def fmtL(v): return f"{v:.6f}" if v >= 1e-4 else f"{v:.7f}"
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def nice(v):
    if v >= 1e-4: return f"{v:.6f}"
    e = int(np.floor(np.log10(v))); return f"{v / 10 ** e:.1f} × 10{str(e).translate(SUP)}"

# ---------- scenes ----------
def sc_data(fig, p):
    n = int(np.clip(p * 1.7, 0, 1) * 10 + 0.999) if p > 0.03 else 0
    chips(fig, n)
    if p > 0.6:
        side(fig, [R("4 malignant (M), 6 benign (B).", 19, S.NAVY, True), R("This data is FIXED: it never moves.", 18),
                   R("r = mean radius of the tumour", 14, S.GREY)], x=0.07, y0=0.45)

def sc_guess(fig, p):
    chips(fig, 10, 0.2 if p > 0.3 else None)
    side(fig, [R("Model: each tumour is malignant", 18, S.NAVY, True), R("with chance p. One number to learn.", 18, S.NAVY, True), R(""),
               R("Try p = 0.2:", 18, S.RED, True), R("M gets 0.2, B gets 1 − 0.2 = 0.8.", 17)], x=0.07, y0=0.45)

def sc_mult(fig, p):
    chips(fig, 10, 0.2)
    lik_ax(fig, cur=0.2 if p > 0.6 else None)
    side(fig, [R("Chance of the whole data = product:", 17, S.NAVY, True),
               R("0.2⁴ × 0.8⁶", 20, S.NAVY, True, True), R(f"= {fmtL(Co['L02'])}", 20, S.RED, True, True), R(""),
               R("Formal name: the likelihood L(p).", 16, S.GREY)])

def sc_slide(fig, p):
    q = 0.05 + ease(seg(p, 0.05, 0.9)) * 0.90
    chips(fig, 10, q)
    lik_ax(fig, upto=q, cur=q)
    side(fig, [R("Slide p; the data stays.", 19, S.NAVY, True), R(""), R(f"p = {q:.2f}", 20, S.RED, True, True),
               R(f"L(p) = {nice(lik(q))}", 20, S.NAVY, True, True), R(""),
               R("Probability: p fixed, data varies.", 15, S.GREY), R("Likelihood: data fixed, p varies.", 15, S.GREY)], y0=0.46, dy=0.05)

def sc_peak(fig, p):
    q = 0.95 - ease(seg(p, 0.05, 0.45)) * 0.55
    chips(fig, 10, q)
    a = lik_ax(fig, upto=0.98, cur=q)
    if p > 0.45: a.axvline(0.4, color=S.GREY, ls="--", lw=2)
    side(fig, [R(f"p = {q:.2f}", 20, S.RED, True, True), R(f"L = {nice(lik(q))}", 20, S.NAVY, True, True), R("")] +
         ([R("Highest at p = 0.4 = 4/10:", 18, S.NAVY, True), R("the share of malignant tumours.", 17),
           R("maximum likelihood estimate", 15, S.GREY)] if p > 0.45 else []))

def sc_tiny(fig, p):
    rows = Ti["by_n"]; a = fig.add_axes((0.20, 0.14, 0.40, 0.50))
    vals = [-v for _, v in rows]; yy = np.arange(len(rows))[::-1]
    n = int(np.clip(p * 1.6, 0, 1) * len(rows) + 0.999) if p > 0.03 else 0
    a.barh(yy[:n], vals[:n], color=[S.NAVY_T, S.NAVY_M, S.NAVY_M, S.NAVY][:n], height=0.6)
    for k in range(n): a.text(vals[k] + 5, yy[k], f"{vals[k]:.0f} zeros", va="center", fontsize=16, fontweight="bold", color=S.NAVY)
    a.set_yticks(yy); a.set_yticklabels([f"{m} tumours" for m, _ in rows], fontsize=15); a.set_xlim(0, 340); a.set_ylim(-0.6, 3.9)
    a.set_xlabel("zeros after the decimal point in L", fontsize=14); a.tick_params(axis="x", labelsize=12)
    a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
    if p > 0.55:
        a.axvline(45, color=S.RED_M, ls="--", lw=2.5); a.text(48, 3.55, "float32 limit", fontsize=14, color=S.RED)
        a.axvline(324, color=S.RED, ls="--", lw=2.5); a.text(320, 3.55, "float64 limit", fontsize=14, color=S.RED, ha="right")
    side(fig, [R("Every tumour multiplies in", 18, S.NAVY, True), R("one more number below 1.", 18, S.NAVY, True), R(""),
               R("All 569: L ≈ 10" + str(int(round(Ti['log10_all']))).translate(SUP), 18, S.NAVY, True, True)] +
         ([R(""), R(f"float32 says 0.0 after {Ti['f32_zero_at']} tumours.", 17, S.RED, True)] if p > 0.55 else []), x=0.64, y0=0.62)

def sc_log(fig, p):
    chips(fig, 10, 0.4, logs=p > 0.2)
    side(fig, [R("log turns × into +:", 19, S.NAVY, True), R("log(a × b) = log a + log b", 18, S.NAVY, False, True), R("")] +
         ([R(f"4 × ({Co['log04']}) + 6 × ({Co['log06']})".replace("-", "−"), 18, S.NAVY, True, True),
           R(f"= {Co['logL04']}".replace("-", "−"), 20, S.RED, True, True), R(""),
           R("A sum of 10 (or a million) logs never vanishes.", 16, S.GREY)] if p > 0.45 else []), x=0.07, y0=0.45)

def sc_same(fig, p):
    q = 0.05 + ease(seg(p, 0.05, 0.85)) * 0.90
    a = lik_ax(fig, upto=q, cur=q); b = log_ax(fig, upto=q, cur=q)
    if p > 0.85: a.axvline(0.4, color=S.GREY, ls="--", lw=2); b.axvline(0.4, color=S.GREY, ls="--", lw=2)
    fig.text(0.07, 0.66, f"p = {q:.2f}     L = {nice(lik(q))}     log L = " + f"{np.log(lik(q)):.3f}".replace("-", "−"), fontsize=19, color=S.NAVY, fontweight="bold", family=MONO)
    if p > 0.85: fig.text(0.07, 0.59, "Both peak at p = 0.4: log only grows, so the best p does not move.", fontsize=18, color=S.RED, fontweight="bold")

def sc_flip(fig, p):
    q = 0.9 - ease(seg(p, 0.15, 0.75)) * 0.5
    lik_ax(fig, upto=0.98, cur=0.4); b = log_ax(fig, upto=0.98, cur=q, flip=True)
    if p > 0.75: b.axvline(0.4, color=S.GREY, ls="--", lw=2)
    fig.text(0.07, 0.66, f"−log L(p): a bowl.  p = {q:.2f}   −log L = {-np.log(lik(q)):.3f}", fontsize=19, color=S.NAVY, fontweight="bold", family=MONO)
    fig.text(0.07, 0.59, "Walk downhill to the bottom: gradient descent, Lecture 10.", fontsize=18, color=S.NAVY)

def sc_loss(fig, p):
    chips(fig, 10, 0.4, logs=True)
    side(fig, [R(f"Average over the 10 tumours:   {-Co['logL04']:.3f} ÷ 10 = {Co['mean_nll']}", 18, S.NAVY, True, True), R(""),
               R("= the log loss:  −[ y·log p + (1 − y)·log(1 − p) ]", 18, S.RED, True, True), R(""),
               R("Logistic regression: each tumour gets its OWN p from the S-curve.", 17, S.NAVY, True),
               R("Same formula. Smallest log loss = largest likelihood.", 17, S.NAVY)], x=0.07, y0=0.45)

CHAIN = [("data", "fixed: 4 M, 6 B"), ("guess p", "a chance each"), ("multiply", "= likelihood"), ("slide p", "curve builds"),
         ("peak", "p = 0.4"), ("tiny", "underflow"), ("log", "× becomes +"), ("−log ÷ 10", "= log loss 0.673")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.105; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.25: break
        x = 0.03 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=16, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=13, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=16, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "Probability: p fixed, data varies.  Likelihood: data fixed, p varies.  Log: same peak, no underflow.",
                 ha="center", fontsize=18, color=S.NAVY, fontweight="bold")

SCENES = [
    ("data", 7, "Data", "Ten real tumours: the data is fixed", "breast cancer data (UCI): 4 malignant (M), 6 benign (B); r = mean radius"),
    ("guess", 8, "Guess p", "Guess a chance p for 'malignant'", "model: P(M) = p, P(B) = 1 − p  (one parameter, like a coin)"),
    ("mult", 8, "Multiply", "Multiply the ten chances", "likelihood L(p) = p⁴ (1 − p)⁶  (data fixed, p is the variable)"),
    ("slide", 10, "Slide p", "Slide p: the likelihood curve builds", "likelihood function over the parameter p"),
    ("peak", 8, "Peak", "The best p makes this data most likely", "maximum likelihood estimate p̂ = 4/10 = 0.4"),
    ("tiny", 9, "Too tiny", "More tumours: the product melts towards 0", "underflow: floating-point numbers have a smallest size"),
    ("log", 9, "Log", "Log turns the product into a sum", "log-likelihood: log L = Σ log(chance of each label)"),
    ("same", 9, "Same peak", "The log curve peaks at the same p", "log is increasing, so argmax L = argmax log L"),
    ("flip", 8, "Flip", "Flip the sign: a bowl we can walk down", "negative log-likelihood −log L(p): minimise it"),
    ("loss", 9, "Log loss", "Divide by 10: that is the log loss", "mean negative log-likelihood = log loss (cross-entropy)"),
    ("summary", 5, "", "Data fixed, slide p, multiply, take the log", "data → guess p → multiply → slide → peak → tiny → log → −log ÷ n = log loss"),
]
DRAW = {"data": sc_data, "guess": sc_guess, "mult": sc_mult, "slide": sc_slide, "peak": sc_peak, "tiny": sc_tiny, "log": sc_log,
        "same": sc_same, "flip": sc_flip, "loss": sc_loss, "summary": sc_summary}
A = Anim(SCENES, DRAW, "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 11 · SKF", "2-11-likelihood-and-log")

def numbers():
    Lx = ["2-11 likelihood and log animation: numbers on screen (recomputed by make_lik_animation_a.py numbers)", "",
          f"Ten real tumours (breast cancer rows {Co['idx']}, seed 6):", "  labels (1 = malignant): " + str(LAB.tolist()),
          "  mean radius: " + str(RAD), "", "Model: each tumour malignant with chance p.  L(p) = p^4 (1-p)^6"]
    for pp in (0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 0.9): Lx.append(f"  p = {pp}: L = {lik(pp):.6g},  log L = {np.log(lik(pp)):.3f}")
    Lx += [f"Peak at p = 0.4: L = {Co['L04']}, log L = {Co['logL04']} = 4 x {Co['log04']} + 6 x {Co['log06']}",
           f"-log L / 10 = {Co['mean_nll']} (log loss of the model 'p = 0.4 for every tumour')", "",
           f"All 569 tumours, p = {Ti['p']} ({Ti['n_mal']} malignant): L = {Ti['prod64']} (about 10^{Ti['log10_all']}), sum of logs = {Ti['logsum']}",
           "zeros after the decimal point (from -log10 L): " + ", ".join(f"{n} tumours: {-v:.1f}" for n, v in Ti["by_n"]),
           f"float32 product becomes 0.0 after {Ti['f32_zero_at']} tumours (data order); float64 limit about 10^-324", "",
           f"Length {A.TOTAL} s, {len(A.STEPS)} steps + 5 s recap"]
    out = os.path.join(OUT, "2-11-likelihood-and-log-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["guess", "slide", "peak", "tiny", "same", "loss"], numbers)
