"""make_pca_animation.py — Machine Learning (PEC-CS701E), Unit 3, Lecture 25: PCA by hand on 6 real iris flowers.

One example all through: 6 flowers from scikit-learn's iris data (rows 80, 82, 84, 99, 123, 145), two numbers each:
sepal length and petal length (cm). Steps: centre, standardise (divide by n), covariance, try every direction,
long axis (eigenvector), rotate, drop the short axis, the 1-D shadow, spread kept 90.1 %, recap.
Every number comes from u3_numbers.json (made by u3_numbers.py) and is re-checked here.

Usage: python3 make_pca_animation.py numbers | check | contact | cover | storyboard | video
"""
import os, json, math
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from anim_base_u3 import S, Anim, panel, L, ease, seg, OUT, MONO

HERE = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(HERE, "u3_numbers.json")))["L25"]
X = np.array(N["X"], float); MU = X.mean(0); SD = X.std(0)
Z = (X - MU) / SD
C = Z.T @ Z / len(Z); R = C[0, 1]
LAM = np.array([1 + R, 1 - R]); U1 = np.array([1, 1]) / math.sqrt(2); U2 = np.array([-1, 1]) / math.sqrt(2)
Z1, Z2 = Z @ U1, Z @ U2

# ---------- re-check the numbers ----------
assert np.allclose(MU, N["mean"]) and np.allclose(np.round(SD, 4), N["sd"]) and np.allclose(np.round(Z, 3), N["Z"])
assert abs(R - N["r"]) < 1e-4 and np.allclose(np.round(LAM, 4), N["lam"])
assert np.allclose(C @ U1, LAM[0] * U1) and np.allclose(C @ U2, LAM[1] * U2)
assert np.allclose(np.round(Z1, 3), N["z1"]) and np.allclose(np.round(Z2, 3), N["z2"])
assert abs(Z1.var() - LAM[0]) < 1e-9 and abs(LAM[0] / 2 - N["kept"]) < 1e-4
def spread(th): u = np.array([math.cos(th), math.sin(th)]); return float((Z @ u).var())
for d in (0, 30, 45, 90, 135): assert abs(spread(math.radians(d)) - (1 + R * math.sin(math.radians(2 * d)))) < 1e-12
PROD = Z[:, 0] * Z[:, 1]; assert np.allclose(np.round(PROD, 3), N["prod"]) and abs(PROD.mean() - R) < 1e-12

FOOT = "Machine Learning (PEC-CS701E) · Unit 3 · Lecture 25 · SKF"
PLOT = (0.08, 0.12, 0.40, 0.62)
LIM_RAW = ((5.0, 7.0), (3.4, 5.4)); LIM_C = ((-1.0, 1.0), (-1.0, 1.0)); LIM_Z = ((-2.4, 2.4), (-2.4, 2.4))
OFF = [(-0.2, 0.12), (0.0, -0.2), (-0.2, 0.0), (0.18, -0.06), (0.17, -0.06), (0.0, 0.18)]

def lerp(a, b, q): return a + (b - a) * q
def axes(fig, lim, xl="sepal length (cm)", yl="petal length (cm)"):
    a = fig.add_axes(PLOT); a.set_xlim(*lim[0]); a.set_ylim(*lim[1])
    a.set_xlabel(xl, fontsize=15); a.set_ylabel(yl, fontsize=15); a.tick_params(labelsize=13); a.grid(color=S.LIGHT, lw=1)
    return a
def dots(a, pts, hot=(), scale=1.0, col=None):
    for i, (x, y) in enumerate(pts):
        a.scatter([x], [y], s=240, color=col or S.NAVY, edgecolors=S.RED if i in hot else "white", linewidths=3 if i in hot else 1.5, zorder=5)
        a.text(x + OFF[i][0] * scale, y + OFF[i][1] * scale, str(i + 1), fontsize=14, fontweight="bold",
               color=S.RED if i in hot else S.NAVY, ha="center", va="center", zorder=6)
def lim_lerp(l1, l2, q): return tuple(tuple(lerp(np.array(l1[k]), np.array(l2[k]), q)) for k in range(2))

# ---------- scenes ----------
def sc_data(fig, p):
    a = axes(fig, LIM_RAW); n = int(np.clip(p * 1.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    dots(a, X[:n], hot=(n - 1,) if n and p < 0.62 else (), scale=0.5)
    rows = [L("flower  sepal length  petal length", 16, S.GREY, mono=True)]
    for i in range(n): rows.append(L(f"{i + 1:>4}      {X[i][0]:.1f} cm        {X[i][1]:.1f} cm", 16, S.RED if i == n - 1 and p < 0.62 else S.NAVY, mono=True))
    panel(fig, rows, x=0.54, y0=0.72, dy=0.052)
    if p > 0.66:
        panel(fig, [L("2 numbers per flower.", 18, S.NAVY, True), L("Can ONE number keep most of the story?", 17)], x=0.54, y0=0.33)

def sc_centre(fig, p):
    q = ease(seg(p, 0.15, 0.6)); a = axes(fig, lim_lerp(LIM_RAW, LIM_C, q), "sepal length − mean", "petal length − mean")
    a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    dots(a, X - q * MU, scale=lerp(0.5, 0.5, q))
    panel(fig, [L("Subtract the mean of each column", 18, S.NAVY, True), L(""),
                L("mean sepal length = 35.4 ÷ 6 = 5.9", 16, S.NAVY, False, True),
                L("mean petal length = 26.4 ÷ 6 = 4.4", 16, S.NAVY, False, True)], x=0.54, y0=0.72)
    if p > 0.62:
        panel(fig, [L("flower 1: (5.5 − 5.9, 3.8 − 4.4)", 16, S.NAVY, False, True), L("        = (−0.4, −0.6)", 16, S.NAVY, True, True),
                    L(""), L("The cloud now sits on (0, 0).", 17, S.NAVY, True)], x=0.54, y0=0.45)

def sc_scale(fig, p):
    q = ease(seg(p, 0.15, 0.6)); a = axes(fig, lim_lerp(LIM_C, LIM_Z, q), "z sepal (standardised)", "z petal (standardised)")
    a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    dots(a, (X - MU) / lerp(np.ones(2), SD, q), hot=(0,) if p > 0.6 else (), scale=lerp(0.5, 1.0, q))
    panel(fig, [L("Divide by the spread of each column", 18, S.NAVY, True), L("σ (sigma) = standard deviation, divide by n", 15), L(""),
                L(f"σ sepal = {SD[0]:.3f}   σ petal = {SD[1]:.3f}", 16, S.NAVY, False, True)], x=0.54, y0=0.72)
    if p > 0.6:
        panel(fig, [L(f"flower 1: −0.4 ÷ {SD[0]:.3f} = {Z[0][0]:.3f}", 16, S.RED, False, True),
                    L(f"          −0.6 ÷ {SD[1]:.3f} = {Z[0][1]:.3f}", 16, S.RED, False, True), L(""),
                    L("Now both columns count equally.", 17, S.NAVY, True)], x=0.54, y0=0.45)

def sc_cov(fig, p):
    a = axes(fig, LIM_Z, "z sepal", "z petal"); a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    n = int(np.clip(p * 1.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    dots(a, Z, hot=(n - 1,) if n and p < 0.62 else ())
    rows = [L("flower   z sepal × z petal", 16, S.GREY, mono=True)]
    for i in range(n): rows.append(L(f"{i + 1:>4}   {Z[i][0]:6.3f} × {Z[i][1]:6.3f} = {PROD[i]:6.3f}", 15, S.RED if i == n - 1 and p < 0.62 else S.NAVY, mono=True))
    panel(fig, rows, x=0.54, y0=0.74, dy=0.05)
    if p > 0.66:
        panel(fig, [L(f"average = {PROD.sum():.3f} ÷ 6 = {R:.3f}", 17, S.NAVY, True, True), L(""),
                    L("covariance matrix C =", 16, S.NAVY, True),
                    L(f"[ 1.000  {R:.3f} ]", 18, S.NAVY, True, True), L(f"[ {R:.3f}  1.000 ]", 18, S.NAVY, True, True)], x=0.54, y0=0.38, dy=0.05)

def line_and_shadows(a, th, col=S.RED):
    u = np.array([math.cos(th), math.sin(th)]); t = np.linspace(-2.6, 2.6, 2)
    a.plot(t * u[0], t * u[1], color=col, lw=3, zorder=3)
    for z in Z:
        s = z @ u; sh = s * u
        a.plot([z[0], sh[0]], [z[1], sh[1]], color=S.GREY, lw=1.2, ls="--", zorder=2)
        a.scatter([sh[0]], [sh[1]], s=70, color=col, zorder=4)

def sc_try(fig, p):
    a = axes(fig, LIM_Z, "z sepal", "z petal"); a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    deg = 135 * ease(seg(p, 0.05, 0.45)) if p < 0.55 else 135 - 90 * ease(seg(p, 0.55, 0.8))
    th = math.radians(deg); dots(a, Z); line_and_shadows(a, th)
    b = fig.add_axes((0.58, 0.16, 0.36, 0.40))
    ds = np.linspace(0, 135, 136); b.plot(ds, [spread(math.radians(d)) for d in ds], color=S.NAVY_M, lw=2.5)
    b.scatter([deg], [spread(th)], s=140, color=S.RED, zorder=5)
    b.set_xlim(0, 135); b.set_ylim(0, 2.0); b.set_xticks([0, 45, 90, 135]); b.tick_params(labelsize=13)
    b.set_xlabel("angle of the line (degrees)", fontsize=14); b.set_ylabel("spread of shadows", fontsize=14)
    fig.text(0.58, 0.70, f"angle {deg:5.1f}°   spread {spread(th):.3f}", fontsize=19, color=S.RED, fontweight="bold", family=MONO)
    fig.text(0.58, 0.63, "Shadow = drop each point straight onto the line.", fontsize=16, color=S.NAVY)
    if p > 0.8:
        b.annotate(f"biggest: 45°, {LAM[0]:.3f}", (45, LAM[0]), (60, 1.88), fontsize=15, color=S.NAVY, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=S.NAVY))

def arrows(a, scale=2.0, hot=False):
    for u, lam, name in ((U1, LAM[0], "u₁"), (U2, LAM[1], "u₂")):
        a.add_patch(FancyArrowPatch((0, 0), tuple(u * scale * math.sqrt(lam)), arrowstyle="-|>", mutation_scale=28, lw=4,
                                    color=S.NAVY if name == "u₁" else S.GREY, zorder=7))
        tip = u * scale * math.sqrt(lam)
        a.text(tip[0] + 0.15 * np.sign(tip[0]), tip[1] + 0.18, name, fontsize=18, fontweight="bold", color=S.NAVY if name == "u₁" else S.GREY)

def sc_eigen(fig, p):
    a = axes(fig, LIM_Z, "z sepal", "z petal"); a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    dots(a, Z); arrows(a)
    panel(fig, [L("Long axis and short axis", 19, S.NAVY, True), L("eigenvectors of C; spread = eigenvalue λ (lambda)", 15), L(""),
                L(f"u₁ = (0.707, 0.707)   λ₁ = {LAM[0]:.3f}", 17, S.NAVY, True, True),
                L(f"u₂ = (−0.707, 0.707)  λ₂ = {LAM[1]:.3f}", 17, S.GREY, True, True)], x=0.54, y0=0.72)
    if p > 0.5:
        panel(fig, [L("Check C u₁ = λ₁ u₁:", 17, S.NAVY, True),
                    L(f"1×0.707 + {R:.3f}×0.707 = {(1 + R) * U1[0]:.3f}", 16, S.NAVY, False, True),
                    L(f"{LAM[0]:.3f} × 0.707         = {LAM[0] * U1[0]:.3f}  ✓", 16, S.NAVY, False, True)], x=0.54, y0=0.40)

def sc_rotate(fig, p):
    q = ease(seg(p, 0.15, 0.6)); ang = -math.radians(45) * q
    Rm = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    a = axes(fig, LIM_Z, "new axis 1 (PC1)" if q > 0.99 else "", "new axis 2 (PC2)" if q > 0.99 else "")
    a.axhline(0, color=S.GREY, lw=1); a.axvline(0, color=S.GREY, lw=1)
    W = Z @ Rm.T; dots(a, W)
    for u, col in ((U1, S.NAVY), (U2, S.GREY)):
        tip = Rm @ u * 2.0; a.add_patch(FancyArrowPatch((0, 0), tuple(tip), arrowstyle="-|>", mutation_scale=28, lw=4, color=col, zorder=7))
    panel(fig, [L("Turn the picture: u₁ becomes the x-axis", 18, S.NAVY, True), L("new coordinates: z₁ = z · u₁,  z₂ = z · u₂", 15), L(""),
                L("flower 1:", 16, S.NAVY, True),
                L(f"z₁ = 0.707×({Z[0][0]:.3f}) + 0.707×({Z[0][1]:.3f})", 15, S.NAVY, False, True),
                L(f"   = {Z1[0]:.3f}", 16, S.NAVY, True, True),
                L(f"z₂ = {Z2[0]:.3f}", 16, S.NAVY, True, True)], x=0.54, y0=0.72)
    if p > 0.7: panel(fig, [L("Nothing is lost yet: only turned.", 17, S.NAVY, True)], x=0.54, y0=0.28)

def sc_drop(fig, p):
    q = ease(seg(p, 0.2, 0.65)); a = axes(fig, LIM_Z, "PC1", "PC2"); a.axhline(0, color=S.NAVY, lw=2.5); a.axvline(0, color=S.GREY, lw=1)
    for i in range(6): a.plot([Z1[i], Z1[i]], [Z2[i], 0], color=S.RED, lw=2.5, ls="--", alpha=1 - q * 0.5, zorder=3)
    dots(a, np.c_[Z1, Z2 * (1 - q)]) if q < 0.5 else None
    if q >= 0.5:
        for i, dy in enumerate([0.3, -0.35, -0.35, 0.3, 0.3, 0.3]):
            a.scatter([Z1[i]], [Z2[i] * (1 - q)], s=240, color=S.NAVY, edgecolors="white", linewidths=1.5, zorder=5)
            a.text(Z1[i], Z2[i] * (1 - q) + dy, str(i + 1), fontsize=14, fontweight="bold", color=S.NAVY, ha="center", va="center", zorder=6)
    panel(fig, [L("Drop the short axis: set z₂ to 0", 18, S.NAVY, True), L("keep k = 1 principal component", 15), L(""),
                L("z₂ thrown away (red):", 16, S.RED, True)] +
          [L(f"  flower {i + 1}: {Z2[i]:6.3f}", 15, S.RED, False, True) for i in range(6)], x=0.54, y0=0.72, dy=0.055)

def sc_shadow(fig, p):
    a = fig.add_axes((0.06, 0.36, 0.88, 0.24)); a.set_xlim(-2.0, 2.8); a.set_ylim(-1.8, 1.1); a.axhline(0, color=S.NAVY, lw=3)
    a.set_yticks([]); a.tick_params(labelsize=14); a.spines["left"].set_visible(False); a.set_xlabel("PC1 (one number per flower)", fontsize=16)
    n = int(np.clip(p * 1.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    order = np.argsort(Z1)
    for k, i in enumerate(order[:n]):
        a.scatter([Z1[i]], [0], s=320, color=S.NAVY, edgecolor="white", zorder=4)
        a.text(Z1[i], {0: 0.4, 1: -0.75, 2: -1.4, 3: 0.4, 4: 0.4, 5: -0.75}[i], f"{i + 1}: {Z1[i]:.3f}", ha="center", fontsize=15, fontweight="bold", color=S.NAVY)
    panel(fig, [L("Each flower is now ONE number.", 19, S.NAVY, True), L("small flowers on the left, big flowers on the right", 16)], x=0.06, y0=0.72)
    if p > 0.6:
        panel(fig, [L("2 numbers → 1 number, and the order of the flowers is kept.", 17, S.NAVY, True)], x=0.06, y0=0.22)

def sc_kept(fig, p):
    a = fig.add_axes((0.08, 0.14, 0.38, 0.56)); q = ease(seg(p, 0.05, 0.4))
    a.bar([1, 2], [LAM[0] * q, LAM[1] * q], color=[S.NAVY, S.RED], width=0.6)
    a.set_xticks([1, 2]); a.set_xticklabels(["PC1 (kept)", "PC2 (dropped)"], fontsize=14); a.set_ylim(0, 2.1)
    a.set_ylabel("spread (eigenvalue λ)", fontsize=14); a.tick_params(labelsize=13)
    if p > 0.4:
        a.text(1, LAM[0] + 0.05, f"{LAM[0]:.3f}", ha="center", fontsize=17, fontweight="bold", color=S.NAVY)
        a.text(2, LAM[1] + 0.05, f"{LAM[1]:.3f}", ha="center", fontsize=17, fontweight="bold", color=S.RED)
    panel(fig, [L("Total spread = λ₁ + λ₂ = 2.000", 18, S.NAVY, True, True), L("(2 standardised columns, 1 each)", 15), L(""),
                L(f"kept = {LAM[0]:.3f} ÷ 2 = {LAM[0] / 2 * 100:.1f}%", 18, S.NAVY, True, True),
                L(f"lost = {LAM[1]:.3f} ÷ 2 = {LAM[1] / 2 * 100:.1f}%", 18, S.RED, True, True)], x=0.54, y0=0.72)
    if p > 0.6:
        panel(fig, [L("Half the numbers,", 18, S.NAVY, True), L("90% of the story.", 18, S.NAVY, True)], x=0.54, y0=0.36)

CHAIN = [("data", "6 flowers"), ("centre", "− mean"), ("scale", "÷ σ"), ("covar.", f"r = {R:.3f}"), ("long axis", "u₁, λ₁"),
         ("rotate", "z₁, z₂"), ("drop", "z₂ = 0"), ("shadow", "1-D, 6 numbers"), ("kept", f"{LAM[0] / 2 * 100:.1f}%")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.094; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.22: break
        x = 0.03 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=15, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=13, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=16, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "Find the long axis of the cloud, turn it flat, keep its shadow.", ha="center", fontsize=19, color=S.NAVY, fontweight="bold")

SCENES = [
    ("data", 8, "Data", "6 real iris flowers, two numbers each", "data matrix X: 6 rows × 2 columns (sepal length, petal length, cm)"),
    ("centre", 8, "Centre", "Move the cloud so its middle is at zero", "centring: x − mean of each column"),
    ("scale", 8, "Scale", "Give both columns the same spread", "standardising: z = (x − mean) ÷ σ"),
    ("cov", 9, "Covar.", "Do the two numbers rise together?", "covariance of z sepal and z petal = average of the products = r"),
    ("try", 9, "Try lines", "Spin a line; find where the shadows spread most", "spread of the shadows on a line with unit direction u = u · (C u)"),
    ("eigen", 8, "Long axis", "The best line is the long axis of the cloud", "principal component = eigenvector of C:  C u = λ u"),
    ("rotate", 9, "Rotate", "Turn the picture so the long axis lies flat", "projection: z₁ = z · u₁,  z₂ = z · u₂"),
    ("drop", 8, "Drop", "Throw away the short axis", "dimensionality reduction: keep k = 1 of 2 components"),
    ("shadow", 8, "Shadow", "What is left: one number per flower", "the 1-D projection (scores on PC1)"),
    ("kept", 8, "Kept", "How much of the spread did we keep?", "explained variance ratio = λ₁ ÷ (λ₁ + λ₂)"),
    ("summary", 5, "", "Centre, scale, find the long axis, keep its shadow", "data → centre → scale → covariance → long axis → rotate → drop → shadow → kept"),
]
DRAW = {"data": sc_data, "centre": sc_centre, "scale": sc_scale, "cov": sc_cov, "try": sc_try, "eigen": sc_eigen,
        "rotate": sc_rotate, "drop": sc_drop, "shadow": sc_shadow, "kept": sc_kept, "summary": sc_summary}
A = Anim(SCENES, DRAW, FOOT, "3-25-pca")

def numbers():
    Lx = ["3-25 PCA animation: numbers on screen (recomputed by make_pca_animation.py numbers)", "",
          "Data: scikit-learn iris rows " + str(N["idx"]) + "; x = (sepal length, petal length) in cm:"]
    for i, x in enumerate(X): Lx.append(f"  {i + 1}: ({x[0]:.1f}, {x[1]:.1f})")
    Lx += [f"mean = {MU.tolist()}   sigma (divide by n) = {np.round(SD, 4).tolist()}",
           "standardised z (sepal, petal): " + str(np.round(Z, 3).tolist()),
           "products z_sepal x z_petal: " + str(np.round(PROD, 3).tolist()) + f"  sum {PROD.sum():.3f}, average r = {R:.4f}",
           f"covariance C = [[1, {R:.4f}], [{R:.4f}, 1]]",
           f"spread along angle d degrees = 1 + r sin(2d): 0 -> 1.000, 45 -> {1 + R:.4f}, 90 -> 1.000, 135 -> {1 - R:.4f}",
           f"eigenvalues: lambda1 = {LAM[0]:.4f}, lambda2 = {LAM[1]:.4f}; u1 = (0.7071, 0.7071), u2 = (-0.7071, 0.7071)",
           "z1 (PC1 scores): " + str(np.round(Z1, 3).tolist()), "z2 (dropped): " + str(np.round(Z2, 3).tolist()),
           f"var(z1) = {Z1.var():.4f}, var(z2) = {Z2.var():.4f}; kept = {LAM[0] / 2:.4f} ({LAM[0] / 2 * 100:.1f}%), lost {LAM[1] / 2 * 100:.1f}%"]
    out = os.path.join(OUT, "3-25-pca-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n")
    print("\n".join(Lx))

if __name__ == "__main__":
    import sys
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard", ["scale", "cov", "try", "rotate", "drop", "kept"], numbers)
