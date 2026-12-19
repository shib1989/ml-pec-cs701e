"""make_knn_animation_b.py — Lecture 15 animation: KNN names a new iris flower from its 12 known neighbours.

One real example all through: 12 real iris flowers (6 versicolor, 6 virginica; petal length and width in cm) and
one new real flower, row 147 of the iris file, (5.0, 1.9), truly virginica. Steps: the known flowers, the new
flower, one distance by hand, all 12 distances, sort, k = 3, vote (versicolor, wrong), k = 5, vote (virginica,
right), the truth for k = 1, 3, 5, 7, then a 5-second recap. Numbers come from numbers_b.json
(make_numbers_b.py) and are asserted here. Follows the lecturer's SOP for teaching animations.

Usage: python3 make_knn_animation_b.py numbers | check | contact | cover | storyboard | video
Data: iris, R. A. Fisher (1936), UCI Machine Learning Repository via scikit-learn, CC BY 4.0.
"""
import os, sys, json
import numpy as np
from anim_base_b import S, Anim, panel, L, ease, seg, AMBER, MONO, OUT, HERE, plt
from matplotlib.patches import Circle, FancyBboxPatch

N = json.load(open(os.path.join(HERE, "numbers_b.json")))["L15"]
P = np.array(N["points"]); LAB = np.array(N["labels"]); Q = np.array(N["q"]); D = np.array(N["dist"]); ORD = N["order"]
V = {int(k): v for k, v in N["votes"].items()}
# re-check the numbers on screen
assert np.allclose(np.round(np.sqrt(((P - Q) ** 2).sum(1)), 2), D)
assert ORD[0] == 8 and round(0.2 ** 2 + 0.1 ** 2, 2) == 0.05 and round(np.sqrt(0.05), 2) == D[8] == 0.22
assert V[3][0] == [0, 2, 1] and V[5][0] == [0, 2, 3] and [V[k][1] for k in (1, 3, 5, 7)] == [2, 1, 2, 2]
KIND = {1: "versicolor", 2: "virginica"}; COL = {1: S.NAVY, 2: AMBER}; MK = {1: "o", 2: "s"}
FOOT = "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 15 · SKF"
R3, R5 = D[ORD[2]], D[ORD[4]]

SCENES = [
    ("flowers", 8, "Known", "We already know these 12 flowers", "training data: x = (petal length, petal width) in cm, each with a label"),
    ("new", 7, "New", "A new flower arrives: which kind is it?", "query point x_new = (5.0, 1.9); its label is unknown"),
    ("measure", 9, "Measure", "Measure its distance to flower 9", "Euclidean distance d = √((x₁ − y₁)² + (x₂ − y₂)²)"),
    ("all", 9, "All", "Now measure to every known flower", "one distance per training example: 12 distances"),
    ("sort", 8, "Sort", "Sort them: nearest first", "rank the training examples by distance"),
    ("k3", 8, "k = 3", "Take the 3 nearest flowers", "k = 3 nearest neighbours (k = how many neighbours vote)"),
    ("vote3", 8, "Vote 3", "They vote: versicolor wins, 2 to 1", "majority vote among the k neighbours"),
    ("k5", 8, "k = 5", "Now take 5 nearest: two more join", "k = 5 nearest neighbours"),
    ("vote5", 8, "Vote 5", "The answer changes: virginica wins, 3 to 2", "majority vote with k = 5"),
    ("truth", 8, "Truth", "The flower is really virginica", "so the choice of k matters: pick k on a held-out part of the data (Lecture 5)"),
    ("summary", 5, "", "Measure, sort, take k nearest, vote", "known flowers → new flower → measure → sort → take k → vote → answer"),
]

# ---------- the scatter plot (left) ----------
OFF = {i: (0, 0.13) for i in range(12)}
OFF.update({8: (-0.16, 0.08), 0: (0.05, -0.17), 3: (-0.02, 0.13), 4: (-0.02, -0.18), 10: (-0.05, 0.13), 11: (0.1, 0.11)})
def plot_ax(fig):
    a = fig.add_axes((0.06, 0.11, 0.52, 0.62))
    a.set_xlim(3.0, 7.0); a.set_ylim(0.6, 3.3); a.set_aspect("equal", adjustable="box")
    a.set_xlabel("petal length (cm)", fontsize=14); a.set_ylabel("petal width (cm)", fontsize=14)
    a.tick_params(labelsize=12); a.grid(color=S.LIGHT, lw=1)
    return a

def draw_points(a, n=12, hot=(), dim=(), newest=None):
    for i in range(n):
        x, y = P[i]; c = LAB[i]
        al = 0.3 if i in dim else 1.0
        a.scatter([x], [y], s=240, marker=MK[c], color=COL[c], alpha=al, zorder=4, edgecolors="white", linewidths=1.2)
        if i in hot or i == newest:
            a.scatter([x], [y], s=620, marker="o", facecolors="none", edgecolors=S.RED, linewidths=3.2, zorder=5)
        dx, dy = OFF[i]
        a.text(x + dx, y + dy, str(i + 1), fontsize=13, fontweight="bold", color=S.RED if i in hot else S.NAVY,
               ha="center", va="center", alpha=max(al, 0.5), zorder=6)

def draw_q(a, fill=S.RED, edge="white", label=True):
    a.scatter([Q[0]], [Q[1]], s=900, marker="*", color=fill, edgecolors=edge, linewidths=2, zorder=7)
    if label: a.text(Q[0] + 0.12, Q[1] + 0.16, "new", fontsize=14, fontweight="bold", color=S.RED, zorder=8)

def legend(fig, y=0.075):
    for k, (c, nm) in enumerate([(1, "versicolor"), (2, "virginica")]):
        x = 0.62 + k * 0.14
        fig.patches.append((Circle if c == 1 else _Sq)((x, y + 0.012), 0.009, transform=fig.transFigure, facecolor=COL[c]))
        fig.text(x + 0.016, y, nm, fontsize=14, color=COL[c], fontweight="bold")
    fig.text(0.62 + 0.28, y, "★ new", fontsize=14, color=S.RED, fontweight="bold", family="DejaVu Sans")
def _Sq(xy, r, **k): return FancyBboxPatch((xy[0] - r, xy[1] - r * 1.6), 2 * r, 3.2 * r, boxstyle="square,pad=0", **k)

def lines(a, idx, col=S.GREY, lw=1.6, ls="--", alpha=0.8):
    for i in idx:
        a.plot([Q[0], P[i][0]], [Q[1], P[i][1]], ls=ls, lw=lw, color=col, alpha=alpha, zorder=2)

# ---------- scenes ----------
def sc_flowers(fig, p):
    a = plot_ax(fig)
    n = int(np.clip(p * 1.6, 0, 1) * 12 + 0.999) if p > 0.03 else 0
    draw_points(a, n, newest=n - 1 if p < 0.62 else None)
    rows = [L("flower  length  width  kind", 15, S.GREY, mono=True)]
    for i in range(n):
        rows.append(L(f"{i + 1:>5}   {P[i][0]:.1f}    {P[i][1]:.1f}   {KIND[LAB[i]]}", 15,
                      S.RED if (i == n - 1 and p < 0.62) else COL[LAB[i]], True, True))
    panel(fig, rows, y0=0.73, dy=0.044)
    legend(fig)

def sc_new(fig, p):
    a = plot_ax(fig); draw_points(a)
    if p > 0.1:
        s = ease(seg(p, 0.1, 0.4)); a.scatter([Q[0]], [Q[1]], s=900 * s, marker="*", color=S.RED, edgecolors="white", linewidths=2, zorder=7)
        if p > 0.4: a.text(Q[0] + 0.12, Q[1] + 0.16, "new", fontsize=14, fontweight="bold", color=S.RED, zorder=8)
    panel(fig, [L("New flower (row 147 of the iris file)", 18, S.RED, True), L(""),
                L(f"petal length = {Q[0]:.1f} cm", 18, S.NAVY, False, True), L(f"petal width  = {Q[1]:.1f} cm", 18, S.NAVY, False, True),
                L("kind = ?", 22, S.RED, True, True)], y0=0.72)
    if p > 0.6:
        panel(fig, [L("Idea: a flower looks like", 18, S.NAVY, True), L("its nearest neighbours.", 18, S.NAVY, True),
                    L("So ask the neighbours.", 17)], y0=0.36)
    legend(fig)

def sc_measure(fig, p):
    a = plot_ax(fig); draw_points(a, hot=(8,)); draw_q(a)
    if p > 0.1: lines(a, [8], col=S.RED, lw=3, ls="-")
    rows = [L("New flower (5.0, 1.9) to flower 9 (4.8, 1.8)", 17, S.NAVY, True), L("")]
    if p > 0.2: rows += [L("d = √((5.0−4.8)² + (1.9−1.8)²)", 16, S.NAVY, False, True)]
    if p > 0.38: rows += [L("  = √(0.2² + 0.1²)", 16, S.NAVY, False, True)]
    if p > 0.52: rows += [L("  = √(0.04 + 0.01) = √0.05", 16, S.NAVY, False, True)]
    if p > 0.64: rows += [L(f"  = {D[8]:.2f} cm", 20, S.RED, True, True)]
    panel(fig, rows, y0=0.72, dy=0.066)
    if p > 0.7:
        fig.text(0.62, 0.24, "Straight-line distance on the plot:", fontsize=17, color=S.NAVY)
        fig.text(0.62, 0.19, "small d = similar flower.", fontsize=17, color=S.NAVY, fontweight="bold")
    legend(fig)

def dist_table(fig, n, y0=0.72, hot=()):
    for i in range(n):
        col, row = i // 6, i % 6
        x = 0.62 + col * 0.18; y = y0 - row * 0.07
        c = S.RED if i in hot else COL[LAB[i]]
        fig.text(x, y, f"{i + 1:>2}: {D[i]:.2f}", fontsize=18, color=c, fontweight="bold", family=MONO, va="top")

def sc_all(fig, p):
    a = plot_ax(fig)
    n = int(np.clip(p * 1.5, 0, 1) * 12 + 0.999) if p > 0.03 else 0
    lines(a, range(n)); draw_points(a, newest=n - 1 if (p < 0.66 and n) else None); draw_q(a)
    fig.text(0.62, 0.76, "flower: distance (cm)", fontsize=16, color=S.GREY, va="top")
    dist_table(fig, n, y0=0.70, hot=(n - 1,) if p < 0.66 else ())
    if p > 0.7:
        fig.text(0.62, 0.22, "12 flowers, 12 distances.", fontsize=18, color=S.NAVY, fontweight="bold")
    legend(fig)

def sorted_rows(fig, k_hot=0, fade=1.0, y0=0.735):
    fig.text(0.62, y0 + 0.01, "rank flower  d (cm) kind", fontsize=14, color=S.GREY, family=MONO, va="top")
    n = int(np.clip(fade, 0, 1) * 12 + 0.999) if fade > 0.02 else 0
    for r_ in range(n):
        i = ORD[r_]; on = r_ < k_hot
        c = (COL[LAB[i]] if on else S.GREY) if k_hot else COL[LAB[i]]
        fig.text(0.62, y0 - 0.04 - r_ * 0.043, f"{r_ + 1:>3}  {i + 1:>4}   {D[i]:.2f}  {KIND[LAB[i]]}", fontsize=14,
                 color=c, family=MONO, fontweight="bold" if (on or not k_hot) else "normal", va="top")
    if k_hot:
        y = y0 - 0.04 - (k_hot - 1) * 0.043 - 0.038
        fig.add_artist(plt.Line2D([0.62, 0.975], [y, y], color=S.RED, lw=2.5, ls="--", transform=fig.transFigure))
        fig.text(0.975, y + 0.006, f"k = {k_hot}", ha="right", fontsize=15, color=S.RED, fontweight="bold")

def sc_sort(fig, p):
    a = plot_ax(fig); lines(a, range(12), alpha=0.35); draw_points(a); draw_q(a)
    sorted_rows(fig, fade=seg(p, 0.05, 0.6) * 1.0)
    legend(fig)

def circle(a, r, alpha=1.0):
    a.add_patch(Circle(Q, r, fill=False, ls="--", lw=2.5, color=S.RED, alpha=alpha, zorder=3))

def sc_k(fig, p, k, r_from):
    a = plot_ax(fig)
    near = ORD[:k]; rr = r_from + (D[ORD[k - 1]] + 0.04 - r_from) * ease(seg(p, 0.1, 0.5))
    lines(a, near, col=S.RED, lw=2.5, ls="-"); circle(a, rr)
    draw_points(a, hot=near if p > 0.5 else ORD[:k - 2 if k == 5 else 0], dim=[i for i in range(12) if i not in near]); draw_q(a)
    sorted_rows(fig, k_hot=k)
    legend(fig)

def sc_k3(fig, p): sc_k(fig, p, 3, 0.0)
def sc_k5(fig, p): sc_k(fig, p, 5, R3 + 0.04)

def vote_box(fig, k, p, answer_after=0.45):
    v = V[k][0]
    fig.text(0.62, 0.72, f"Votes with k = {k}", fontsize=20, color=S.NAVY, fontweight="bold", va="top")
    for j, c in enumerate((1, 2)):
        y = 0.58 - j * 0.12
        fig.text(0.62, y, KIND[c], fontsize=19, color=COL[c], fontweight="bold", va="center")
        shown = int(np.clip(seg(p, 0.05, 0.4) * v[c] + 0.999, 0, v[c])) if p > 0.05 else 0
        for m in range(shown):
            fig.patches.append(FancyBboxPatch((0.77 + m * 0.045, y - 0.03), 0.035, 0.06, boxstyle="round,pad=0,rounding_size=0.006",
                                              transform=fig.transFigure, facecolor=COL[c], edgecolor="none"))
        fig.text(0.77 + 3 * 0.045 + 0.02, y, str(v[c]) if p > 0.4 else "", fontsize=22, color=COL[c], fontweight="bold", va="center")
    if p > answer_after:
        win = V[k][1]
        fig.patches.append(FancyBboxPatch((0.62, 0.25), 0.33, 0.09, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=COL[win], edgecolor="none"))
        fig.text(0.785, 0.295, f"answer: {KIND[win]}", fontsize=22, color="white", fontweight="bold", ha="center", va="center")

def sc_vote(fig, p, k):
    a = plot_ax(fig); near = ORD[:k]
    lines(a, near, col=S.RED, lw=2.5, ls="-"); circle(a, D[ORD[k - 1]] + 0.04)
    draw_points(a, hot=near, dim=[i for i in range(12) if i not in near])
    win = V[k][1]
    draw_q(a, fill=COL[win] if p > 0.5 else S.RED, edge=S.RED if p > 0.5 else "white")
    vote_box(fig, k, p)
    if k == 5 and p > 0.6:
        fig.text(0.62, 0.17, "Same flower, different k: a different answer.", fontsize=16, color=S.RED, fontweight="bold")
    legend(fig)
def sc_vote3(fig, p): sc_vote(fig, p, 3)
def sc_vote5(fig, p): sc_vote(fig, p, 5)

def sc_truth(fig, p):
    a = plot_ax(fig); draw_points(a); draw_q(a, fill=AMBER, edge=S.NAVY, label=False)
    a.text(Q[0] + 0.12, Q[1] + 0.16, "virginica", fontsize=14, fontweight="bold", color=AMBER, zorder=8)
    fig.text(0.62, 0.72, "The iris file says: virginica", fontsize=20, color=S.NAVY, fontweight="bold", va="top")
    fig.text(0.62, 0.64, " k  vers : virg  answer", fontsize=15, color=S.GREY, family=MONO, va="top")
    for j, k in enumerate((1, 3, 5, 7)):
        if p < 0.08 + j * 0.13: break
        v, win = V[k]; ok = win == 2
        y = 0.585 - j * 0.07
        fig.text(0.62, y, f"{k:>2}     {v[1]} : {v[2]}    {KIND[win]:<10} {'right' if ok else 'wrong'}", fontsize=15,
                 color=S.NAVY if ok else S.RED, family=MONO, fontweight="bold", va="top")
    if p > 0.65:
        fig.text(0.62, 0.25, "k = 3 was fooled by two close versicolors.", fontsize=16, color=S.NAVY)
        fig.text(0.62, 0.19, "Pick k by testing on held-out flowers.", fontsize=17, color=S.NAVY, fontweight="bold")
    legend(fig)

CHAIN = [("know", "12 flowers"), ("new", "(5.0, 1.9)"), ("measure", "d = 0.22 …"), ("sort", "nearest first"),
         ("take k", "k = 3 or 5"), ("vote", "majority"), ("answer", "k = 5: virginica")]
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
        fig.text(0.5, 0.25, "No training: KNN keeps every flower and asks the nearest k.", ha="center", fontsize=19,
                 color=S.NAVY, fontweight="bold")

DRAW = {"flowers": sc_flowers, "new": sc_new, "measure": sc_measure, "all": sc_all, "sort": sc_sort, "k3": sc_k3,
        "vote3": sc_vote3, "k5": sc_k5, "vote5": sc_vote5, "truth": sc_truth, "summary": sc_summary}
A = Anim(SCENES, DRAW, FOOT, "2-15-knn")

def numbers():
    Lx = ["2-15 KNN animation: numbers on screen (recomputed from numbers_b.json, made by make_numbers_b.py)", "",
          "12 known iris flowers (rows of the scikit-learn iris file, 0-based) -> (petal length, petal width) cm, kind:"]
    for i in range(12):
        Lx.append(f"  {i + 1:>2}: row {N['train_rows'][i]:>3} -> ({P[i][0]:.1f}, {P[i][1]:.1f})  {KIND[LAB[i]]}   d = {D[i]:.2f}")
    Lx += ["", f"New flower: row {N['q_row']} -> ({Q[0]}, {Q[1]}), truly virginica",
           f"Flower 9 by hand: sqrt(0.2^2 + 0.1^2) = sqrt(0.05) = {D[8]:.2f}",
           "Sorted (rank: flower, d, kind): " + "; ".join(f"{r + 1}: {i + 1}, {D[i]:.2f}, {KIND[LAB[i]]}" for r, i in enumerate(ORD)),
           f"k = 3 votes (versicolor, virginica) = {V[3][0][1:]} -> {KIND[V[3][1]]}",
           f"k = 5 votes = {V[5][0][1:]} -> {KIND[V[5][1]]}",
           f"k = 1 -> {KIND[V[1][1]]};  k = 7 votes = {V[7][0][1:]} -> {KIND[V[7][1]]}",
           f"Circle radius: k = 3 -> {R3:.2f} cm, k = 5 -> {R5:.2f} cm (drawn 0.04 larger so the edge flower sits inside)"]
    out = os.path.join(OUT, "2-15-knn-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "contact",
           ["new", "measure", "sort", "vote3", "vote5", "truth"], numbers)
