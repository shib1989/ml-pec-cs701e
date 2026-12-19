"""make_kmeans_animation.py — Machine Learning (PEC-CS701E), Unit 3, Lecture 21: K-Means on 12 real iris flowers.

One example all through: 12 flowers from scikit-learn's iris data (rows 10, 12, 36, 45, 57, 75, 89, 99, 100, 118,
121, 140), two numbers each: petal length and petal width (cm). K = 3. k-means++ start (seed 0 picks points 11, 2, 5),
assign, move, assign (point 6 changes team), move, stop, WCSS falls 8.20 -> 3.58 -> 3.01, recap.
Every number comes from u3_numbers.json (made by u3_numbers.py) and is re-checked here.

Usage: python3 make_kmeans_animation.py numbers | check | contact | cover | storyboard | video
"""
import os, json
import numpy as np
from matplotlib.patches import Circle
from anim_base_u3 import S, Anim, panel, L, ease, seg, OUT, MONO

HERE = os.path.dirname(os.path.abspath(__file__))
N = json.load(open(os.path.join(HERE, "u3_numbers.json")))["L21"]
P = np.array(N["points"], float)
INIT = N["init"]                                  # [10, 1, 4] = points 11, 2, 5
C0, C1, C2 = (np.array(N[k], float) for k in ("C0", "C1", "C2"))
A1, A2 = np.array(N["A1"]), np.array(N["A2"])
J = N["J"]; PP1, PP2 = N["pp1"], N["pp2"]; D1, D2 = np.array(N["D1"]), np.array(N["D2"])
SPECIES = N["species"]

# ---------- re-check the numbers ----------
def dist(a, b): return np.sqrt(((a - b) ** 2).sum(-1))
def assign(C): d = dist(P[:, None], C[None]); return d.argmin(1), float((d.min(1) ** 2).sum())
a, j = assign(C0); assert (a == A1).all() and abs(j - J[0]) < 0.01
a, j = assign(C1); assert (a == A2).all() and abs(j - J[1]) < 0.01
a, j = assign(C2); assert (a == A2).all() and abs(j - J[2]) < 0.01
assert np.allclose(C1[0], [27.8 / 5, 10.6 / 5]) and np.allclose(C1[2], [11.4 / 3, 3.6 / 3])
assert np.allclose(C2[0], [23.4 / 4, 9.2 / 4]) and np.allclose(C2[2], [15.8 / 4, 5.0 / 4])
assert np.round(dist(P[5], C0), 3).tolist() == [0.781, 3.27, 1.17]
assert np.round(dist(P[5], C1), 3).tolist() == [1.365, 3.231, 0.632]
assert INIT == [10, 1, 4] and abs(PP1[1] - 0.212) < 1e-9 and abs(PP2[4] - 0.276) < 1e-9
# k-means++ chances recomputed: chance of each point = D^2 / sum(D^2)
d2 = ((P - P[10]) ** 2).sum(1); assert np.allclose(np.round(d2 / d2.sum(), 3), PP1)
d2b = np.min(((P[:, None] - P[[10, 1]][None]) ** 2).sum(-1), 1); assert np.allclose(np.round(d2b / d2b.sum(), 3), PP2)
# the teams match the hidden species (team 1 = virginica, team 2 = setosa, team 3 = versicolor)
assert all({0: 2, 1: 0, 2: 1}[t] == s for t, s in zip(A2, SPECIES))

TEAM = ["#1B2A4A", "#D97706", "#0F766E"]          # C1 navy, C2 amber, C3 teal (red is kept for 'current')
FOOT = "Machine Learning (PEC-CS701E) · Unit 3 · Lecture 21 · SKF"
PLOT = (0.07, 0.12, 0.47, 0.62)
OFF = {0: (0.27, 0.2), 1: (-0.3, -0.16), 2: (-0.36, 0.05), 3: (0.0, 0.3), 4: (0.0, 0.18), 5: (0.0, 0.17),
       6: (-0.22, 0.06), 7: (0.2, -0.1), 8: (0.22, 0.12), 9: (0.0, -0.2), 10: (0.0, 0.18), 11: (-0.25, 0.12)}
COFF = {0: (0.15, -0.25), 1: (0.5, -0.2), 2: (0.15, -0.25)}

def plot_ax(fig):
    a = fig.add_axes(PLOT)
    a.set_xlim(0.5, 7.5); a.set_ylim(-0.2, 2.9)
    a.set_xlabel("petal length (cm)", fontsize=15); a.set_ylabel("petal width (cm)", fontsize=15)
    a.tick_params(labelsize=13); a.grid(color=S.LIGHT, lw=1)
    return a

def draw_points(a, teams=None, hot=(), lines_to=None, n=12):
    for i in range(n):
        x, y = P[i]
        if lines_to is not None and teams is not None:
            cx, cy = lines_to[teams[i]]
            a.plot([x, cx], [y, cy], color=TEAM[teams[i]], lw=1.6, alpha=0.5, zorder=2)
        fc = TEAM[teams[i]] if teams is not None else "white"
        ec = S.RED if i in hot else (TEAM[teams[i]] if teams is not None else S.NAVY)
        a.scatter([x], [y], s=230, color=fc, edgecolors=ec, linewidths=4 if i in hot else 2, zorder=4)
        dx, dy = OFF[i]
        a.text(x + dx, y + dy, str(i + 1), fontsize=13, fontweight="bold", color=S.RED if i in hot else S.NAVY,
               ha="center", va="center", zorder=5)

def draw_centres(a, C, k_list=(0, 1, 2), hot=()):
    for k in k_list:
        x, y = C[k]; col = S.RED if k in hot else TEAM[k]
        a.scatter([x], [y], s=900, marker="X", color=col, edgecolors="white", linewidths=2, zorder=6)
        a.text(x + COFF[k][0], y + COFF[k][1], f"C{k + 1}", fontsize=16, fontweight="bold", color=col, zorder=7)

def legend_teams(fig, y=0.10, x0=0.60):
    for k in range(3):
        fig.patches.append(Circle((x0 + k * 0.11, y + 0.012), 0.011, transform=fig.transFigure, facecolor=TEAM[k]))
        fig.text(x0 + 0.015 + k * 0.11, y, f"team C{k + 1}", fontsize=14, color=TEAM[k], fontweight="bold")

def f2(v): return f"({v[0]:.2f}, {v[1]:.2f})"
def cnt(p, n=12, speed=1.5): return int(np.clip(p * speed, 0, 1) * n + 0.999) if p > 0.03 else 0

# ---------- scenes ----------
def sc_flowers(fig, p):
    n = cnt(p, speed=1.6)
    rows = [L("flower  petal length  petal width", 16, S.GREY, mono=True)]
    for i in range(n):
        rows.append(L(f"{i + 1:>4}      {P[i][0]:.1f} cm       {P[i][1]:.1f} cm", 16,
                      S.RED if i == n - 1 and p < 0.62 else S.NAVY, mono=True))
    panel(fig, rows, x=0.05, y0=0.74, dy=0.05)
    if p > 0.66:
        panel(fig, [L("Iris data (R. A. Fisher, 1936)", 18, S.NAVY, True), L("4 setosa, 4 versicolor, 4 virginica", 16),
                    L(""), L("We HIDE the species names.", 18, S.NAVY, True), L("K-Means sees only", 16),
                    L("the two numbers.", 16)], x=0.62, y0=0.70)

def sc_points(fig, p):
    a = plot_ax(fig); n = cnt(p)
    draw_points(a, n=n, hot=(n - 1,) if 0 < n and p < 0.66 else ())
    i = max(n - 1, 0)
    panel(fig, [L(f"flower {i + 1} → point ({P[i][0]:.1f}, {P[i][1]:.1f})", 18, S.NAVY, True, True)], x=0.60, y0=0.70)
    if p > 0.7:
        panel(fig, [L("Close points = similar flowers.", 18, S.NAVY, True), L("Our eyes see 3 groups.", 17),
                    L("K-Means must find them", 17), L("from numbers only, K = 3.", 17)], x=0.60, y0=0.52)

def sc_first(fig, p):
    a = plot_ax(fig); draw_points(a, hot=(10,) if p < 0.6 else ())
    if p > 0.3: draw_centres(a, C0, (0,), hot=(0,) if p < 0.6 else ())
    panel(fig, [L("k-means++, pick 1:", 19, S.NAVY, True), L("one point at random", 17), L(""),
                L("the draw (seed 0) gives point 11", 17, S.NAVY)], x=0.60, y0=0.70)
    if p > 0.3:
        panel(fig, [L(f"C1 = point 11 = {P[10][0]:.1f}, {P[10][1]:.1f}", 18, TEAM[0], True, True)], x=0.60, y0=0.45)

def chance_bars(fig, probs, pick, title):
    b = fig.add_axes((0.62, 0.155, 0.34, 0.26))
    cols = [S.RED if i == pick else S.NAVY_M for i in range(12)]
    b.bar(range(1, 13), [v * 100 for v in probs], color=cols)
    b.set_xticks(range(1, 13)); b.tick_params(labelsize=12)
    b.set_xlabel("point", fontsize=14); b.set_ylabel("chance (%)", fontsize=14)
    b.set_title(title, fontsize=15, color=S.NAVY)
    b.text(pick + 1, probs[pick] * 100 + 1, f"{probs[pick] * 100:.1f}%", ha="center", fontsize=14, color=S.RED, fontweight="bold")
    b.set_ylim(0, 38)

def sc_second(fig, p):
    a = plot_ax(fig); draw_points(a, hot=(1,) if p > 0.6 else ()); draw_centres(a, C0, (0,))
    if p > 0.6: draw_centres(a, C0, (0, 1), hot=(1,))
    panel(fig, [L("Pick 2: far points get a bigger chance", 18, S.NAVY, True),
                L("chance grows with D²,", 16), L("D = distance to the nearest centre", 16)], x=0.60, y0=0.72)
    if p > 0.2: chance_bars(fig, PP1, 1, "small flowers 1–4 are far from C1")
    if p > 0.6: fig.text(0.60, 0.50, "The draw picks point 2 → C2", fontsize=17, color=S.NAVY, fontweight="bold")

def sc_third(fig, p):
    a = plot_ax(fig); draw_points(a, hot=(4,) if p > 0.6 else ()); draw_centres(a, C0, (0, 1))
    if p > 0.6: draw_centres(a, C0, (0, 1, 2), hot=(2,))
    panel(fig, [L("Pick 3: distance to the NEAREST centre", 18, S.NAVY, True),
                L("points near C1 or C2: almost 0", 16)], x=0.60, y0=0.72)
    if p > 0.2: chance_bars(fig, PP2, 4, "middle flowers 5–10 now get the chance")
    if p > 0.6: fig.text(0.60, 0.50, "The draw picks point 5 → C3", fontsize=17, color=S.NAVY, fontweight="bold")

def sc_assign1(fig, p):
    a = plot_ax(fig); n = cnt(p)
    for i in range(12):
        x, y = P[i]
        if i < n:
            cx, cy = C0[A1[i]]; a.plot([x, cx], [y, cy], color=TEAM[A1[i]], lw=1.6, alpha=0.5)
        fc = TEAM[A1[i]] if i < n else "white"
        ec = S.RED if i == 5 and 0.3 < p < 0.8 else (TEAM[A1[i]] if i < n else S.NAVY)
        a.scatter([x], [y], s=230, color=fc, edgecolors=ec, linewidths=4 if ec == S.RED else 2, zorder=4)
        dx, dy = OFF[i]; a.text(x + dx, y + dy, str(i + 1), fontsize=13, fontweight="bold", color=S.NAVY, ha="center", va="center")
    draw_centres(a, C0)
    panel(fig, [L("Point 6 = (4.4, 1.4)", 18, S.RED, True, True), L(""),
                L(f"to C1: {D1[5][0]:.3f}  ← nearest", 16, TEAM[0], True, True),
                L(f"to C2: {D1[5][1]:.3f}", 16, S.NAVY, False, True),
                L(f"to C3: {D1[5][2]:.3f}", 16, S.NAVY, False, True)], x=0.60, y0=0.74, dy=0.05)
    if p > 0.66:
        panel(fig, [L("Round 1 teams", 18, S.NAVY, True)] +
              [L(f"C{k + 1}: points {', '.join(str(i + 1) for i in range(12) if A1[i] == k)}", 16, TEAM[k], True) for k in range(3)],
              x=0.60, y0=0.41)
    legend_teams(fig)

def move_scene(fig, p, Cfrom, Cto, teams, worked):
    a = plot_ax(fig)
    q = ease(seg(p, 0.15, 0.55)); C = Cfrom + (Cto - Cfrom) * q
    draw_points(a, teams=teams, lines_to=C)
    for k in range(3):
        if not np.allclose(Cfrom[k], Cto[k]):
            a.scatter([Cfrom[k][0]], [Cfrom[k][1]], s=500, marker="X", color=TEAM[k], alpha=0.25, zorder=5)
    draw_centres(a, C, hot=tuple(k for k in range(3) if not np.allclose(Cfrom[k], Cto[k])) if p < 0.6 else ())
    panel(fig, worked, x=0.60, y0=0.73, dy=0.056)
    legend_teams(fig)

def sc_move1(fig, p):
    worked = [L("C1 = mean of points 6, 9, 10, 11, 12", 16, S.NAVY, True), L(""),
              L("length: 27.8 ÷ 5 = 5.56", 16, S.NAVY, False, True), L("width:  10.6 ÷ 5 = 2.12", 16, S.NAVY, False, True), L("")]
    if p > 0.6:
        worked += [L("New centres:", 16, S.NAVY, True)] + [L(f"C{k + 1} = {f2(C1[k])}", 16, TEAM[k], True, True) for k in range(3)]
    move_scene(fig, p, C0, C1, A1, worked)

def sc_assign2(fig, p):
    a = plot_ax(fig)
    teams = A2 if p > 0.62 else A1
    draw_points(a, teams=teams, lines_to=C1, hot=(5,) if p < 0.9 else ()); draw_centres(a, C1)
    panel(fig, [L("Round 2: point 6 = (4.4, 1.4)", 18, S.RED, True), L(""),
                L(f"to C1 {f2(C1[0])}: {D2[5][0]:.3f}", 16, S.NAVY, False, True),
                L(f"to C3 {f2(C1[2])}: {D2[5][2]:.3f}", 16, S.NAVY, False, True)], x=0.60, y0=0.72)
    if p > 0.62:
        fig.text(0.60, 0.36, f"{D2[5][2]:.3f} < {D2[5][0]:.3f}: point 6 moves to C3.", fontsize=18, color=S.NAVY, fontweight="bold")
        fig.text(0.60, 0.29, "Every other point stays.", fontsize=17, color=S.NAVY)
    legend_teams(fig)

def sc_move2(fig, p):
    worked = [L("Round 2 means", 17, S.NAVY, True), L("")]
    worked += [L(f"C{k + 1}: {f2(C1[k])} → {f2(C2[k])}", 16, TEAM[k], True, True) for k in range(3)]
    worked += [L(""), L("C2 keeps the same 4 points,", 16), L("so it does not move.", 16)]
    move_scene(fig, p, C1, C2, A2, worked)

def sc_stop(fig, p):
    a = plot_ax(fig); draw_points(a, teams=A2, lines_to=C2); draw_centres(a, C2)
    panel(fig, [L("Round 3: measure again", 18, S.NAVY, True), L(""), L("points that change team: 0", 17, S.NAVY, True, True)],
          x=0.60, y0=0.72)
    if p > 0.35:
        panel(fig, [L("No change → the centres stay.", 17), L("So K-Means stops.", 20, S.NAVY, True), L(""),
                    L("Unhide the species:", 16), L("C1 virginica, C2 setosa, C3 versicolor", 16, S.NAVY, True),
                    L("12 of 12 match.", 16, S.NAVY, True)], x=0.60, y0=0.52)
    legend_teams(fig)

def sc_wcss(fig, p):
    a = fig.add_axes((0.08, 0.14, 0.42, 0.56))
    n = cnt(p, 3, 1.8)
    a.bar([1, 2, 3][:n], J[:n], color=[S.NAVY_M, S.NAVY_M, S.NAVY][:n], width=0.6)
    for i in range(n): a.text(i + 1, J[i] + 0.15, f"{J[i]:.2f}", ha="center", fontsize=17, fontweight="bold", color=S.NAVY)
    a.set_xlim(0.4, 3.6); a.set_ylim(0, 9.5); a.set_xticks([1, 2, 3])
    a.set_xticklabels(["round 1", "round 2", "round 3"], fontsize=14)
    a.set_ylabel("WCSS (cm²)", fontsize=15); a.tick_params(labelsize=13)
    panel(fig, [L("WCSS = add up, for every point,", 17, S.NAVY), L("(distance to its own centre)²", 17, S.NAVY, True), L(""),
                L("Assign and move can only lower it.", 17), L("So K-Means always stops.", 17)], x=0.58, y0=0.72)
    if p > 0.7:
        fig.text(0.58, 0.25, f"{J[0]:.2f} → {J[1]:.2f} → {J[2]:.2f}", fontsize=24, color=S.NAVY, fontweight="bold", family=MONO)

CHAIN = [("measure", "12 flowers"), ("plot", "(length, width)"), ("k-means++", "3 starts"), ("assign", "nearest"),
         ("move", "mean"), ("repeat", "round 2"), ("stop", "0 changes"), ("WCSS", "8.20→3.01")]
def sc_summary(fig, p):
    s = p * 5.0; n = len(CHAIN); w = 0.105; gap = (0.94 - n * w) / (n - 1)
    for i, (word, sub) in enumerate(CHAIN):
        if s < 0.15 + i * 0.22: break
        x = 0.03 + i * (w + gap)
        from matplotlib.patches import FancyBboxPatch
        fig.patches.append(FancyBboxPatch((x, 0.46), w, 0.11, boxstyle="round,pad=0,rounding_size=0.012",
                                          transform=fig.transFigure, facecolor=S.NAVY, edgecolor="none"))
        fig.text(x + w / 2, 0.515, word, ha="center", va="center", fontsize=16, color="white", fontweight="bold")
        fig.text(x + w / 2, 0.41, sub, ha="center", va="center", fontsize=13, color=S.GREY)
        if i < n - 1: fig.text(x + w + gap / 2, 0.515, "→", ha="center", va="center", fontsize=16, color=S.NAVY)
    if s > 2.4:
        fig.text(0.5, 0.25, "Start well, assign to the nearest centre, move it to the mean, repeat until nothing moves.",
                 ha="center", fontsize=18, color=S.NAVY, fontweight="bold")

SCENES = [
    ("flowers", 8, "Measure", "12 real iris flowers, two numbers each", "data: x = (petal length, petal width) in cm; no labels used"),
    ("points", 7, "Plot", "Each flower becomes a point", "feature vector x in a 2-D feature space; K = 3 teams wanted"),
    ("first", 8, "Start 1", "k-means++: the first centre is one random point", "initialisation step 1: c₁ drawn uniformly from the data"),
    ("second", 9, "Start 2", "The next centre is likely to be far away", "k-means++: P(x) = D(x)² ÷ Σ D²,  D = distance to nearest chosen centre"),
    ("third", 8, "Start 3", "The third centre fills the empty middle", "k-means++ again, with two centres chosen"),
    ("assign1", 8, "Assign", "Each flower joins its nearest centre", "assignment step: team of x = the k with the smallest ‖x − cₖ‖"),
    ("move1", 8, "Move", "Each centre moves to the middle of its team", "update step: cₖ = mean of the points in team k"),
    ("assign2", 8, "Assign 2", "Round 2: point 6 changes team", "assignment step again, with the moved centres"),
    ("move2", 7, "Move 2", "The centres move again", "update step again: new means"),
    ("stop", 7, "Stop", "Round 3: nobody changes team, so we stop", "convergence: the assignments no longer change"),
    ("wcss", 8, "WCSS", "The total spread falls every round", "WCSS = Σ over points of ‖x − c(own team)‖²  (within-cluster sum of squares)"),
    ("summary", 5, "", "Start, assign, move, repeat until nothing changes", "measure → plot → k-means++ → assign → move → repeat → stop"),
]
DRAW = {"flowers": sc_flowers, "points": sc_points, "first": sc_first, "second": sc_second, "third": sc_third,
        "assign1": sc_assign1, "move1": sc_move1, "assign2": sc_assign2, "move2": sc_move2, "stop": sc_stop,
        "wcss": sc_wcss, "summary": sc_summary}
A = Anim(SCENES, DRAW, FOOT, "3-21-kmeans")

def numbers():
    Lx = ["3-21 K-Means animation: numbers on screen (recomputed by make_kmeans_animation.py numbers)", "",
          "Data: scikit-learn iris rows " + str(N["idx"]) + "; x = (petal length, petal width) in cm:"]
    for i, (x, s) in enumerate(zip(P, SPECIES)): Lx.append(f"  {i + 1:>2}: ({x[0]:.1f}, {x[1]:.1f})   species {['setosa', 'versicolor', 'virginica'][s]} (hidden)")
    Lx += ["", "k-means++ (numpy default_rng(0)): first pick = point 11 = (4.9, 2.0)",
           "  chance of pick 2, per point (%): " + str([round(v * 100, 1) for v in PP1]) + " -> point 2 drawn",
           "  chance of pick 3, per point (%): " + str([round(v * 100, 1) for v in PP2]) + " -> point 5 drawn",
           f"Start centres C1, C2, C3: {C0.tolist()}",
           f"Point 6 to C1, C2, C3 (round 1): {D1[5].tolist()} -> C1",
           f"Round 1 teams (C1..C3 = 1..3): {(A1 + 1).tolist()}   WCSS = {J[0]:.2f}",
           f"Round 1 means: {C1.tolist()}   (C1 = (27.8/5, 10.6/5); C3 = (11.4/3, 3.6/3))",
           f"Point 6 to C1, C2, C3 (round 2): {D2[5].tolist()} -> moves to C3",
           f"Round 2 teams: {(A2 + 1).tolist()}   WCSS = {J[1]:.2f}",
           f"Round 2 means: {C2.tolist()}   (C1 = (23.4/4, 9.2/4); C3 = (15.8/4, 5.0/4))",
           f"Round 3 teams: same, changes = 0, WCSS = {J[2]:.2f} -> stop",
           "Teams vs hidden species: C1 = virginica, C2 = setosa, C3 = versicolor, 12 of 12 match"]
    out = os.path.join(OUT, "3-21-kmeans-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n")
    print("\n".join(Lx))

if __name__ == "__main__":
    import sys
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard",
           ["points", "second", "assign1", "assign2", "stop", "summary"], numbers)
