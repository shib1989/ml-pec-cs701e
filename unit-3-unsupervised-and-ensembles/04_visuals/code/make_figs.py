"""make_figs.py — pictures for Machine Learning (PEC-CS701E) Unit 3 (Lectures 21-29), 1920x1080, SKF style.

Each picture: a hook line on top in plain words (big), the formal term small under it, labelled axes.
Every number comes from u3_numbers.json (made by u3_numbers.py) or from scikit-learn's bundled data.
Run: python3 u3_numbers.py && python3 make_figs.py
"""
import json, os, sys, math
import numpy as np
sys.path.insert(0, "/mnt/project-files/course-materials/machine-learning-v2/shared")
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette
from sklearn.datasets import load_wine, load_digits, load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

S.setup()
set_link_color_palette(["#1B2A4A", "#D97706", "#0F766E"])
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "u3_numbers.json")))
TEAM = ["#1B2A4A", "#D97706", "#0F766E"]
AMBER, TEAL = "#D97706", "#0F766E"
ONLY = sys.argv[1:]

def fig(title, sub, lec):
    f = plt.figure(figsize=S.FIGSIZE)
    S.title(f, title, sub)
    S.footer(f, f"Machine Learning (PEC-CS701E) · Unit 3 · Lecture {lec} · SKF")
    return f
def save(f, name): S.save(f, os.path.join(OUT, name)); print("wrote", name)
def box(f, x, y, w, h, text, fc=S.NAVY, tc="white", fs=20):
    f.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", transform=f.transFigure, fc=fc, ec="none"))
    f.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold")
def arrow(f, x1, y1, x2, y2, col=S.NAVY, lw=4):
    f.add_artist(FancyArrowPatch((x1, y1), (x2, y2), transform=f.transFigure, arrowstyle="-|>", mutation_scale=34, lw=lw, color=col))
def want(lec): return not ONLY or str(lec) in ONLY

# ===================== L21 K-Means =====================
if want(21):
    L = N["L21"]; P = np.array(L["points"]); A2 = np.array(L["A2"]); C2 = np.array(L["C2"])
    f = fig("12 flowers in, 3 teams out: nobody told K-Means the species", "clustering (grouping without labels): K-Means with K = 3 on petal length and width", 21)
    for j in range(2):
        a = f.add_axes((0.07 + j * 0.51, 0.17, 0.37, 0.58))
        for i, (x, y) in enumerate(P):
            a.scatter(x, y, s=260, color="white" if j == 0 else TEAM[A2[i]], edgecolor=S.NAVY if j == 0 else TEAM[A2[i]], lw=2.5, zorder=3)
        if j: a.scatter(C2[:, 0], C2[:, 1], s=700, marker="X", color=TEAM, edgecolor="white", lw=2, zorder=4)
        a.set_xlim(0.5, 7.5); a.set_ylim(-0.2, 2.9); a.grid(color=S.LIGHT)
        a.set_xlabel("petal length (cm)"); a.set_ylabel("petal width (cm)")
        a.set_title(["input: 12 unlabelled points", "output: 3 teams and their centres (X)"][j], fontsize=18, color=S.NAVY)
    arrow(f, 0.455, 0.46, 0.52, 0.46)
    save(f, "3-21-definition.png")

    f = fig("A bad start gets stuck: same 12 flowers, 4 times worse spread", "local minimum: plain K-Means only improves its start; k-means++ and many starts (n_init) fix it", 21)
    Ab = np.array(L["bad_A"]); Cb = np.array(L["bad_C"]); A1 = A2; Cg = C2
    for j, (A, C, J, ttl, col) in enumerate([(A2, Cg, L["J"][-1], "k-means++ start (points 11, 2, 5)", S.NAVY),
                                             (Ab, Cb, L["bad_J"], "bad start (points 1, 2, 3)", S.RED)]):
        a = f.add_axes((0.07 + j * 0.49, 0.22, 0.40, 0.55))
        for i, (x, y) in enumerate(P): a.scatter(x, y, s=240, color=TEAM[A[i]], zorder=3)
        a.scatter(C[:, 0], C[:, 1], s=700, marker="X", color=col, edgecolor="white", lw=2, zorder=4)
        a.set_xlim(0.5, 7.5); a.set_ylim(-0.2, 2.9); a.grid(color=S.LIGHT); a.set_xlabel("petal length (cm)"); a.set_ylabel("petal width (cm)")
        a.set_title(ttl, fontsize=18, color=col)
        f.text(0.07 + j * 0.49, 0.085, f"WCSS = {J:.2f}" + ["  (3 real teams)", "  (setosa split; 8 in one team)"][j],
               fontsize=19, fontweight="bold", color=col)
    save(f, "3-21-failure-bad-start.png")

# ===================== L22 choosing k =====================
if want(22):
    L = N["L22"]; ks = list(range(1, 11))
    f = fig("The bend in the curve: after k = 3, extra teams buy little", "elbow method: WCSS (within-cluster sum of squares) for k = 1 … 10, iris (150 flowers, 4 standardised columns)", 22)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    a.plot(ks, L["wcss"], "-o", color=S.NAVY, lw=3, ms=10)
    for k, v in zip(ks, L["wcss"]): a.text(k + (0.28 if k == 3 else 0), v + 18, f"{v:.1f}", ha="left" if k == 3 else "center", fontsize=15, color=S.NAVY)
    a.scatter([3], [L["wcss"][2]], s=600, facecolor="none", edgecolor=S.RED, lw=3, zorder=5)
    a.annotate("elbow at k = 3", (3, L["wcss"][2]), (4.3, 330), fontsize=19, color=S.RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S.RED, lw=2))
    a.set_xticks(ks); a.set_xlabel("k (number of teams)"); a.set_ylabel("WCSS"); a.set_ylim(0, 660)
    save(f, "3-22-elbow.png")

    f = fig("Silhouette: is a point closer to its own team than to the next team?", "s = (b − a) ÷ max(a, b);  a = mean distance to own team,  b = mean distance to the nearest other team", 22)
    a = f.add_axes((0.06, 0.42, 0.88, 0.30))
    for v, c in zip([2, 4, 6, 14, 16], [TEAM[0]] * 3 + [AMBER] * 2):
        a.scatter(v, 0, s=900, color=c, zorder=3); a.text(v, -0.55, str(v), ha="center", fontsize=20, color=S.NAVY, fontweight="bold")
    a.scatter(4, 0, s=1300, facecolor="none", edgecolor=S.RED, lw=3, zorder=4)
    a.annotate("", (2, 0.5), (6, 0.5), arrowprops=dict(arrowstyle="<->", color=S.NAVY, lw=2))
    a.text(4, 0.7, "a = (2 + 2) ÷ 2 = 2", ha="center", fontsize=18, color=S.NAVY, fontweight="bold")
    a.annotate("", (4, -1.05), (16, -1.05), arrowprops=dict(arrowstyle="<->", color=AMBER, lw=2))
    a.text(10, -1.4, "b = (10 + 12) ÷ 2 = 11", ha="center", fontsize=18, color=AMBER, fontweight="bold")
    a.set_xlim(0, 18); a.set_ylim(-1.7, 1.1); a.axis("off")
    f.text(0.06, 0.30, f"point 4:  s = (11 − 2) ÷ 11 = {L['s4']:.3f}   (near +1: well placed)", fontsize=21, color=S.NAVY, fontweight="bold", family="DejaVu Sans Mono")
    f.text(0.06, 0.22, f"point 6:  a = {L['a6']:.0f}, b = {L['b6']:.0f},  s = (9 − 3) ÷ 9 = {L['s6']:.3f}", fontsize=21, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.06, 0.12, "Team A = 2, 4, 6 (navy) · Team B = 14, 16 (amber) · example numbers", fontsize=16, color=S.GREY)
    save(f, "3-22-silhouette-hand.png")

    f = fig("Two tests, two answers: the elbow says 3, the silhouette says 2", "average silhouette score for k = 2 … 10 on iris (higher = cleaner teams); setosa is far away, the other two species overlap", 22)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    sil = L["sil"][1:]; kk = ks[1:]
    a.bar(kk, sil, color=[S.NAVY if k == 2 else (S.NAVY_M if k == 3 else S.NAVY_T) for k in kk], width=0.6)
    for k, v in zip(kk, sil): a.text(k, v + 0.012, f"{v:.3f}", ha="center", fontsize=15, color=S.NAVY, fontweight="bold")
    a.set_xticks(kk); a.set_xlabel("k (number of teams)"); a.set_ylabel("average silhouette"); a.set_ylim(0, 0.68)
    save(f, "3-22-silhouette-k.png")

    from sklearn.datasets import make_moons, make_blobs
    from sklearn.cluster import KMeans
    f = fig("Where K-Means breaks: bent shapes, one typing error, unequal sizes", "limits: K-Means draws straight borders half-way between centres and treats every team as a round blob", 22)
    Xm, ym = make_moons(n_samples=300, noise=0.06, random_state=0)
    lm = KMeans(2, n_init=10, random_state=0).fit_predict(Xm)
    a = f.add_axes((0.04, 0.22, 0.28, 0.48)); a.scatter(Xm[:, 0], Xm[:, 1], c=[TEAM[v] for v in lm], s=22); a.set_title("two moons (synthetic data)", fontsize=17, color=S.NAVY)
    a.set_xticks([]); a.set_yticks([])
    f.text(0.04, 0.085, f"right team: only {L['moon_acc'] * 100:.1f}%", fontsize=17, color=S.RED, fontweight="bold")
    P = np.array(N["L21"]["points"]); Po = np.vstack([P, [[14.0, 0.2]]])
    lo = KMeans(3, n_init=10, random_state=0).fit_predict(Po)
    a = f.add_axes((0.39, 0.22, 0.26, 0.48)); a.scatter(Po[:, 0], Po[:, 1], c=[TEAM[v] for v in lo], s=110)
    a.set_title("12 iris + one typo (1.4 typed 14.0)", fontsize=17, color=S.NAVY); a.set_xlabel("petal length (cm)", fontsize=14); a.set_ylabel("petal width (cm)", fontsize=14)
    a.annotate("typo", (14.0, 0.2), (11.5, 1.3), fontsize=16, color=S.RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S.RED))
    f.text(0.37, 0.085, f"sizes {L['outlier_sizes']}: typo alone", fontsize=17, color=S.RED, fontweight="bold")
    Xb, yb = make_blobs(n_samples=[500, 30], centers=[[0, 0], [3.2, 0]], cluster_std=[1.3, 0.3], random_state=0)
    lb = KMeans(2, n_init=10, random_state=0).fit_predict(Xb)
    a = f.add_axes((0.70, 0.22, 0.28, 0.48)); a.scatter(Xb[:, 0], Xb[:, 1], c=[TEAM[v] for v in lb], s=16); a.set_title("500 vs 30 points (synthetic)", fontsize=17, color=S.NAVY)
    a.set_xticks([]); a.set_yticks([])
    f.text(0.70, 0.085, f"found {L['blob_sizes_km'][0]} + {L['blob_sizes_km'][1]}, not 500 + 30", fontsize=17, color=S.RED, fontweight="bold")
    save(f, "3-22-limits.png")

# ===================== L23 hierarchical =====================
if want(23):
    L = N["L23"]; V = L["V"]
    f = fig("Join the two closest, again and again: the family tree of 5 flowers", "agglomerative clustering with single linkage on 5 petal lengths (cm); the height of each join = the distance", 23)
    a = f.add_axes((0.06, 0.48, 0.40, 0.26))
    a.axhline(0, color=S.GREY, lw=2)
    for i, v in enumerate(V):
        dx = [-0.12, 0.12, 0, 0, 0][i]
        a.scatter(v, 0, s=500, color=S.NAVY, zorder=3); a.text(v + dx, -0.5, f"{v}", ha="center", fontsize=18, color=S.NAVY, fontweight="bold")
        a.text(v + dx, 0.3, "ABCDE"[i], ha="center", fontsize=18, color=S.RED, fontweight="bold")
    a.set_xlim(1, 5.3); a.set_ylim(-0.8, 0.9); a.axis("off"); a.set_title("5 petal lengths on a line", fontsize=18, color=S.NAVY)
    rows = ["1st join: A + B   at 0.1", "2nd join: D + E   at 0.5", "3rd join: C + (D,E) at 1.1", "4th join: all     at 1.8"]
    for k, r in enumerate(rows): f.text(0.06, 0.38 - k * 0.065, r, fontsize=19, color=S.NAVY, family="DejaVu Sans Mono", fontweight="bold" if k == 0 else "normal")
    b = f.add_axes((0.55, 0.13, 0.41, 0.62))
    Z = np.array(L["link"]["single"], float)
    dendrogram(Z, labels=list("ABCDE"), ax=b, color_threshold=0, above_threshold_color=S.NAVY, leaf_font_size=18)
    b.set_ylabel("join height (distance, cm)"); b.set_title("dendrogram", fontsize=18, color=S.NAVY)
    save(f, "3-23-dendrogram-5.png")

    f = fig("How far apart are two teams? Three answers, three numbers", "linkage: single = closest pair, complete = farthest pair, average = mean of all pairs (team {1.4, 1.5} vs team {3.3, 4.4, 4.9})", 23)
    G1, G2 = [1.4, 1.5], [3.3, 4.4, 4.9]
    vals = [("single", 1.5, 3.3, L["link"]["single"][-1][2]), ("complete", 1.4, 4.9, L["link"]["complete"][-1][2]),
            ("average", None, None, L["avg_last"])]
    for j, (name, p, q, d) in enumerate(vals):
        a = f.add_axes((0.06, 0.58 - j * 0.21, 0.6, 0.16))
        a.axhline(0, color=S.LIGHT, lw=2)
        a.scatter(G1, [0, 0], s=400, color=TEAM[0], zorder=3); a.scatter(G2, [0, 0, 0], s=400, color=AMBER, zorder=3)
        if p is not None: a.annotate("", (p, 0.45), (q, 0.45), arrowprops=dict(arrowstyle="<->", color=S.RED, lw=2.5))
        else:
            for u in G1:
                for v in G2: a.plot([u, v], [0.15 + 0.05 * G2.index(v), 0.15 + 0.05 * G2.index(v)], color=S.RED, lw=1, alpha=0.6)
        a.set_xlim(1, 5.3); a.set_ylim(-0.4, 0.8); a.axis("off")
        f.text(0.70, 0.62 - j * 0.21, f"{name}: {d:.2f} cm", fontsize=24, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.15, "(mean of all 6 pairs)", fontsize=16, color=S.GREY)
    f.text(0.06, 0.075, "navy = team 1 {1.4, 1.5}    amber = team 2 {3.3, 4.4, 4.9}    red = the distance used", fontsize=17, color=S.NAVY)
    save(f, "3-23-linkage.png")

    f = fig("Cut the tree at one height: 12 flowers fall into 3 teams", "dendrogram of the 12 Lecture-21 flowers (average linkage, petal length and width); the red line cuts it into k = 3", 23)
    a = f.add_axes((0.07, 0.17, 0.88, 0.58))
    Z = np.array(L["Z12"]["average"], float)
    dd = dendrogram(Z, labels=[str(i + 1) for i in range(12)], ax=a, color_threshold=1.6, above_threshold_color=S.GREY, leaf_font_size=18)
    a.axhline(1.6, color=S.RED, lw=3, ls="--"); a.text(0.5, 1.68, "cut here → 3 teams", fontsize=18, color=S.RED, fontweight="bold")
    a.set_ylabel("join height (cm)"); a.set_xlabel("flower number (from Lecture 21)")
    save(f, "3-23-dendrogram-12.png")

    f = fig("Single linkage makes a chain: one giant team and a team of one", "team sizes on all 150 iris flowers, k = 3 (true species: 50, 50, 50)", 23)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    names = ["single", "complete", "average"]; w = 0.25
    for j in range(3):
        vals = [L["sizes"][m][j] for m in names]
        a.bar(np.arange(3) + (j - 1) * w, vals, width=w, color=[S.NAVY, S.NAVY_M, S.NAVY_T][j], label=["1st team", "2nd team", "3rd team"][j])
        for x, v in zip(np.arange(3) + (j - 1) * w, vals): a.text(x, v + 1.5, str(v), ha="center", fontsize=16, fontweight="bold", color=S.NAVY)
    a.axhline(50, color=S.RED, ls="--", lw=2, label="50 = true size")
    a.set_xticks(range(3)); a.set_xticklabels(["single linkage", "complete linkage", "average linkage"], fontsize=17)
    a.set_ylabel("flowers in the team"); a.set_ylim(0, 122); a.legend(fontsize=15, frameon=False, loc="upper center", ncol=4)
    save(f, "3-23-chaining.png")

# ===================== L24 curse of dimensionality =====================
if want(24):
    L = N["L24"]
    f = fig("To catch 10% of the data, the box edge must grow as dimensions grow", "hyper-cube in d dimensions: edge = 0.1^(1/d) of the full range (uniform data)", 24)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    ds = list(L["edge"].keys()); ev = list(L["edge"].values())
    a.bar(range(len(ds)), ev, color=[S.NAVY_T, S.NAVY_T, S.NAVY_M, S.NAVY, S.RED], width=0.6)
    for i, v in enumerate(ev): a.text(i, v + 0.02, f"{v:.3f}" + (f"  ({v * 100:.0f}% of each side)" if i == 3 else ""), ha="center", fontsize=17, fontweight="bold", color=S.NAVY)
    a.set_xticks(range(len(ds))); a.set_xticklabels([f"d = {d}" for d in ds], fontsize=17); a.set_ylabel("edge length needed (fraction)"); a.set_ylim(0, 1.12)
    save(f, "3-24-edge.png")

    f = fig("In many dimensions, the nearest and the farthest point look alike", "(farthest − nearest) ÷ nearest distance, 500 random points, one query point (numpy, seed 0)", 24)
    a = f.add_axes((0.09, 0.13, 0.85, 0.62))
    a.plot(L["dims"], L["ratio"], "-o", color=S.NAVY, lw=3, ms=10); a.set_xscale("log"); a.set_yscale("log")
    for d, v in zip(L["dims"], L["ratio"]):
        if d in (1, 10, 100, 1000): a.text(d, v * 1.4, f"{v:g}", ha="center", fontsize=16, fontweight="bold", color=S.NAVY)
    a.set_xlabel("number of dimensions d (log scale)"); a.set_ylabel("contrast (log scale)")
    save(f, "3-24-distances.png")

    f = fig("Add useless columns and KNN gets worse: 93% falls to about 55%", "wine data (178 wines, 13 real columns) + random noise columns; KNN (k = 5), scaled, mean of 5 seeds", 24)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    x = range(len(L["noise_n"]))
    a.plot(x, [v * 100 for v in L["noise_acc"]], "-o", color=S.NAVY, lw=3, ms=11)
    for i, v in enumerate(L["noise_acc"]): a.text(i, v * 100 + 2.5, f"{v * 100:.1f}%", ha="center", fontsize=16, fontweight="bold", color=S.RED if i >= 4 else S.NAVY)
    a.set_xticks(list(x)); a.set_xticklabels([str(n) for n in L["noise_n"]]); a.set_ylim(40, 105)
    a.set_xlabel("useless noise columns added"); a.set_ylabel("test accuracy (%)")
    save(f, "3-24-noise.png")

    f = fig("Feature selection: keep the 5 columns that separate the wines best", "SelectKBest with the ANOVA F-score (how far apart the 3 classes' means are, compared with the spread inside each class)", 24)
    a = f.add_axes((0.30, 0.17, 0.64, 0.59))
    fs = L["f_scores"]; order = sorted(fs, key=fs.get)
    a.barh(range(13), [fs[k] for k in order], color=[S.NAVY if k in L["kept5"] else S.LIGHT for k in order])
    a.set_yticks(range(13)); a.set_yticklabels([k.replace("od280/od315_of_diluted_wines", "od280/od315") for k in order], fontsize=15)
    for i, k in enumerate(order): a.text(fs[k] + 3, i, f"{fs[k]:.0f}", va="center", fontsize=14, color=S.NAVY)
    a.set_xlabel("F-score (higher = more useful)")
    f.text(0.72, 0.30, "navy = kept (5)\ngrey = dropped (8)", fontsize=19, color=S.NAVY, fontweight="bold", linespacing=1.6)
    save(f, "3-24-fscore.png")

# ===================== L25 PCA by hand =====================
if want(25):
    L = N["L25"]
    f = fig("Forget to scale, and PCA only hears the loudest column", "wine data: PCA on raw columns vs on standardised columns (share of spread caught by the first component)", 25)
    a = f.add_axes((0.08, 0.15, 0.45, 0.58))
    vals = [L["wine_raw_pc1"] * 100, L["wine_sc_pc1"] * 100]
    a.bar([0, 1], vals, color=[S.RED, S.NAVY], width=0.55)
    for i, v in enumerate(vals): a.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=22, fontweight="bold", color=[S.RED, S.NAVY][i])
    a.set_xticks([0, 1]); a.set_xticklabels(["raw columns", "standardised"], fontsize=17); a.set_ylabel("spread caught by PC1 (%)"); a.set_ylim(0, 112)
    f.text(0.58, 0.66, "Why? Column ranges in the wine data:", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.58, 0.57, f"proline: {L['proline_range'][0]} to {L['proline_range'][1]}", fontsize=20, color=S.RED, family="DejaVu Sans Mono")
    f.text(0.58, 0.50, f"hue:     {L['hue_range'][0]} to {L['hue_range'][1]}", fontsize=20, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.58, 0.38, f"Raw PC1 is {L['wine_raw_top_w']:.4f} proline:", fontsize=19, color=S.NAVY)
    f.text(0.58, 0.32, "it is just one column in disguise.", fontsize=19, color=S.NAVY)
    f.text(0.58, 0.20, "Fix: standardise first (StandardScaler).", fontsize=20, color=S.NAVY, fontweight="bold")
    save(f, "3-25-failure-unscaled.png")

    # a picture of the interactive (same maths as the HTML file)
    Z = np.array(L["Z"]); r = L["r"]; deg = 30; th = math.radians(deg); u = np.array([math.cos(th), math.sin(th)])
    sp = 1 + r * math.sin(2 * th)
    f = fig("Rotate the line yourself: the spread kept peaks at 45°", "3-25-pca-interactive.html: drag the slider; the page shows the shadows and the % of spread kept (same 6 flowers)", 25)
    a = f.add_axes((0.06, 0.17, 0.40, 0.58)); a.set_xlim(-2.4, 2.4); a.set_ylim(-2.4, 2.4); a.set_aspect("equal")
    a.axhline(0, color=S.LIGHT); a.axvline(0, color=S.LIGHT); a.grid(color=S.LIGHT)
    t = np.array([-2.6, 2.6]); a.plot(t * u[0], t * u[1], color=S.RED, lw=3)
    for z in Z:
        s = z @ u; a.plot([z[0], s * u[0]], [z[1], s * u[1]], ls="--", color=S.GREY); a.scatter(*(s * u), s=60, color=S.RED, zorder=4)
    a.scatter(Z[:, 0], Z[:, 1], s=200, color=S.NAVY, zorder=5); a.set_xlabel("z sepal"); a.set_ylabel("z petal")
    f.text(0.52, 0.68, f"angle: {deg}°", fontsize=24, color=S.NAVY, fontweight="bold")
    b = f.add_axes((0.52, 0.56, 0.42, 0.05)); b.set_xlim(0, 180); b.axhline(0.5, color=S.LIGHT, lw=8); b.axhline(0.5, xmax=deg / 180, color=S.NAVY, lw=8)
    b.scatter([deg], [0.5], s=500, color=S.RED, zorder=3); b.set_ylim(0, 1); b.axis("off")
    f.text(0.52, 0.45, f"spread of shadows = {sp:.3f}", fontsize=22, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.52, 0.38, f"kept = {sp:.3f} ÷ 2 = {sp / 2 * 100:.1f}%", fontsize=22, color=S.NAVY, fontweight="bold", family="DejaVu Sans Mono")
    f.text(0.52, 0.27, f"Best: 45° → {(1 + r) / 2 * 100:.1f}% kept", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.52, 0.20, f"Worst: 135° → {(1 - r) / 2 * 100:.1f}% kept", fontsize=20, color=S.RED, fontweight="bold")
    save(f, "3-25-interactive.png")

# ===================== L26 PCA in scikit-learn =====================
if want(26):
    L = N["L26"]; ks = list(range(1, 14))
    f = fig("Wine: 2 components keep 55%, 8 keep 90%, 10 keep 95%", "explained_variance_ratio_ for 13 standardised wine columns (bars) and its running total (line)", 26)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    a.bar(ks, [v * 100 for v in L["ratio"]], color=S.NAVY_T, width=0.6, label="each component")
    a.plot(ks, [v * 100 for v in L["cum"]], "-o", color=S.NAVY, lw=3, ms=9, label="running total")
    for k in (2, L["k90"], L["k95"]): a.text(k, L["cum"][k - 1] * 100 + 3, f"{L['cum'][k - 1] * 100:.1f}%", ha="center", fontsize=16, fontweight="bold", color=S.NAVY)
    for y, t in ((90, "90%"), (95, "95%")): a.axhline(y, color=S.RED, ls="--", lw=1.5); a.text(13.4, y, t, color=S.RED, fontsize=15, va="center")
    for k, v in zip(ks[:3], L["ratio"][:3]): a.text(k, v * 100 + 1.5, f"{v * 100:.1f}", ha="center", fontsize=15, color=S.NAVY)
    a.set_xticks(ks); a.set_xlabel("principal component"); a.set_ylabel("spread kept (%)"); a.set_ylim(0, 108); a.set_xlim(0.4, 14.3); a.legend(frameon=False, fontsize=15, loc="center right")
    save(f, "3-26-scree.png")

    Xw, yw = load_wine(return_X_y=True); Zw = PCA(2).fit_transform(StandardScaler().fit_transform(Xw))
    f = fig("13 numbers squeezed to 2: the three wine types still sit apart", "PCA to 2-D on standardised wine data; colours = the wine's real class, added only after PCA (PCA never saw them)", 26)
    a = f.add_axes((0.08, 0.17, 0.62, 0.58))
    for c in range(3): a.scatter(Zw[yw == c, 0], Zw[yw == c, 1], s=60, color=TEAM[c], label=f"class {c} ({(yw == c).sum()} wines)")
    a.set_xlabel(f"PC1 ({L['ratio'][0] * 100:.1f}% of spread)"); a.set_ylabel(f"PC2 ({L['ratio'][1] * 100:.1f}% of spread)"); a.legend(fontsize=15, frameon=False)
    f.text(0.73, 0.62, "Each dot = one wine,", fontsize=19, color=S.NAVY); f.text(0.73, 0.56, "now only 2 numbers.", fontsize=19, color=S.NAVY)
    f.text(0.73, 0.44, f"Kept: {L['cum'][1] * 100:.1f}%", fontsize=22, color=S.NAVY, fontweight="bold")
    f.text(0.73, 0.32, "Good for a picture;", fontsize=18, color=S.NAVY); f.text(0.73, 0.26, "too little for a model?", fontsize=18, color=S.NAVY)
    save(f, "3-26-wine-2d.png")

    f = fig("Keep more components, lose less: the error falls to 0 at 13", "reconstruction error = mean of (original − rebuilt)² on standardised wine data; equals the share of spread dropped", 26)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    kk = list(range(0, 14)); a.plot(kk, L["rec"], "-o", color=S.NAVY, lw=3, ms=9)
    for k in (0, 2, 8, 13): a.text(k, L["rec"][k] + 0.04, f"{L['rec'][k]:.3f}", ha="center", fontsize=16, fontweight="bold", color=S.NAVY)
    a.set_xticks(kk); a.set_xlabel("components kept (k)"); a.set_ylabel("reconstruction error"); a.set_ylim(-0.02, 1.12)
    save(f, "3-26-reconstruction.png")

    Xd, yd = load_digits(return_X_y=True)
    f = fig("A handwritten 3 rebuilt from 2, 5, 10, 20 and 40 numbers", f"digits data (1,797 images of 8 × 8 = 64 pixels): PCA keeps k numbers, inverse_transform rebuilds the 64 pixels", 26)
    idx = int(np.where(yd == 3)[0][0]); ks_ = L["dig_k"]
    for j, k in enumerate(ks_ + [64]):
        p = PCA(k).fit(Xd) if k < 64 else None
        img = (p.inverse_transform(p.transform(Xd[[idx]])) if p else Xd[[idx]]).reshape(8, 8)
        if p: assert abs(np.cumsum(PCA().fit(Xd).explained_variance_ratio_)[k - 1] - L["dig_cum"][str(k)]) < 1e-3
        a = f.add_axes((0.04 + j * 0.155, 0.30, 0.14, 0.40)); a.imshow(img, cmap="gray_r", vmin=0, vmax=16); a.set_xticks([]); a.set_yticks([])
        a.set_title("original (64)" if k == 64 else f"k = {k}", fontsize=19, color=S.NAVY)
        f.text(0.04 + j * 0.155 + 0.07, 0.22, "100%" if k == 64 else f"{L['dig_cum'][str(k)] * 100:.1f}%", ha="center", fontsize=20, fontweight="bold", color=S.NAVY)
    f.text(0.04, 0.12, "% = share of the spread of all 1,797 digits kept by k components", fontsize=17, color=S.GREY)
    save(f, "3-26-digits.png")

# ===================== L27 bagging =====================
if want(27):
    L = N["L27"]
    f = fig("Bootstrap: draw 6 rows from 6, putting each back after the draw", "bootstrap sample (sampling with replacement); rows never drawn are out-of-bag (OOB) and act as a free test set", 27)
    for i in range(6):
        box(f, 0.05 + i * 0.075, 0.55, 0.06, 0.11, str(i + 1), fc=S.NAVY if (i + 1) in L["boot"] else S.LIGHT, tc="white" if (i + 1) in L["boot"] else S.NAVY, fs=26)
    f.text(0.05, 0.70, "the training rows", fontsize=19, color=S.NAVY, fontweight="bold")
    arrow(f, 0.52, 0.605, 0.58, 0.605)
    for i, v in enumerate(L["boot"]): box(f, 0.60 + i * 0.062, 0.55, 0.05, 0.11, str(v), fc=S.NAVY_M, fs=26)
    f.text(0.60, 0.70, "one bag (6 draws, seed 3)", fontsize=19, color=S.NAVY, fontweight="bold")
    f.text(0.05, 0.40, f"Row 2 drawn 3 times, rows 1 and 5 twice.  Never drawn: rows {', '.join(map(str, L['oob']))} → out-of-bag (grey).", fontsize=19, color=S.NAVY)
    f.text(0.05, 0.30, f"Chance a row is never drawn = (1 − 1/n)ⁿ:  n = 6 → {L['left']['6']:.3f},  n = 1000 → {L['left']['1000']:.3f}", fontsize=18, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.05, 0.20, "So each tree leaves out about 37% of the rows: one in three.", fontsize=20, color=S.NAVY, fontweight="bold")
    save(f, "3-27-bootstrap.png")

    f = fig("More trees, fewer mistakes: the error settles after about 50 trees", f"bagged decision trees on breast cancer data ({L['n_train']} train, {L['n_test']} test patients); OOB error uses only the left-out rows", 27)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    x = range(len(L["ntrees"]))
    a.plot(x, [v * 100 for v in L["test_err"]], "-o", color=S.NAVY, lw=3, ms=10, label="test error")
    oo = [(i, v * 100) for i, v in enumerate(L["oob_err"]) if v is not None]
    a.plot([i for i, _ in oo], [v for _, v in oo], "--s", color=S.NAVY_M, lw=2.5, ms=9, label="OOB error (no test set needed)")
    a.axhline(L["tree_err"] * 100, color=S.RED, ls=":", lw=2.5); a.text(7, L["tree_err"] * 100 + 0.25, f"one tree alone: {L['tree_err'] * 100:.1f}%", color=S.RED, fontsize=16, ha="right")
    for i, v in enumerate(L["test_err"]): a.text(i, v * 100 - 0.6, f"{v * 100:.1f}", ha="center", fontsize=14, color=S.NAVY)
    a.set_xticks(list(x)); a.set_xticklabels([str(n) for n in L["ntrees"]]); a.set_xlabel("number of trees in the bag"); a.set_ylabel("error (%)"); a.set_ylim(2, 11)
    a.legend(frameon=False, fontsize=15, loc="lower left")
    save(f, "3-27-error-vs-trees.png")

    f = fig("Averaging calms the wobble: 25 trees wobble about 25 times less", "variance of a patient's predicted chance of 'benign' over 30 re-runs, averaged over all 171 test patients", 27)
    a = f.add_axes((0.08, 0.15, 0.45, 0.58))
    vals = [L["var_single"], L["var_bag"]]
    a.bar([0, 1], vals, color=[S.RED, S.NAVY], width=0.55)
    for i, v in enumerate(vals): a.text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=22, fontweight="bold", color=[S.RED, S.NAVY][i])
    a.set_xticks([0, 1]); a.set_xticklabels(["one tree", "bag of 25 trees"], fontsize=17); a.set_ylabel("variance of the prediction"); a.set_ylim(0, 0.045)
    f.text(0.58, 0.66, "Rule (if trees were independent):", fontsize=20, color=S.NAVY, fontweight="bold")
    f.text(0.58, 0.57, "Var(average) = σ² ÷ N", fontsize=24, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.58, 0.47, f"σ² = {L['sig2']}, N = {L['N']} → {L['var_avg']:.4f}", fontsize=20, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.58, 0.34, f"Real: {L['var_single']:.4f} → {L['var_bag']:.4f}", fontsize=21, color=S.NAVY, fontweight="bold")
    f.text(0.58, 0.27, f"about {L['var_single'] / L['var_bag']:.0f} times smaller", fontsize=20, color=S.NAVY)
    save(f, "3-27-variance.png")

# ===================== L28 random forest =====================
if want(28):
    L = N["L28"]
    f = fig("Bagged trees all start the same way; forest trees do not", "first split (root) of 100 trees on breast cancer data: bagging looks at all 30 columns; a random forest at a random 5 per split", 28)
    for j, (key, ttl) in enumerate([("root_bag", "bagging (all 30 columns)"), ("root_rf", f"random forest (√30 ≈ {L['sqrt_p']:.2f} → {L['m']} columns)")]):
        a = f.add_axes((0.25, 0.50 - j * 0.30, 0.62, 0.19))
        names = [n for n, _ in L[key]][::-1]; vals = [v for _, v in L[key]][::-1]
        a.barh(range(3), vals, color=S.RED if j == 0 else S.NAVY); a.set_yticks(range(3)); a.set_yticklabels(names, fontsize=16)
        for i, v in enumerate(vals): a.text(v + 1, i, f"{v} trees", va="center", fontsize=16, color=S.NAVY, fontweight="bold")
        a.set_xlim(0, 62); a.set_title(ttl + ": top 3 root columns", fontsize=17, color=S.NAVY, loc="left")
    f.text(0.03, 0.075, f"Same root in half the bag → trees agree, so averaging helps less.", fontsize=18, color=S.NAVY, fontweight="bold")
    save(f, "3-28-root-split.png")

    f = fig("Which measurements matter? The forest's answer: the 'worst' sizes", "feature_importances_ (mean drop in Gini impurity), random forest of 300 trees on breast cancer data, top 10 of 30", 28)
    a = f.add_axes((0.30, 0.17, 0.64, 0.59))
    top = L["top"][::-1]
    a.barh(range(10), [v for _, v in top], color=[S.NAVY if i >= 7 else S.NAVY_T for i in range(10)])
    a.set_yticks(range(10)); a.set_yticklabels([n for n, _ in top], fontsize=16)
    for i, (_, v) in enumerate(top): a.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=15, color=S.NAVY)
    a.set_xlabel("importance (all 30 add up to 1)")
    save(f, "3-28-importance.png")

    f = fig("Tuning a forest: the score barely moves, so the defaults are a safe start", "OOB accuracy on breast cancer data (398 training patients) while changing one setting at a time", 28)
    a = f.add_axes((0.07, 0.15, 0.40, 0.56)); x = range(len(L["mf"]))
    a.plot(x, [v * 100 for v in L["oob_mf"]], "-o", color=S.NAVY, lw=3, ms=10); a.set_xticks(list(x)); a.set_xticklabels([str(m) for m in L["mf"]])
    a.set_xlabel("max_features (columns tried per split)"); a.set_ylabel("OOB accuracy (%)"); a.set_ylim(93, 98.5)
    a.axvline(L["mf"].index(5), color=S.RED, ls="--"); a.text(L["mf"].index(5) + 0.1, 98.0, "√30 ≈ 5", color=S.RED, fontsize=16)
    b = f.add_axes((0.56, 0.15, 0.40, 0.56)); x = range(len(L["ne"]))
    b.plot(x, [v * 100 for v in L["oob_ne"]], "-o", color=S.NAVY, lw=3, ms=10); b.set_xticks(list(x)); b.set_xticklabels([str(m) for m in L["ne"]])
    b.set_xlabel("n_estimators (number of trees)"); b.set_ylabel("OOB accuracy (%)"); b.set_ylim(93, 98.5)
    for i, v in enumerate(L["oob_ne"]): b.text(i, v * 100 + 0.2, f"{v * 100:.1f}", ha="center", fontsize=14, color=S.NAVY)
    save(f, "3-28-tuning.png")

    f = fig("A forest cannot go past what it has seen: CO₂ keeps rising, the forest stops", "random forest regression on monthly Mauna Loa CO₂ (trained 1958–1989); after 1990 it repeats its last known level", 28)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    t = np.array(L["co2_t"]); a.plot(t, L["co2"], color=S.NAVY_T, lw=2, label="real CO₂ (ppm)")
    a.plot(t[t < 1990], np.array(L["co2_pred"])[t < 1990], color=S.NAVY, lw=2, label="forest, training years")
    a.plot(t[t >= 1990], np.array(L["co2_pred"])[t >= 1990], color=S.RED, lw=3, label="forest, new years")
    a.axvline(1990, color=S.GREY, ls="--"); a.text(1990.5, 318, "training ends", fontsize=16, color=S.GREY)
    a.set_xlabel("year"); a.set_ylabel("CO₂ (ppm)"); a.legend(frameon=False, fontsize=15, loc="upper left")
    a.text(2001.5, L["co2_true_2001"] + 3, f"real 2001: {L['co2_true_2001']}", fontsize=16, color=S.NAVY, ha="right")
    a.text(2001.5, L["co2_pred_2001"] - 6, f"forest 2001: {L['co2_pred_2001']}", fontsize=16, color=S.RED, ha="right", fontweight="bold")
    save(f, "3-28-co2-failure.png")

# ===================== L29 boosting =====================
if want(29):
    L = N["L29"]
    f = fig("AdaBoost: the 3 mistakes get heavier, the 7 right answers lighter", f"10 rows, start weight 0.1 each; first stump error ε = 0.3 → α = {L['alpha']:.3f}; weights × e^±α, then divided by Z = {L['Zs']:.4f}", 29)
    a = f.add_axes((0.08, 0.21, 0.86, 0.52))
    wrong = [2, 5, 8]
    a.bar(np.arange(10) - 0.2, [0.1] * 10, width=0.38, color=S.NAVY_T, label="before (0.1 each)")
    a.bar(np.arange(10) + 0.2, [L["nw_wrong"] if i in wrong else L["nw_right"] for i in range(10)], width=0.38,
          color=[S.RED if i in wrong else S.NAVY for i in range(10)], label="after")
    for i in range(10):
        v = L["nw_wrong"] if i in wrong else L["nw_right"]; a.text(i + 0.2, v + 0.004, f"{v:.3f}", ha="center", fontsize=13, color=S.NAVY)
    a.set_xticks(range(10)); a.set_xticklabels([f"row {i + 1}" + ("\n✗" if i in wrong else "\n✓") for i in range(10)], fontsize=14)
    a.set_ylabel("weight"); a.set_ylim(0, 0.215); a.legend(frameon=False, fontsize=15, loc="upper left")
    f.text(0.08, 0.07, f"red = rows the stump got wrong (example rows).  Mistakes now hold 3 × {L['nw_wrong']:.4f} = 0.5 of the weight.", fontsize=16, color=S.NAVY)
    save(f, "3-29-adaboost-weights.png")

    f = fig("A stump's vote α grows fast as its error ε falls", "α = ½ ln((1 − ε) ÷ ε);  ε = 0.5 is a coin toss and gets no vote", 29)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58))
    e = np.linspace(0.05, 0.5, 200); a.plot(e, 0.5 * np.log((1 - e) / e), color=S.NAVY, lw=3)
    for k, v in L["alpha_tab"].items():
        a.scatter(float(k), v, s=150, color=S.RED if k == "0.3" else S.NAVY, zorder=4); a.text(float(k) + (-0.10 if k == "0.5" else 0.008), v + (-0.2 if k == "0.5" else 0.06), f"ε={k}: α={v:.3f}", fontsize=16, color=S.RED if k == "0.3" else S.NAVY, fontweight="bold")
    a.set_xlabel("weighted error ε of the stump"); a.set_ylabel("vote α"); a.set_ylim(-0.3, 1.6)
    save(f, "3-29-alpha.png")

    f = fig("Gradient boosting: each small tree fixes what the last ones missed", "diabetes data (442 patients): disease progression vs BMI (body-mass index, scaled); depth-1 trees, learning rate 0.3", 29)
    a = f.add_axes((0.08, 0.17, 0.62, 0.58))
    a.scatter(L["bmi"], L["prog"], s=18, color=S.NAVY_T, label="patients")
    for k, c in zip(["1", "3", "10", "100"], [S.NAVY_T, S.NAVY_M, S.NAVY, S.RED]):
        a.plot(L["grid"], L["st_pred"][k], color=c, lw=3, label=f"after {k} tree{'s' if k != '1' else ''}")
    a.set_xlabel("BMI (scaled)"); a.set_ylabel("progression after 1 year"); a.legend(frameon=False, fontsize=14, loc="upper left")
    f.text(0.73, 0.66, "training MSE", fontsize=20, color=S.NAVY, fontweight="bold")
    for i, (k, m) in enumerate(zip(L["stages"], L["st_mse"])): f.text(0.73, 0.58 - i * 0.07, f"{k:>3} tree{"s" if k > 1 else " "}: {m:,.0f}", fontsize=19, color=S.NAVY, family="DejaVu Sans Mono")
    f.text(0.73, 0.24, "MSE = mean squared error", fontsize=15, color=S.GREY)
    save(f, "3-29-gb-stages.png")

    f = fig("Boosting chases noise: with 20% wrong labels, more rounds hurt", f"gradient boosting on breast cancer data with {L['flip_share'] * 100:.0f}% of training labels flipped on purpose; test labels are clean", 29)
    a = f.add_axes((0.08, 0.17, 0.86, 0.58)); x = range(len(L["noise_stages"]))
    a.plot(x, [v * 100 for v in L["noise_tr"]], "--o", color=S.NAVY_M, lw=2.5, ms=8, label="training error (noisy labels)")
    a.plot(x, [v * 100 for v in L["noise_te"]], "-o", color=S.NAVY, lw=3, ms=10, label="test error")
    a.axhline(L["rf_noisy"] * 100, color=S.NAVY_T, lw=2.5, ls=":"); a.text(10, L["rf_noisy"] * 100 - 2.2, f"random forest, same noisy data: {L['rf_noisy'] * 100:.1f}%", ha="right", fontsize=15, color=S.NAVY)
    bi = L["noise_stages"].index(L["noise_best"][0])
    a.annotate(f"best: {L['noise_best'][1] * 100:.1f}% at {L['noise_best'][0]} trees", (bi, L["noise_best"][1] * 100), (bi + 0.6, 30), fontsize=16, color=S.NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S.NAVY))
    a.annotate(f"{L['noise_last'] * 100:.1f}% at 500", (10, L["noise_last"] * 100), (8.3, 23), fontsize=16, color=S.RED, fontweight="bold", arrowprops=dict(arrowstyle="->", color=S.RED))
    a.set_xticks(list(x)); a.set_xticklabels([str(n) for n in L["noise_stages"]]); a.set_xlabel("boosting rounds (trees)"); a.set_ylabel("error (%)"); a.set_ylim(-2, 46)
    a.legend(frameon=False, fontsize=15, loc="upper right")
    save(f, "3-29-noise.png")

    f = fig("Bagging votes side by side; boosting works in a queue", "bagging: independent trees on bootstrap samples, then average  ·  boosting: each new tree studies the last one's mistakes", 29)
    f.text(0.05, 0.72, "Bagging / random forest", fontsize=22, color=S.NAVY, fontweight="bold")
    box(f, 0.05, 0.50, 0.12, 0.12, "data", fs=20)
    for i in range(3):
        arrow(f, 0.18, 0.56, 0.27, 0.66 - i * 0.10, lw=2.5); box(f, 0.28, 0.62 - i * 0.10, 0.12, 0.08, f"tree {i + 1}", fc=S.NAVY_M, fs=18)
        arrow(f, 0.41, 0.66 - i * 0.10, 0.48, 0.56, lw=2.5)
    box(f, 0.49, 0.50, 0.13, 0.12, "average /\nvote", fs=18)
    f.text(0.66, 0.58, "fights variance (wobble)\ntrees grow at the same time", fontsize=18, color=S.NAVY, va="center", linespacing=1.5)
    f.text(0.05, 0.36, "Boosting", fontsize=22, color=S.NAVY, fontweight="bold")
    for i in range(4):
        box(f, 0.05 + i * 0.15, 0.17, 0.11, 0.11, ["data", "tree 1", "tree 2", "tree 3"][i], fc=S.NAVY if i == 0 else S.NAVY_M, fs=18)
        if i < 3: arrow(f, 0.165 + i * 0.15, 0.225, 0.195 + i * 0.15, 0.225, col=S.RED, lw=2.5)
    f.text(0.15, 0.30, "mistakes →", fontsize=15, color=S.RED)
    f.text(0.66, 0.225, "fights bias (too simple)\none tree after another", fontsize=18, color=S.NAVY, va="center", linespacing=1.5)
    save(f, "3-29-bag-vs-boost.png")
