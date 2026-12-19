"""make_tree_animation_a.py — Lecture 13 animation: ID3 grows a decision tree on the 14-day play-tennis table.

One example all the way through: Mitchell (1997) Table 3.2 (a 14-row teaching example, not real weather records).
Steps: the table, entropy of the root, information gain of Outlook, gain of every feature, split on the best,
the Sunny branch, its pure leaves, the Rain branch, the finished tree, a new day; then a 5-second recap.
Colours: navy = Yes, grey = No, red = the current step only. Every number comes from numbers_a.json
(make_numbers_a.py) and is re-checked here. Follows his SOP for teaching animations (19 Dec 2026).

Usage: python3 make_tree_animation_a.py numbers | check | contact | cover | storyboard | video
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from anim_base_a import S, plt, Anim, panel, L, ease, seg, OUT, MONO
from matplotlib.patches import FancyBboxPatch

N = json.load(open(os.path.join(HERE, "numbers_a.json")))
T = N["L13"]; TAB = T["table"]; COLS = T["cols"]; TREE = T["tree"]

# ---------- recompute and check ----------
def H(rows):
    if not rows: return 0.0
    p = sum(r[5] == "Yes" for r in rows) / len(rows)
    return abs(float(-sum(q * np.log2(q) for q in (p, 1 - p) if q > 0)))
def parts(rows, f):
    j = COLS.index(f); order = []
    for r in TAB:
        if r[j] not in order: order.append(r[j])
    return [(v, [r for r in rows if r[j] == v]) for v in order if any(r[j] == v for r in rows)]
def gain(rows, f):
    rest = sum(len(g) / len(rows) * H(g) for _, g in parts(rows, f)); return H(rows) - rest, rest
def yn(rows): return sum(r[5] == "Yes" for r in rows), sum(r[5] == "No" for r in rows)
FE = ["Outlook", "Temperature", "Humidity", "Wind"]
H0 = H(TAB); IG = {f: gain(TAB, f)[0] for f in FE}; REST_O = gain(TAB, "Outlook")[1]
assert round(H0, 3) == T["root"]["H"] == 0.94 and {f: round(v, 3) for f, v in IG.items()} == T["root_igs"]
SUN = [r for r in TAB if r[1] == "Sunny"]; RAIN = [r for r in TAB if r[1] == "Rain"]
IGS = {f: gain(SUN, f)[0] for f in FE[1:]}; IGR = {f: gain(RAIN, f)[0] for f in FE[1:]}
assert {f: round(v, 3) for f, v in IGS.items()} == T["sun_igs"] and {f: round(v, 3) for f, v in IGR.items()} == T["rain_igs"]
assert TREE["feature"] == "Outlook" and TREE["kids"]["Sunny"]["feature"] == "Humidity" and TREE["kids"]["Rain"]["feature"] == "Wind"
P9, P5 = 9 / 14, 5 / 14
assert [r[0] for r in SUN] == ["D1", "D2", "D8", "D9", "D11"] and [r[0] for r in RAIN] == ["D4", "D5", "D6", "D10", "D14"]
NEW = T["new_day"]

# ---------- drawing helpers ----------
SHORT = {"Temperature": "Temp."}
def table(fig, rows_on=None, col_on=None, x0=0.04, y0=0.715, dy=0.041, fs=15, rows=TAB, cols=range(6)):
    widths = {0: 0.05, 1: 0.095, 2: 0.07, 3: 0.09, 4: 0.075, 5: 0.06}
    xs = {}; x = x0
    for j in cols: xs[j] = x; x += widths[j]
    for j in cols:
        fig.text(xs[j], y0, SHORT.get(COLS[j], COLS[j]), fontsize=fs, fontweight="bold", color=S.RED if j == col_on else S.NAVY)
    for i, r in enumerate(rows):
        on = rows_on is None or r[0] in rows_on; yy = y0 - (i + 1) * dy
        for j in cols:
            v = r[j]; c = (S.NAVY if v == "Yes" else S.GREY) if j == 5 else (S.RED if j == col_on else S.NAVY)
            fig.text(xs[j], yy, v, fontsize=fs, color=c if on else "#D1D5DB", fontweight="bold" if j in (5, col_on) else "normal")

def node(fig, x, y, text, kind="q", w=0.11, h=0.07, fs=15, hot=False):
    fc = {"q": S.NAVY, "yes": S.NAVY_T, "no": S.LIGHT, "open": "white"}[kind]
    fig.patches.append(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.012", transform=fig.transFigure,
                                      facecolor=fc, edgecolor=S.RED if hot else (S.GREY if kind == "open" else "none"), lw=3.5 if hot else 1.5,
                                      linestyle="--" if kind == "open" else "-"))
    fig.text(x, y, text, ha="center", va="center", fontsize=fs, color="white" if kind == "q" else S.NAVY, fontweight="bold")

def edge(fig, x1, y1, x2, y2, lab, hot=False):
    fig.add_artist(plt.Line2D([x1, x2], [y1, y2], transform=fig.transFigure, color=S.RED if hot else S.GREY, lw=4 if hot else 2))
    fig.text((x1 + x2) / 2, (y1 + y2) / 2, lab, fontsize=13, color=S.RED if hot else S.NAVY, ha="center", va="center", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))

CX, TOP, SX = 0.29, 0.66, 0.08
def tree(fig, stage, hot=None, path=False):
    """stage: 1 root + branches, 2 + Sunny split, 3 + Sunny leaves, 4 + Rain split, 5 full tree."""
    xs = {"Sunny": CX - 2 * SX, "Overcast": CX, "Rain": CX + 2 * SX}; y1 = TOP - 0.22; y2 = TOP - 0.44
    node(fig, CX, TOP, "Outlook?", hot=hot == "root")
    for v, x in xs.items(): edge(fig, CX, TOP - 0.035, x, y1 + 0.035, v, hot=path and v == "Sunny")
    node(fig, xs["Overcast"], y1, "Yes (4/0)", "yes")
    node(fig, xs["Sunny"], y1, "Humidity?" if stage >= 2 else "2 / 3 ?", "q" if stage >= 2 else "open", hot=hot == "Sunny")
    node(fig, xs["Rain"], y1, "Wind?" if stage >= 4 else "3 / 2 ?", "q" if stage >= 4 else "open", hot=hot == "Rain")
    if stage >= 3:
        for v, x, leaf, k in [("High", CX - 2.8 * SX, "No (0/3)", "no"), ("Normal", CX - 1.2 * SX, "Yes (2/0)", "yes")]:
            edge(fig, xs["Sunny"], y1 - 0.035, x, y2 + 0.035, v, hot=path and v == "High")
            node(fig, x, y2, leaf, k, w=0.09, fs=14, hot=path and v == "High")
    if stage >= 5:
        for v, x, leaf, k in [("Strong", CX + 1.2 * SX, "No (0/2)", "no"), ("Weak", CX + 2.8 * SX, "Yes (3/0)", "yes")]:
            edge(fig, xs["Rain"], y1 - 0.035, x, y2 + 0.035, v); node(fig, x, y2, leaf, k, w=0.09, fs=14)
    fig.text(0.04, 0.12, "(Yes / No) = counts of training days in each box", fontsize=13, color=S.GREY)

def gain_bars(fig, ig, best, box=(0.15, 0.16, 0.34, 0.52), xmax=None, upto=None):
    a = fig.add_axes(box); order = sorted(ig, key=lambda k: -ig[k]); n = len(order) if upto is None else upto
    vals = [ig[k] if i < n else 0 for i, k in enumerate(order)]
    a.barh(range(len(order))[::-1], vals, color=[S.NAVY if k == best and n == len(order) else S.NAVY_T for k in order])
    for i, k in enumerate(order):
        if i < n: a.text(ig[k] + 0.01 * (xmax or 1), len(order) - 1 - i, f"{ig[k]:.3f}", va="center", fontsize=17, color=S.NAVY, fontweight="bold")
    a.tick_params(labelsize=12); a.set_xlim(0, xmax or 0.3)
    a.set_yticks(range(len(order))[::-1]); a.set_yticklabels(order, fontsize=16)
    a.set_xlabel("information gain (bits)", fontsize=14)

# ---------- scenes ----------
def sc_table(fig, p):
    n = int(np.clip(p * 1.6, 0, 1) * 14 + 0.999) if p > 0.03 else 0
    table(fig, rows_on=[r[0] for r in TAB[:n]])
    if p > 0.66:
        fig.text(0.56, 0.64, "9 Yes", fontsize=40, color=S.NAVY, fontweight="bold"); fig.text(0.56, 0.54, "5 No", fontsize=40, color=S.GREY, fontweight="bold")
        panel(fig, [L("4 questions we could ask:", 18, S.NAVY, True), L("Outlook, Temperature,", 17), L("Humidity, Wind", 17), L(""),
                    L("Which question first?", 19, S.RED, True)], x=0.56, y0=0.44)

def sc_root(fig, p):
    table(fig, col_on=5)
    rows = [L("How mixed is the Play column?", 18, S.NAVY, True), L(""),
            L(f"p₊ = 9/14 = {P9:.3f}   (Yes)", 16, S.NAVY, False, True), L(f"p₋ = 5/14 = {P5:.3f}   (No)", 16, S.NAVY, False, True)]
    if p > 0.35:
        rows += [L(""), L("H = −p₊·log₂p₊ − p₋·log₂p₋", 16, S.NAVY, False, True),
                 L(f"  = {-P9 * np.log2(P9):.4f} + {-P5 * np.log2(P5):.4f}", 16, S.NAVY, False, True)]
    panel(fig, rows, x=0.53, y0=0.72, dy=0.052)
    if p > 0.65:
        fig.text(0.53, 0.26, f"H(root) = {H0:.3f}", fontsize=26, color=S.NAVY, fontweight="bold", family=MONO)
        fig.text(0.53, 0.19, "0 = pure,  1 = half-half: quite mixed", fontsize=16, color=S.GREY)

def sc_outlook(fig, p):
    k = int(np.clip(p * 1.8, 0, 1) * 3 + 0.999) if p > 0.03 else 0
    grp = parts(TAB, "Outlook"); on = [r[0] for _, g in grp[:k] for r in g]
    table(fig, rows_on=on if k < 3 else None, col_on=1)
    rows = [L("Ask Outlook: three groups", 18, S.NAVY, True), L("")]
    for i, (v, g) in enumerate(grp[:k]):
        y_, n_ = yn(g); rows.append(L(f"{v:<9}{y_} Yes {n_} No  H = {H(g):.3f}", 15, S.RED if i == k - 1 and p < 0.6 else S.NAVY, True, True))
    panel(fig, rows, x=0.53, y0=0.72, dy=0.052)
    if p > 0.6:
        panel(fig, [L("after = 5/14·0.971 + 4/14·0 + 5/14·0.971", 14, S.NAVY, False, True),
                    L(f"      = {REST_O:.3f}", 15, S.NAVY, True, True), L(""),
                    L(f"IG = {H0:.3f} − {REST_O:.3f} = {IG['Outlook']:.3f}", 18, S.NAVY, True, True),
                    L("gain = drop in mixing (unrounded)", 13, S.GREY)], x=0.53, y0=0.43, dy=0.05)

def sc_all(fig, p):
    n = int(np.clip(p * 1.6, 0, 1) * 4 + 0.999) if p > 0.03 else 0
    gain_bars(fig, IG, "Outlook", upto=n)
    panel(fig, [L("Same sum for every question:", 18, S.NAVY, True), L("")] +
               [L(f"IG({f}) = {IG[f]:.3f}", 16, S.NAVY, True, True) for f in sorted(IG, key=lambda k: -IG[k])[:n]], x=0.56, y0=0.72)
    if p > 0.66:
        fig.text(0.56, 0.25, "Biggest gain: Outlook.", fontsize=21, color=S.NAVY, fontweight="bold")
        fig.text(0.56, 0.18, "It becomes the first question.", fontsize=18, color=S.NAVY)

def sc_split(fig, p):
    tree(fig, 1, hot="root" if p < 0.5 else None)
    panel(fig, [L("Root = Outlook", 19, S.NAVY, True), L(""),
                L("Sunny:    2 Yes, 3 No  → still mixed", 15, S.NAVY, False, True),
                L("Overcast: 4 Yes, 0 No  → pure!", 15, S.NAVY, True, True),
                L("Rain:     3 Yes, 2 No  → still mixed", 15, S.NAVY, False, True)], x=0.60, y0=0.72, dy=0.055)
    if p > 0.5:
        fig.text(0.60, 0.33, "A pure group becomes a leaf:", fontsize=17, color=S.NAVY, fontweight="bold")
        fig.text(0.60, 0.27, "Overcast → always Yes.", fontsize=17, color=S.NAVY)
        fig.text(0.60, 0.19, "Mixed groups: repeat ID3 inside.", fontsize=17, color=S.RED, fontweight="bold")

def sub_table(fig, rows, col_on):
    table(fig, rows=rows, cols=[0, 2, 3, 4, 5], col_on=col_on, x0=0.60, y0=0.72, dy=0.040, fs=14)

def sc_sunny(fig, p):
    tree(fig, 1, hot="Sunny"); sub_table(fig, SUN, 3 if p > 0.55 else None)
    rows = [L(f"Sunny days only: H = {H(SUN):.3f}", 16, S.NAVY, True), L("")]
    if p > 0.25: rows += [L(f"IG({f}) = {IGS[f]:.3f}", 16, S.RED if (f == "Humidity" and p > 0.55) else S.NAVY, True, True) for f in sorted(IGS, key=lambda k: -IGS[k])]
    panel(fig, rows, x=0.60, y0=0.45, dy=0.052)
    if p > 0.7: fig.text(0.60, 0.14, "Best inside Sunny: Humidity.", fontsize=17, color=S.NAVY, fontweight="bold")

def sc_sunleaves(fig, p):
    tree(fig, 3 if p > 0.25 else 2, hot="Sunny" if p < 0.25 else None)
    panel(fig, [L("Sunny + High humidity:", 17, S.NAVY, True), L("D1, D2, D8 → 0 Yes, 3 No: pure", 15, S.NAVY, False, True), L(""),
                L("Sunny + Normal humidity:", 17, S.NAVY, True), L("D9, D11 → 2 Yes, 0 No: pure", 15, S.NAVY, False, True)], x=0.60, y0=0.72)
    if p > 0.55: fig.text(0.60, 0.30, "Both groups pure → two leaves.", fontsize=18, color=S.NAVY, fontweight="bold")

def sc_rain(fig, p):
    tree(fig, 4 if p > 0.7 else 3, hot="Rain"); sub_table(fig, RAIN, 4 if p > 0.55 else None)
    rows = [L(f"Rain days only: H = {H(RAIN):.3f}", 16, S.NAVY, True), L("")]
    if p > 0.25: rows += [L(f"IG({f}) = {IGR[f]:.3f}", 16, S.RED if (f == "Wind" and p > 0.55) else S.NAVY, True, True) for f in sorted(IGR, key=lambda k: -IGR[k])]
    panel(fig, rows, x=0.60, y0=0.45, dy=0.052)
    if p > 0.7: fig.text(0.60, 0.14, "Best inside Rain: Wind.", fontsize=17, color=S.NAVY, fontweight="bold")

def sc_done(fig, p):
    tree(fig, 5)
    panel(fig, [L("Every leaf is pure: stop.", 20, S.NAVY, True), L(""),
                L("3 questions, 5 leaves, depth 2", 17, S.NAVY), L("Temperature was never needed.", 17, S.NAVY), L(""),
                L("All 14 training days are", 17), L("answered correctly.", 17)], x=0.60, y0=0.72)

def sc_new(fig, p):
    tree(fig, 5, path=p > 0.3)
    panel(fig, [L("A new day (D15):", 18, S.NAVY, True), L(f"Outlook {NEW['Outlook']}, Temp. {NEW['Temperature']},", 16),
                L(f"Humidity {NEW['Humidity']}, Wind {NEW['Wind']}", 16), L("")], x=0.60, y0=0.72)
    if p > 0.3:
        panel(fig, [L("Outlook?  Sunny", 17, S.RED, True, True), L("Humidity? High", 17, S.RED, True, True)], x=0.60, y0=0.49)
    if p > 0.6:
        fig.text(0.60, 0.27, f"Answer: {NEW['answer']}, don't play.", fontsize=22, color=S.NAVY, fontweight="bold")
        fig.text(0.60, 0.20, "Only 2 questions needed.", fontsize=17, color=S.NAVY)

CHAIN = [("table", "14 days"), ("mix", "H = 0.940"), ("gains", "4 features"), ("best", "Outlook"), ("split", "3 groups"),
         ("repeat", "Sunny, Rain"), ("pure", "stop"), ("predict", "new day")]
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
        fig.text(0.5, 0.25, "Ask the question that unmixes the labels most; repeat inside each group until pure.",
                 ha="center", fontsize=19, color=S.NAVY, fontweight="bold")

SCENES = [
    ("table", 8, "Table", "14 days of tennis: play or not?", "training data: 4 features, 1 label (Play)  ·  Mitchell (1997), Table 3.2, a teaching example"),
    ("root", 8, "Mixing", "How mixed are the answers at the start?", "entropy H of the root: 9 Yes, 5 No"),
    ("outlook", 9, "Gain", "Ask Outlook: how much less mixed are the groups?", "information gain IG = H(before) − weighted H(after)"),
    ("all", 8, "Compare", "Do the same for every question", "IG of Outlook, Humidity, Wind, Temperature at the root"),
    ("split", 7, "Split", "The best question becomes the root", "root node = feature with the highest IG;  pure group → leaf"),
    ("sunny", 9, "Sunny", "Repeat inside the Sunny group", "recursion: ID3 on the 5 Sunny days, features left: Temp., Humidity, Wind"),
    ("sunleaves", 7, "Leaves", "Humidity makes both Sunny groups pure", "leaf node: every day in it has the same label"),
    ("rain", 9, "Rain", "Repeat inside the Rain group", "recursion: ID3 on the 5 Rain days"),
    ("done", 7, "Done", "Every leaf is pure: the tree is finished", "stopping rule: all leaves pure (or no features left)"),
    ("new", 8, "Predict", "A new day walks down the tree", "prediction: follow the answers from the root to a leaf"),
    ("summary", 5, "", "Measure mixing, pick the biggest gain, split, repeat", "table → mixing → gains → best → split → repeat → pure → predict"),
]
DRAW = {"table": sc_table, "root": sc_root, "outlook": sc_outlook, "all": sc_all, "split": sc_split, "sunny": sc_sunny,
        "sunleaves": sc_sunleaves, "rain": sc_rain, "done": sc_done, "new": sc_new, "summary": sc_summary}
A = Anim(SCENES, DRAW, "Machine Learning (PEC-CS701E) · Unit 2 · Lecture 13 · SKF", "2-13-decision-tree")

def numbers():
    Lx = ["2-13 decision tree (ID3) animation: numbers on screen (recomputed by make_tree_animation_a.py numbers)", "",
          "Data: play-tennis table, Mitchell (1997) Table 3.2, 14 rows (a teaching example):"]
    Lx += ["  " + " ".join(f"{v:<9}" for v in r) for r in TAB]
    Lx += ["", f"Root: 9 Yes, 5 No;  p+ = {P9:.3f}, p- = {P5:.3f};  H = {-P9 * np.log2(P9):.4f} + {-P5 * np.log2(P5):.4f} = {H0:.4f}"]
    for v, g in parts(TAB, "Outlook"): Lx.append(f"  Outlook = {v}: {yn(g)[0]} Yes, {yn(g)[1]} No, H = {H(g):.3f}")
    Lx += [f"  weighted H after Outlook = {REST_O:.3f};  IG(Outlook) = {IG['Outlook']:.3f}",
           "IG at the root: " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(IG.items(), key=lambda kv: -kv[1])),
           f"Sunny days {[r[0] for r in SUN]}: H = {H(SUN):.3f}; IG " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(IGS.items(), key=lambda kv: -kv[1])),
           f"Rain days {[r[0] for r in RAIN]}: H = {H(RAIN):.3f}; IG " + ", ".join(f"{f} {v:.3f}" for f, v in sorted(IGR.items(), key=lambda kv: -kv[1])),
           "Final tree: Outlook? Sunny -> Humidity? (High -> No 0/3, Normal -> Yes 2/0); Overcast -> Yes 4/0; Rain -> Wind? (Strong -> No 0/2, Weak -> Yes 3/0)",
           f"New day {NEW}: Sunny -> High -> {NEW['answer']}", f"Length {A.TOTAL} s, {len(A.STEPS)} steps + 5 s recap"]
    out = os.path.join(OUT, "2-13-decision-tree-animation-numbers.txt"); open(out, "w").write("\n".join(Lx) + "\n"); print("\n".join(Lx))

if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "contact", ["root", "outlook", "all", "sunny", "done", "new"], numbers)
