"""nn_draw.py: draws the one 2-2-1 rain network (nn_numbers.py) for the Lecture 36 figure and both animations.
Same positions, same names, same symbols everywhere: inputs x1, x2; hidden h1, h2; output y_hat; weights w1-w4, v1, v2;
biases b1, b2, c."""
import numpy as np
import skf_style as S
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
import nn_numbers as NN

POS = {"x1": (1.1, 4.6), "x2": (1.1, 1.6), "h1": (4.6, 4.6), "h2": (4.6, 1.6), "o": (8.0, 3.1)}
EDGES = {"w1": ("x1", "h1"), "w2": ("x2", "h1"), "w3": ("x1", "h2"), "w4": ("x2", "h2"), "v1": ("h1", "o"), "v2": ("h2", "o")}
# where each weight's label sits: (fraction along the edge, dy offset)
LAB = {"w1": (0.5, 0.32), "w4": (0.5, -0.42), "w2": (0.27, 0.05), "w3": (0.27, -0.05), "v1": (0.5, 0.38), "v2": (0.5, -0.45)}
BIAS = {"h1": "b1", "h2": "b2", "o": "c"}
SYM = {"w1": "w₁", "w2": "w₂", "w3": "w₃", "w4": "w₄", "v1": "v₁", "v2": "v₂", "b1": "b₁", "b2": "b₂", "c": "c"}
R_ = 0.62


def f4(v): return f"{v:.4f}".replace("-", "−")
def f2(v): return (f"{v:.2f}" if abs(v - round(v, 2)) < 1e-9 else f"{v:.4f}".rstrip("0")).replace("-", "−")
def wtxt(v): return (f"{v:g}" if abs(v - round(v, 1)) < 1e-9 else f"{v:.4f}").replace("-", "−")


def default_node_text(p=NN.W0, f=NN.F1):
    return {"x1": f2(NN.X[0]), "x2": f2(NN.X[1]), "h1": "h₁", "h2": "h₂", "o": "ŷ"}


def draw_net(fig, rect, p=None, node_text=None, node_sub=None, edge_text=None, hot=(), dim=(), back=(), show_bias=True,
             label_inputs=True, fs=16):
    """rect = axes rectangle in figure fraction. hot: names (nodes, edges, biases) drawn red. dim: edges drawn faint.
    back: edges that get a red backward arrow (error flowing back). Returns the axes (data box 0..10 x 0..6.2)."""
    p = p or NN.W0
    a = fig.add_axes(rect); a.set_xlim(-0.3, 10.2); a.set_ylim(0, 6.2); a.axis("off")
    nt = default_node_text(); nt.update(node_text or {})
    et = {k: f"{SYM[k]} = {wtxt(p[k])}" for k in EDGES}
    et.update(edge_text or {})
    for k, (u, v) in EDGES.items():
        (x0, y0), (x1, y1) = POS[u], POS[v]
        col = S.RED if k in hot else S.NAVY
        a.plot([x0, x1], [y0, y1], color=col, lw=4 if k in hot else 2.2, alpha=0.18 if k in dim else 1, zorder=1)
        if k in back:
            off = -0.24 if LAB[k][1] > 0.1 else 0.24          # the arrow sits on the other side of the line from its label
            a.add_patch(FancyArrowPatch((x0 + (x1 - x0) * 0.78, y0 + (y1 - y0) * 0.78 + off), (x0 + (x1 - x0) * 0.45, y0 + (y1 - y0) * 0.45 + off),
                                        arrowstyle="-|>", mutation_scale=28, color=S.RED, lw=3, zorder=2))
        t, dy = LAB[k]
        if et.get(k):
            a.text(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t + dy, et[k], ha="center", va="center", fontsize=fs,
                   color=S.RED if k in hot else S.NAVY, fontweight="bold", alpha=0.35 if k in dim else 1, zorder=5,
                   bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9))
    for n, (x, y) in POS.items():
        inp = n.startswith("x")
        col = S.RED if n in hot else (S.NAVY if inp or n == "o" else S.NAVY_M)
        a.add_patch(Circle((x, y), R_, facecolor=col, edgecolor="white", lw=2, zorder=3))
        a.text(x, y, nt[n], ha="center", va="center", fontsize=fs + 3 if len(nt[n]) <= 4 else fs + 1, color="white", fontweight="bold", zorder=4)
        if label_inputs and inp:
            a.text(x, y + 0.95, "x₁ cloud cover" if n == "x1" else "", ha="center", fontsize=fs - 1, color=S.NAVY)
            if n == "x2": a.text(x, y - 1.05, "x₂ humidity", ha="center", fontsize=fs - 1, color=S.NAVY)
        if show_bias and n in BIAS:
            bk = BIAS[n]
            txt = f"{SYM[bk]} = {wtxt(p[bk])}"
            if edge_text and bk in edge_text: txt = edge_text[bk]
            xx, yy, ha = {"h1": (x - 0.1, y + 1.0, "right"), "h2": (x - 0.1, y - 1.0, "right"), "o": (x + 0.6, y - 1.25, "center")}[n]
            a.text(xx, yy, txt, ha=ha, va="center", fontsize=fs - 1, color=S.RED if bk in hot else S.NAVY,
                   fontweight="bold" if bk in hot else "normal", zorder=5)
        if node_sub and n in node_sub:
            sx, sy, sha = (x + 0.6, y + 1.2, "center") if n == "o" else (x + 0.75, y + (0.55 if n == "h1" else -0.6), "left")
            a.text(sx, sy, node_sub[n], ha=sha, va="center", fontsize=fs - 1,
                   color=S.RED if n in hot else S.NAVY, fontweight="bold", zorder=5,
                   bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
    return a


def full_values():
    F = NN.F1
    return dict(node_text={"h1": f2(F["h1"]), "h2": f2(F["h2"]), "o": f2(F["yh"])},
                node_sub={"h1": f"z₁ = {f4(F['z1'])}", "h2": f"z₂ = {f4(F['z2'])}", "o": f"z = {f4(F['zo'])}"})
