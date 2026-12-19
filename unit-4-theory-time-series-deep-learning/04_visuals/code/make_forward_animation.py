"""make_forward_animation.py: Lecture 36 animation 1 of 2, the forward pass of the 2-2-1 rain network.

One example all the way (nn_numbers.py): x1 = cloud cover 0.8, x2 = humidity 0.6, target y = 1 (it rained);
weights w1 0.5, w2 -0.3, w3 0.2, w4 0.4, b1 0.1, b2 -0.1, v1 0.7, v2 -0.5, c 0.2; sigmoid neurons; L = 1/2 (y - y_hat)^2.
Steps: inputs, weights, sum h1, squash h1, hidden 2, sum out, output, loss, then a 5-6 s recap.
Usage: python3 make_forward_animation.py numbers | check | storyboard | contact | video
Follows the lecturer's SOP for teaching animations (19 Dec 2026), with his ML rule (one per critical algorithm)."""
import os, sys
import numpy as np
from anim_base import Anim, S, L, panel, reveal, ease, MONO, OUT
import nn_numbers as NN
import nn_draw as D

F, P, X = NN.F1, NN.W0, NN.X
r4 = lambda v: round(float(v), 4)
# ---------- the hand-worked numbers shown on screen, asserted ----------
assert (r4(P["w1"] * X[0]), r4(P["w2"] * X[1])) == (0.4, -0.18) and r4(F["z1"]) == 0.32
assert (r4(P["w3"] * X[0]), r4(P["w4"] * X[1])) == (0.16, 0.24) and r4(F["z2"]) == 0.3
assert r4(np.exp(-0.32)) == 0.7261 and r4(F["h1"]) == 0.5793 and r4(F["h2"]) == 0.5744
assert r4(P["v1"] * F["h1"]) == 0.4055 and r4(P["v2"] * F["h2"]) == -0.2872 and r4(F["zo"]) == 0.3183
assert r4(F["yh"]) == 0.5789 and r4(1 - F["yh"]) == 0.4211 and r4((1 - F["yh"]) ** 2) == 0.1773 and r4(F["L"]) == 0.0887

FOOT = "Machine Learning (PEC-CS701E) · Unit 4 · Lecture 36 · SKF"
NET = (0.02, 0.06, 0.58, 0.62)
FS = 15
H1, H2, YH = f"{F['h1']:.4f}", f"{F['h2']:.4f}", f"{F['yh']:.4f}"

SCENES = [
    ("inputs", 8, "Inputs", "Today's sky goes in: cloud 0.8, humidity 0.6", "inputs x₁ = 0.8, x₂ = 0.6 (scaled 0 to 1); target y = 1 because it rained"),
    ("weights", 8, "Weights", "Every line carries a starting weight", "weights w₁ … w₄, v₁, v₂ and biases b₁, b₂, c: starting guesses, learned later"),
    ("sum1", 9, "Sum h₁", "Hidden neuron 1 multiplies and adds", "weighted sum z₁ = w₁x₁ + w₂x₂ + b₁"),
    ("squash1", 9, "Squash h₁", "Squash 0.32 into a number between 0 and 1", "sigmoid activation h₁ = σ(z₁) = 1 / (1 + e^−z₁)"),
    ("hidden2", 9, "Hidden 2", "Hidden neuron 2 does the same with its weights", "z₂ = w₃x₁ + w₄x₂ + b₂,   h₂ = σ(z₂)"),
    ("sumout", 9, "Sum out", "The output neuron adds up the two hidden answers", "z = v₁h₁ + v₂h₂ + c"),
    ("output", 8, "Output", "Squash again: the network says 58% chance of rain", "prediction ŷ (y-hat) = σ(z)"),
    ("loss", 9, "Loss", "It rained, so the guess was 0.4211 short", "loss L = ½(y − ŷ)²: one number for how wrong"),
    ("summary", 6, "", "Multiply, add, squash, layer by layer, then measure", "Forward pass: inputs flow left to right; the loss says how wrong."),
]
CHAIN = [("inputs", "0.8, 0.6"), ("× weights", "w, b"), ("sum", "z₁ 0.32"), ("squash", "h₁ 0.5793"), ("hidden 2", "h₂ 0.5744"),
         ("sum", "z 0.3183"), ("squash", "ŷ 0.5789"), ("loss", "L 0.0887")]
NO_W = {k: "" for k in D.EDGES}
BLANK = {"b1": "", "b2": "", "c": ""}


def net(fig, **kw):
    kw.setdefault("fs", FS)
    return D.draw_net(fig, NET, **kw)


def sig_inset(fig, z, h, rect=(0.66, 0.135, 0.27, 0.22), lab="h₁", show=True):
    a = fig.add_axes(rect); zz = np.linspace(-6, 6, 200)
    a.plot(zz, 1 / (1 + np.exp(-zz)), color=S.NAVY, lw=3); a.axhline(0.5, color=S.LIGHT, lw=1); a.axvline(0, color=S.LIGHT, lw=1)
    a.axvline(z, color=S.RED, lw=2, ls="--", ymax=h if show else 1)
    if show: a.plot([-6, z], [h, h], color=S.RED, lw=2, ls="--"); a.scatter([z], [h], s=120, color=S.RED, zorder=3)
    a.set_xlim(-6, 6); a.set_ylim(0, 1); a.set_xlabel("z", fontsize=13); a.set_ylabel(lab, fontsize=13); a.tick_params(labelsize=12)
    a.set_title("sigmoid σ", fontsize=13, color=S.NAVY)


def sc_inputs(fig, p):
    hot = ("x1", "x2") if 0.1 < p < 0.6 else ()
    net(fig, edge_text=dict(NO_W, **BLANK), node_text={"h1": "", "h2": "", "o": ""}, hot=hot, dim=tuple(D.EDGES))
    rows = [L("Inputs, scaled 0 to 1", 19, S.NAVY, True), L(""), L("x₁ cloud cover = 0.8", 18, S.NAVY, False, True),
            L("x₂ humidity    = 0.6", 18, S.NAVY, False, True)]
    if p > 0.45: rows += [L(""), L("Target: y = 1", 19, S.RED, True), L("(yes, it rained that day)", 16)]
    panel(fig, rows)
    if p > 0.7: fig.text(0.62, 0.17, "Example numbers.", fontsize=15, color=S.GREY)


def sc_weights(fig, p):
    order = ["w1", "w2", "w3", "w4", "v1", "v2"]
    n = int(np.clip(p / 0.6, 0, 1) * 6 + 0.999) if p > 0.03 else 0
    et = {k: (f"{D.SYM[k]} = {D.wtxt(P[k])}" if i < n else "") for i, k in enumerate(order)}
    show_b = p > 0.62
    if not show_b: et.update(BLANK)
    net(fig, edge_text=et, node_text={"h1": "h₁", "h2": "h₂", "o": "ŷ"}, hot=(order[n - 1],) if 0 < n and p < 0.62 else (),
        dim=tuple(order[n:]))
    rows = [L("Starting weights", 19, S.NAVY, True), L(""),
            L("into h₁: w₁ = 0.5, w₂ = −0.3", 16, S.NAVY, False, True), L("into h₂: w₃ = 0.2, w₄ = 0.4", 16, S.NAVY, False, True),
            L("into ŷ:  v₁ = 0.7, v₂ = −0.5", 16, S.NAVY, False, True)]
    if show_b: rows += [L(""), L("biases: b₁ 0.1, b₂ −0.1, c 0.2", 16, S.NAVY, True, True)]
    panel(fig, rows[:2 + max(0, min(3, (n + 1) // 2))] + (rows[5:] if show_b else []))
    if p > 0.75: fig.text(0.62, 0.17, "Training will change them later.", fontsize=16, color=S.GREY)


def sc_sum1(fig, p):
    done = p > 0.62
    net(fig, hot=("w1", "w2", "h1", "b1"), dim=("w3", "w4", "v1", "v2"),
        node_sub={"h1": "z₁ = 0.32"} if done else None, node_text={"h1": "h₁", "h2": "h₂", "o": "ŷ"})
    lines = [L("z₁ = w₁x₁ + w₂x₂ + b₁", 18, S.NAVY, True, True),
             L("   = 0.5×0.8 + (−0.3)×0.6 + 0.1", 16, S.NAVY, False, True),
             L("   = 0.40 − 0.18 + 0.10", 16, S.NAVY, False, True),
             L("   = 0.32", 21, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 4)])
    if p > 0.7: fig.text(0.62, 0.30, "Multiply each input by its\nweight, add them, add the bias.", fontsize=17, color=S.NAVY, linespacing=1.5)


def sc_squash1(fig, p):
    done = p > 0.5
    net(fig, hot=("h1",), dim=("w3", "w4", "v1", "v2"), node_sub={"h1": "z₁ = 0.32"},
        node_text={"h1": H1 if done else "h₁", "h2": "h₂", "o": "ŷ"})
    lines = [L("h₁ = σ(0.32) = 1 / (1 + e^−0.32)", 16, S.NAVY, True, True),
             L("   = 1 / (1 + 0.7261)", 16, S.NAVY, False, True),
             L(f"   = {H1}", 21, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 3, end=0.5)])
    if p > 0.2: sig_inset(fig, 0.32, F["h1"], lab="h₁", show=done)


def sc_hidden2(fig, p):
    done = p > 0.62
    net(fig, hot=("w3", "w4", "h2", "b2"), dim=("w1", "w2", "v1", "v2"),
        node_sub={"h1": "z₁ = 0.32", "h2": "z₂ = 0.30"} if done else {"h1": "z₁ = 0.32"},
        node_text={"h1": H1, "h2": H2 if done else "h₂", "o": "ŷ"})
    lines = [L("z₂ = w₃x₁ + w₄x₂ + b₂", 18, S.NAVY, True, True),
             L("   = 0.2×0.8 + 0.4×0.6 − 0.1", 16, S.NAVY, False, True),
             L("   = 0.16 + 0.24 − 0.10 = 0.30", 16, S.NAVY, False, True),
             L(f"h₂ = σ(0.30) = {H2}", 20, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 4)])
    if p > 0.72: fig.text(0.62, 0.30, "Same recipe, different weights:\na different view of the sky.", fontsize=17, color=S.NAVY, linespacing=1.5)


def sc_sumout(fig, p):
    done = p > 0.62
    net(fig, hot=("v1", "v2", "o", "c"), dim=("w1", "w2", "w3", "w4"), node_text={"h1": H1, "h2": H2, "o": "ŷ"},
        node_sub={"o": "z = 0.3183"} if done else None)
    lines = [L("z = v₁h₁ + v₂h₂ + c", 18, S.NAVY, True, True),
             L(f"  = 0.7×{H1} + (−0.5)×{H2} + 0.2", 15, S.NAVY, False, True),
             L("  = 0.4055 − 0.2872 + 0.2", 16, S.NAVY, False, True),
             L("  = 0.3183", 21, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 4)])
    if p > 0.72: fig.text(0.62, 0.30, "The hidden answers are now the\ninputs of the next layer.", fontsize=17, color=S.NAVY, linespacing=1.5)


def sc_output(fig, p):
    done = p > 0.5
    net(fig, hot=("o",), dim=("w1", "w2", "w3", "w4"), node_text={"h1": H1, "h2": H2, "o": YH if done else "ŷ"}, node_sub={"o": "z = 0.3183"})
    lines = [L("ŷ = σ(0.3183)", 18, S.NAVY, True, True), L(f"  = {YH}", 21, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 2, end=0.5)])
    if done:
        fig.text(0.62, 0.50, "The network says: about 58%", fontsize=18, color=S.NAVY, fontweight="bold")
        fig.text(0.62, 0.45, "chance of rain.", fontsize=18, color=S.NAVY, fontweight="bold")
    if p > 0.2: sig_inset(fig, F["zo"], F["yh"], lab="ŷ", show=done)


def sc_loss(fig, p):
    net(fig, hot=("o",), node_text={"h1": H1, "h2": H2, "o": YH}, node_sub={"o": "z = 0.3183"})
    lines = [L("L = ½(y − ŷ)²", 18, S.NAVY, True, True), L(f"  = ½(1 − {YH})²", 16, S.NAVY, False, True),
             L("  = ½ × 0.4211² = ½ × 0.1773", 16, S.NAVY, False, True), L(f"  = {F['L']:.4f}", 21, S.RED, True, True)]
    panel(fig, [ln for k, ln in enumerate(lines) if reveal(p, k, 4, end=0.55)])
    a = fig.add_axes((0.69, 0.13, 0.25, 0.22))
    a.barh([1, 0], [1.0, F["yh"]], color=[S.NAVY, S.NAVY_M], height=0.55)
    if p > 0.3: a.barh([0], [1 - F["yh"]], left=[F["yh"]], color=S.RED_T, edgecolor=S.RED, height=0.55, hatch="//")
    a.set_yticks([1, 0]); a.set_yticklabels(["y = 1", f"ŷ = {F['yh']:.2f}"], fontsize=13); a.set_xlim(0, 1.05); a.tick_params(labelsize=12)
    if p > 0.3: a.text(F["yh"] - 0.02, 0.5, "short by 0.4211", ha="right", va="center", fontsize=13, color=S.RED, fontweight="bold")
    a.spines["left"].set_visible(False)


DRAW = {"inputs": sc_inputs, "weights": sc_weights, "sum1": sc_sum1, "squash1": sc_squash1, "hidden2": sc_hidden2,
        "sumout": sc_sumout, "output": sc_output, "loss": sc_loss}
A = Anim(SCENES, DRAW, FOOT, "4-36-forward-pass", CHAIN)


def numbers():
    t = ["4-36 forward-pass animation: numbers on screen (recomputed by make_forward_animation.py numbers)", "",
         f"inputs x1 (cloud cover) = {X[0]}, x2 (humidity) = {X[1]}; target y = {NN.Y} (it rained). Example numbers.",
         "weights: " + ", ".join(f"{k} = {v}" for k, v in P.items()), "",
         f"z1 = 0.5*0.8 + (-0.3)*0.6 + 0.1 = 0.40 - 0.18 + 0.10 = {F['z1']:.4f}",
         f"h1 = sigmoid(0.32) = 1/(1 + e^-0.32) = 1/(1 + {np.exp(-0.32):.4f}) = {F['h1']:.4f}",
         f"z2 = 0.2*0.8 + 0.4*0.6 - 0.1 = 0.16 + 0.24 - 0.10 = {F['z2']:.4f};  h2 = sigmoid(0.30) = {F['h2']:.4f}",
         f"z  = 0.7*{F['h1']:.4f} + (-0.5)*{F['h2']:.4f} + 0.2 = {P['v1'] * F['h1']:.4f} - {-P['v2'] * F['h2']:.4f} + 0.2 = {F['zo']:.4f}",
         f"y_hat = sigmoid({F['zo']:.4f}) = {F['yh']:.4f}",
         f"L = 1/2 (1 - {F['yh']:.4f})^2 = 1/2 * {1 - F['yh']:.4f}^2 = 1/2 * {(1 - F['yh']) ** 2:.4f} = {F['L']:.4f}", "",
         "All values are asserted in this script against nn_numbers.py, and nn_numbers.py checks the gradients",
         "against a numerical (finite-difference) derivative."]
    out = os.path.join(OUT, "4-36-forward-pass-animation-numbers.txt"); open(out, "w").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard",
           ["inputs", "weights", "sum1", "squash1", "sumout", "loss"], numbers)
