"""make_backward_animation.py: Lecture 36 animation 2 of 2, backpropagation on the SAME 2-2-1 rain network.

Same inputs (cloud 0.8, humidity 0.6), same target (y = 1), same starting weights as the forward-pass animation.
Steps: start (forward result), output error, sigmoid slope, gradients of v1 v2 c, back to h1, gradients of w1 w2 b1,
the h2 side, update with alpha = 0.5, forward again (loss lower), repeat 60 times, then a recap.
Shown working uses 4-decimal numbers; where rounding the inputs would change the 4th decimal the screen shows "≈"
and the exact value (from unrounded numbers).
Usage: python3 make_backward_animation.py numbers | check | storyboard | contact | video"""
import os, sys
import numpy as np
from anim_base import Anim, S, L, panel, reveal, MONO, OUT
import nn_numbers as NN
import nn_draw as D

F, F2, B, G, P, X, AL = NN.F1, NN.F2, NN.B1, NN.B1["g"], NN.W0, NN.X, NN.ALPHA
NEW = B["new"]
r4 = lambda v: round(float(v), 4)
f4 = D.f4


def eq(shown_inputs_value, exact):
    """'=' if the working done with the 4-decimal numbers on screen gives the exact 4-decimal answer, else '≈'."""
    return "=" if abs(round(shown_inputs_value, 4) - r4(exact)) < 1e-9 else "≈"


# ---------- the numbers on screen, asserted ----------
yh, h1, h2 = r4(F["yh"]), r4(F["h1"]), r4(F["h2"])
assert (yh, h1, h2) == (0.5789, 0.5793, 0.5744)
assert r4(B["dL_dyh"]) == -0.4211 and r4(B["dyh_dzo"]) == 0.2438 and r4(B["d_out"]) == -0.1027
assert (r4(G["v1"]), r4(G["v2"]), r4(G["c"])) == (-0.0595, -0.059, -0.1027)
assert r4(B["d1"]) == -0.0175 and r4(B["d2"]) == 0.0125 and r4(B["dh1"]) == 0.2437 and r4(B["dh2"]) == 0.2445
assert (r4(G["w1"]), r4(G["w2"]), r4(G["b1"])) == (-0.014, -0.0105, -0.0175)
assert (r4(G["w3"]), r4(G["w4"]), r4(G["b2"])) == (0.01, 0.0075, 0.0125)
assert abs(B["dL_dyh"] * B["dyh_dzo"] * F["h1"] - G["v1"]) < 1e-12           # the chain rule product IS the gradient
assert r4(F2["yh"]) == 0.6007 and r4(F2["L"]) == 0.0797 and F2["L"] < F["L"]
LOSSES = []
p_ = dict(P)
for k in range(61):
    fw = NN.forward(p_); LOSSES.append(fw["L"]); p_ = NN.backward(p_, fw)["new"]
assert r4(LOSSES[1]) == 0.0797 and all(a > b for a, b in zip(LOSSES, LOSSES[1:]))
DROP = 100 * (F["L"] - F2["L"]) / F["L"]

FOOT = "Machine Learning (PEC-CS701E) · Unit 4 · Lecture 36 · SKF"
NET = (0.02, 0.06, 0.58, 0.62)
FS = 15
FWD = {"h1": f"{F['h1']:.4f}", "h2": f"{F['h2']:.4f}", "o": f"{F['yh']:.4f}"}
GT = {k: f"∂L/∂{D.SYM[k]} = {f4(G[k])}" for k in G}

SCENES = [
    ("start", 8, "Start", "The forward pass said 0.5789; the truth was 1", "loss L = 0.0887; goal: change the 9 weights and biases so that L falls"),
    ("outerr", 8, "Error", "Start at the end: how wrong is the output?", "∂L/∂ŷ (how fast L changes when ŷ moves) = ŷ − y"),
    ("outslope", 9, "Slope", "Pass the error through the squash: times its slope", "sigmoid slope ∂ŷ/∂z = ŷ(1 − ŷ);   δ_out = ∂L/∂z = ∂L/∂ŷ · ∂ŷ/∂z"),
    ("gradv", 9, "v₁, v₂, c", "Blame each output weight by what came in", "chain rule: ∂L/∂v₁ = ∂L/∂ŷ · ∂ŷ/∂z · ∂z/∂v₁, a product of local slopes"),
    ("back1", 9, "Back to h₁", "Send the blame back along v₁ to hidden neuron 1", "δ₁ = ∂L/∂z₁ = δ_out · v₁ · h₁(1 − h₁)"),
    ("gradw1", 8, "w₁, w₂, b₁", "Blame neuron 1's input weights", "∂L/∂w₁ = δ₁ · x₁,   ∂L/∂w₂ = δ₁ · x₂,   ∂L/∂b₁ = δ₁"),
    ("back2", 9, "h₂ side", "Same for hidden neuron 2, through v₂ = −0.5", "δ₂ = δ_out · v₂ · h₂(1 − h₂);   ∂L/∂w₃ = δ₂ · x₁,   ∂L/∂w₄ = δ₂ · x₂"),
    ("update", 10, "Update", "Move every weight a little against its gradient", "gradient descent: w_new = w − α · ∂L/∂w,   α (alpha, step size) = 0.5"),
    ("again", 9, "Again", "Run forward with the new weights: loss is lower", "forward pass 2: same inputs, updated weights"),
    ("repeat", 8, "Repeat", "Repeat 60 times and the loss keeps falling", "training = forward, backward, update, repeat"),
    ("summary", 6, "", "Error at the end, slopes multiplied back, small update", "Backpropagation: the chain rule, run from the loss back to every weight."),
]
CHAIN = [("error", "−0.4211"), ("× slope", "δ −0.1027"), ("v grads", "−0.0595"), ("back", "δ₁ −0.0175"),
         ("w grads", "−0.0140"), ("update", "α = 0.5"), ("forward", "L 0.0797"), ("repeat", f"L {LOSSES[60]:.4f}")]
NO_W = {k: "" for k in D.EDGES}


def net(fig, **kw):
    kw.setdefault("fs", 13.5 if kw.get("back") else FS); kw.setdefault("node_text", FWD)
    return D.draw_net(fig, NET, **kw)


def show(p, lines, end=0.6, **kw):
    return [ln for k, ln in enumerate(lines) if reveal(p, k, len(lines), end=end)]


def sc_start(fig, p):
    net(fig, **D.full_values())
    panel(fig, show(p, [L("From the forward pass", 19, S.NAVY, True), L(""),
                        L(f"ŷ = {F['yh']:.4f},  y = 1", 18, S.NAVY, False, True), L(f"L = {F['L']:.4f}", 20, S.RED, True, True), L(""),
                        L("Which way should each of the", 17), L("9 numbers move to lower L?", 17, S.NAVY, True)]))


def sc_outerr(fig, p):
    net(fig, hot=("o",), edge_text=None)
    panel(fig, show(p, [L("∂L/∂ŷ = ŷ − y", 19, S.NAVY, True, True), L(f"      = {F['yh']:.4f} − 1", 17, S.NAVY, False, True),
                        L(f"      = {f4(B['dL_dyh'])}", 21, S.RED, True, True), L(""),
                        L("Negative: ŷ is too small,", 17), L("so ŷ should go UP.", 17, S.NAVY, True)]))
    if p > 0.7: fig.text(0.62, 0.17, "(from L = ½(y − ŷ)²: its slope is ŷ − y)", fontsize=15, color=S.GREY)


def sc_outslope(fig, p):
    net(fig, hot=("o",), node_sub={"o": f"δ_out = {f4(B['d_out'])}"} if p > 0.6 else None)
    e1 = eq(yh * (1 - yh), B["dyh_dzo"]); e2 = eq(-0.4211 * 0.2438, B["d_out"])
    panel(fig, show(p, [L("∂ŷ/∂z = ŷ(1 − ŷ)", 18, S.NAVY, True, True), L(f"      {e1} {F['yh']:.4f} × {1 - F['yh']:.4f}", 16, S.NAVY, False, True),
                        L(f"      {e1} {B['dyh_dzo']:.4f}", 18, S.NAVY, True, True), L(""),
                        L("δ_out = ∂L/∂ŷ · ∂ŷ/∂z", 18, S.NAVY, True, True), L(f"      {e2} {f4(B['dL_dyh'])} × {B['dyh_dzo']:.4f}", 16, S.NAVY, False, True),
                        L(f"      {e2} {f4(B['d_out'])}", 21, S.RED, True, True)]))


def sc_gradv(fig, p):
    et = dict(NO_W); et.update(v1=GT["v1"], v2=GT["v2"]); et["c"] = GT["c"]
    net(fig, hot=("v1", "v2", "c"), back=("v1", "v2") if p > 0.15 else (), edge_text=et, dim=("w1", "w2", "w3", "w4"))
    e = eq(-0.1027 * 0.5744, G["v2"])
    panel(fig, show(p, [L("∂L/∂v₁ = ∂L/∂ŷ · ∂ŷ/∂z · ∂z/∂v₁", 15, S.NAVY, True, True),
                        L(f"  = ({f4(B['dL_dyh'])})({B['dyh_dzo']:.4f})({F['h1']:.4f})", 15, S.NAVY, False, True),
                        L(f"  = {f4(G['v1'])}", 20, S.RED, True, True), L(""),
                        L(f"∂L/∂v₂ = δ_out · h₂ {e} {f4(G['v2'])}", 15, S.NAVY, False, True),
                        L(f"∂L/∂c  = δ_out · 1  = {f4(G['c'])}", 15, S.NAVY, False, True)]))
    if p > 0.72: fig.text(0.62, 0.17, "∂z/∂v₁ = h₁: what came in on that line.", fontsize=15, color=S.GREY)


def sc_back1(fig, p):
    net(fig, hot=("h1", "v1"), back=("v1",), edge_text=dict(NO_W, v1=f"v₁ = {P['v1']}"), dim=("w3", "w4", "v2"),
        node_sub={"o": f"δ_out = {f4(B['d_out'])}", "h1": f"δ₁ = {f4(B['d1'])}"} if p > 0.6 else {"o": f"δ_out = {f4(B['d_out'])}"})
    e = eq(-0.1027 * 0.7 * 0.2437, B["d1"])
    panel(fig, show(p, [L("δ₁ = δ_out · v₁ · h₁(1 − h₁)", 17, S.NAVY, True, True),
                        L(f"   = {f4(B['d_out'])} × {P['v1']} × {B['dh1']:.4f}", 16, S.NAVY, False, True),
                        L(f"   {e} {f4(B['d1'])}", 21, S.RED, True, True), L(""),
                        L("v₁ carried h₁'s answer forward,", 16), L("so v₁ carries the blame back.", 16, S.NAVY, True)]))
    if p > 0.72: fig.text(0.62, 0.17, f"h₁(1 − h₁) = {F['h1']:.4f} × {1 - F['h1']:.4f} = {B['dh1']:.4f}", fontsize=15, color=S.GREY, family=MONO)


def sc_gradw1(fig, p):
    et = dict(NO_W, w1=GT["w1"], w2=GT["w2"]); et["b1"] = GT["b1"]
    net(fig, hot=("w1", "w2", "b1", "h1"), back=("w1", "w2"), edge_text=et, dim=("w3", "w4", "v2"),
        node_sub={"h1": f"δ₁ = {f4(B['d1'])}"})
    panel(fig, show(p, [L(f"∂L/∂w₁ = δ₁ · x₁ = {f4(B['d1'])} × 0.8", 15, S.NAVY, False, True), L(f"       = {f4(G['w1'])}", 19, S.RED, True, True),
                        L(f"∂L/∂w₂ = δ₁ · x₂ = {f4(B['d1'])} × 0.6", 15, S.NAVY, False, True), L(f"       = {f4(G['w2'])}", 19, S.RED, True, True),
                        L(f"∂L/∂b₁ = δ₁ = {f4(G['b1'])}", 15, S.NAVY, False, True)]))
    if p > 0.72: fig.text(0.62, 0.20, "All negative: these three\nshould go UP a little.", fontsize=16, color=S.NAVY, linespacing=1.5, fontweight="bold")


def sc_back2(fig, p):
    et = dict(NO_W, w3=GT["w3"], w4=GT["w4"]); et["b2"] = GT["b2"]
    net(fig, hot=("w3", "w4", "b2", "h2", "v2"), back=("v2", "w3", "w4") if p > 0.15 else (), edge_text=et if p > 0.45 else dict(NO_W, v2="v₂ = −0.5"),
        dim=("w1", "w2", "v1"), node_sub={"h2": f"δ₂ = {f4(B['d2'])}"} if p > 0.3 else None)
    e = eq(-0.1027 * -0.5 * 0.2445, B["d2"])
    panel(fig, show(p, [L("δ₂ = δ_out · v₂ · h₂(1 − h₂)", 16, S.NAVY, True, True),
                        L(f"   = ({f4(B['d_out'])})(−0.5)({B['dh2']:.4f}) {e} {f4(B['d2'])}", 14.5, S.NAVY, False, True), L(""),
                        L(f"∂L/∂w₃ = δ₂ · x₁ = {f4(G['w3'])}", 16, S.RED, True, True),
                        L(f"∂L/∂w₄ = δ₂ · x₂ = {f4(G['w4'])}", 16, S.RED, True, True),
                        L(f"∂L/∂b₂ = δ₂     = {f4(G['b2'])}", 16, S.RED, True, True)]))
    if p > 0.72: fig.text(0.62, 0.20, "Positive (v₂ is negative):\nthese three should go DOWN.", fontsize=16, color=S.NAVY, linespacing=1.5, fontweight="bold")


def upd(k): return f"{D.wtxt(P[k])} → {NEW[k]:.4f}".replace("-", "−")


def sc_update(fig, p):
    done = p > 0.4
    et = {k: (f"{D.SYM[k]} = {NEW[k]:.4f}".replace("-", "−") if done else GT[k]) for k in list(D.EDGES) + ["b1", "b2", "c"]}
    net(fig, p=NEW if done else P, edge_text=et, hot=tuple(D.EDGES) + ("b1", "b2", "c") if done else (), fs=13.5)
    rows = [L("w_new = w − α · ∂L/∂w,  α = 0.5", 16, S.NAVY, True, True), L("")]
    for k in ("v1", "c", "w1", "w3"):
        e = eq(P[k] - AL * r4(G[k]), NEW[k])
        rows.append(L(f"{D.SYM[k]}: {D.wtxt(P[k])} − 0.5×({f4(G[k])}) {e} {NEW[k]:.4f}".replace("-0", "−0"), 15, S.NAVY, False, True))
    rows += [L(""), L("Gradient negative → weight goes up.", 15, S.NAVY, True), L("Gradient positive → weight goes down.", 15, S.NAVY, True)]
    panel(fig, show(p, rows, end=0.62), dy=0.058)


def sc_again(fig, p):
    new_nt = {"h1": f"{F2['h1']:.4f}", "h2": f"{F2['h2']:.4f}", "o": f"{F2['yh']:.4f}"}
    net(fig, p=NEW, node_text=new_nt, hot=("o",) if p > 0.3 else (), edge_text={k: f"{D.SYM[k]} = {NEW[k]:.4f}".replace("-", "−") for k in D.EDGES},
        fs=13.5)
    panel(fig, show(p, [L("Same inputs, new weights", 19, S.NAVY, True), L(""),
                        L(f"ŷ: {F['yh']:.4f} → {F2['yh']:.4f}", 19, S.NAVY, True, True),
                        L(f"L: {F['L']:.4f} → {F2['L']:.4f}", 21, S.RED, True, True), L(""),
                        L(f"{DROP:.1f}% lower after one update.", 17, S.NAVY, True)]))
    if p > 0.72: fig.text(0.62, 0.20, "ŷ moved toward 1, as the\ngradients said it should.", fontsize=16, color=S.NAVY, linespacing=1.5)


def sc_repeat(fig, p):
    a = fig.add_axes((0.08, 0.13, 0.48, 0.55))
    n = int(np.clip(p / 0.6, 0, 1) * 60) + 1
    a.plot(range(n), LOSSES[:n], "o-", color=S.NAVY, lw=2.5, ms=4); a.scatter([n - 1], [LOSSES[n - 1]], s=140, color=S.RED, zorder=3)
    a.set_xlim(-1, 61); a.set_ylim(0, 0.095); a.set_xlabel("update step", fontsize=15); a.set_ylabel("loss L", fontsize=15)
    a.tick_params(labelsize=13); a.grid(color=S.LIGHT)
    panel(fig, [L(f"step {n - 1}", 19, S.NAVY, True), L(f"L = {LOSSES[n - 1]:.4f}", 21, S.RED, True, True), L(""),
                L("Each step: forward,", 17), L("backward, update.", 17)])
    if p > 0.7:
        fig.text(0.62, 0.30, f"After 60 steps: L = {LOSSES[60]:.4f}", fontsize=17, color=S.NAVY, fontweight="bold")
        fig.text(0.62, 0.24, "Real training: many examples,", fontsize=16, color=S.GREY)
        fig.text(0.62, 0.19, "not just one rainy day.", fontsize=16, color=S.GREY)


DRAW = {"start": sc_start, "outerr": sc_outerr, "outslope": sc_outslope, "gradv": sc_gradv, "back1": sc_back1, "gradw1": sc_gradw1,
        "back2": sc_back2, "update": sc_update, "again": sc_again, "repeat": sc_repeat}
A = Anim(SCENES, DRAW, FOOT, "4-36-backward-pass", CHAIN)


def numbers():
    t = ["4-36 backward-pass animation: numbers on screen (recomputed by make_backward_animation.py numbers)", "",
         f"Same network and example as the forward pass: x = {X}, y = {NN.Y}, alpha = {AL}.",
         f"forward 1: h1 = {F['h1']:.4f}, h2 = {F['h2']:.4f}, y_hat = {F['yh']:.4f}, L = {F['L']:.4f}", "",
         f"dL/dy_hat = y_hat - y = {B['dL_dyh']:.4f}",
         f"dy_hat/dz = y_hat(1 - y_hat) = {B['dyh_dzo']:.4f};  delta_out = {B['d_out']:.4f}",
         f"dL/dv1 = delta_out * h1 = {G['v1']:.4f};  dL/dv2 = delta_out * h2 = {G['v2']:.4f};  dL/dc = {G['c']:.4f}",
         f"delta1 = delta_out * v1 * h1(1-h1) = {B['d_out']:.4f} * 0.7 * {B['dh1']:.4f} = {B['d1']:.4f}",
         f"dL/dw1 = {G['w1']:.4f}, dL/dw2 = {G['w2']:.4f}, dL/db1 = {G['b1']:.4f}",
         f"delta2 = delta_out * v2 * h2(1-h2) = {B['d_out']:.4f} * (-0.5) * {B['dh2']:.4f} = {B['d2']:.4f}",
         f"dL/dw3 = {G['w3']:.4f}, dL/dw4 = {G['w4']:.4f}, dL/db2 = {G['b2']:.4f}", "",
         "update w_new = w - 0.5 * gradient:"] + [f"  {k}: {P[k]} -> {NEW[k]:.4f}" for k in P] + ["",
         f"forward 2: y_hat = {F2['yh']:.4f}, L = {F2['L']:.4f}  ({DROP:.1f}% lower)",
         f"loss after 60 steps: {LOSSES[60]:.4f}", "",
         "Rounding: the screen works with 4-decimal numbers; where that changes the 4th decimal it shows '≈' and the",
         "exact value. Every gradient is also checked against a finite-difference derivative in nn_numbers.py."]
    out = os.path.join(OUT, "4-36-backward-pass-animation-numbers.txt"); open(out, "w").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__":
    A.main(sys.argv[1] if len(sys.argv) > 1 else "storyboard",
           ["start", "outslope", "gradv", "back1", "update", "again"], numbers)
