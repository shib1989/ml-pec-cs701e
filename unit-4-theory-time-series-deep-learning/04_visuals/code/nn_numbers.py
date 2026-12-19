"""nn_numbers.py: the one tiny 2-2-1 network used in Lecture 36 (slides, Python and both animations).

Rain example (example numbers): x1 = cloud cover 0.8, x2 = humidity 0.6 (both scaled 0 to 1), target y = 1 (it rained).
Weights: w1 (x1->h1) 0.5, w2 (x2->h1) -0.3, w3 (x1->h2) 0.2, w4 (x2->h2) 0.4; biases b1 0.1, b2 -0.1;
v1 (h1->out) 0.7, v2 (h2->out) -0.5, c 0.2. Sigmoid everywhere. Loss L = 1/2 (y - y_hat)^2. Learning rate alpha = 0.5.
"""
import numpy as np

sig = lambda z: 1 / (1 + np.exp(-z))
X = (0.8, 0.6); Y = 1.0; ALPHA = 0.5
W0 = dict(w1=0.5, w2=-0.3, w3=0.2, w4=0.4, b1=0.1, b2=-0.1, v1=0.7, v2=-0.5, c=0.2)


def forward(p):
    x1, x2 = X
    z1 = p["w1"] * x1 + p["w2"] * x2 + p["b1"]; h1 = sig(z1)
    z2 = p["w3"] * x1 + p["w4"] * x2 + p["b2"]; h2 = sig(z2)
    zo = p["v1"] * h1 + p["v2"] * h2 + p["c"]; yh = sig(zo)
    L = 0.5 * (Y - yh) ** 2
    return dict(z1=z1, h1=h1, z2=z2, h2=h2, zo=zo, yh=yh, L=L)


def backward(p, f):
    x1, x2 = X
    dL_dyh = f["yh"] - Y                      # dL/dy_hat
    dyh_dzo = f["yh"] * (1 - f["yh"])         # sigmoid slope at the output
    d_out = dL_dyh * dyh_dzo                  # dL/dz_out
    g = dict(v1=d_out * f["h1"], v2=d_out * f["h2"], c=d_out)
    dh1 = f["h1"] * (1 - f["h1"]); dh2 = f["h2"] * (1 - f["h2"])
    d1 = d_out * p["v1"] * dh1                # dL/dz1
    d2 = d_out * p["v2"] * dh2                # dL/dz2
    g.update(w1=d1 * x1, w2=d1 * x2, b1=d1, w3=d2 * x1, w4=d2 * x2, b2=d2)
    new = {k: p[k] - ALPHA * g[k] for k in p}
    return dict(dL_dyh=dL_dyh, dyh_dzo=dyh_dzo, d_out=d_out, dh1=dh1, dh2=dh2, d1=d1, d2=d2, g=g, new=new)


F1 = forward(W0)
B1 = backward(W0, F1)
F2 = forward(B1["new"])

# hand-worked values shown on slides and in the animations (4 decimals)
r4 = lambda v: round(float(v), 4)
assert r4(F1["z1"]) == 0.32 and r4(F1["z2"]) == 0.3          # 0.5*0.8 - 0.3*0.6 + 0.1 = 0.32 ; 0.16 + 0.24 - 0.1 = 0.30
assert r4(F1["h1"]) == 0.5793 and r4(F1["h2"]) == 0.5744
assert r4(F1["yh"]) == 0.5789 and r4(F1["L"]) == 0.0887
assert F2["L"] < F1["L"]
# chain-rule product for v1 equals the gradient
assert abs(B1["dL_dyh"] * B1["dyh_dzo"] * F1["h1"] - B1["g"]["v1"]) < 1e-12
# cross-check with a numerical derivative (finite difference) for every weight
for k in W0:
    e = 1e-6; p = dict(W0); p[k] += e; q = dict(W0); q[k] -= e
    num = (forward(p)["L"] - forward(q)["L"]) / (2 * e)
    assert abs(num - B1["g"][k]) < 1e-8, k

if __name__ == "__main__":
    for name, d in [("forward 1", F1), ("forward 2", F2)]:
        print(name, {k: round(v, 4) for k, v in d.items()})
    print("backward", {k: round(v, 4) for k, v in B1.items() if not isinstance(v, dict)})
    print("grads", {k: round(v, 4) for k, v in B1["g"].items()})
    print("new", {k: round(v, 4) for k, v in B1["new"].items()})
