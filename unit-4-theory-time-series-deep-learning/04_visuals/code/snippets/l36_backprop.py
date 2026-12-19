import numpy as np
sig = lambda z: 1 / (1 + np.exp(-z))
x, y = np.array([0.8, 0.6]), 1.0          # cloud, humidity; it rained
W = np.array([[0.5, -0.3], [0.2, 0.4]]); b = np.array([0.1, -0.1])
v = np.array([0.7, -0.5]); c = 0.2; alpha = 0.5   # alpha = step size
for step in range(2):
    h = sig(W @ x + b); y_hat = sig(v @ h + c)    # forward pass
    loss = 0.5 * (y - y_hat) ** 2
    print(f"pass {step + 1}: y_hat = {y_hat:.4f}  loss = {loss:.4f}")
    d_out = (y_hat - y) * y_hat * (1 - y_hat)     # dL/dz, output
    d_h = d_out * v * h * (1 - h)                 # dL/dz, hidden
    v = v - alpha * d_out * h; c = c - alpha * d_out    # update
    W = W - alpha * np.outer(d_h, x); b = b - alpha * d_h
