import numpy as np
def pac_m(H, eps, delta):                    # finite-class PAC bound
    return int(np.ceil((np.log(H) + np.log(1 / delta)) / eps))
print("100 rules, eps 0.1 :", pac_m(100, 0.1, 0.05))
print("100 rules, eps 0.05:", pac_m(100, 0.05, 0.05))
print("1e6 rules, eps 0.1 :", pac_m(10**6, 0.1, 0.05))
rng, bad = np.random.default_rng(0), 0
for run in range(10000):                     # learn from 77 mangoes
    x = rng.integers(1, 101, size=77)        # softness scores 1-100
    t_hat = x[x >= 60].min() if (x >= 60).any() else 101
    bad += (t_hat - 60) / 100 > 0.1          # error above eps?
print("share of runs with error > eps:", bad / 10000)
