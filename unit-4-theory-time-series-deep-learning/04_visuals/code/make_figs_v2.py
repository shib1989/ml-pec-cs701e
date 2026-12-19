"""make_figs_v2.py: the v2 pictures of Unit 4 (19 Dec 2026), 1920x1080, SKF style.
"It fails here -> use this instead" pictures (one layout for all), Ridge along the bias-variance curve, loss vs error,
when deep learning is good. Numbers: u4_numbers.json (make_numbers.py) and u4_v2_numbers.json (make_numbers_v2.py).
Run: python3 make_figs_v2.py [names]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figs import fig_, save, S, plt, FancyBboxPatch, N
V = json.load(open(os.path.join(HERE, "u4_v2_numbers.json")))
AMBER = "#D97706"


def fail_fig(name, hook, formal, lec, bad, good, why, kind="real data"):
    """bad / good = (method in plain words, number text, small line). Returns the figure; caller draws the plot axes."""
    f = fig_(hook, formal, lec)
    x0, w = 0.665, 0.31
    f.patches.append(FancyBboxPatch((x0, 0.52), w, 0.24, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure,
                                    facecolor="white", edgecolor=S.RED, lw=3))
    f.text(x0 + 0.015, 0.735, "IT FAILS HERE", fontsize=16, color=S.RED, fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.69, bad[0], fontsize=17, color=S.NAVY, fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.635, bad[1], fontsize=32, color=S.RED, fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.565, bad[2], fontsize=14, color=S.GREY, va="top")
    f.patches.append(FancyBboxPatch((x0, 0.25), w, 0.24, boxstyle="round,pad=0,rounding_size=0.012", transform=f.transFigure,
                                    facecolor=S.NAVY, edgecolor=S.NAVY, lw=3))
    f.text(x0 + 0.015, 0.465, "USE THIS INSTEAD", fontsize=16, color="white", fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.42, good[0], fontsize=17, color="white", fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.365, good[1], fontsize=32, color="white", fontweight="bold", va="top")
    f.text(x0 + 0.015, 0.295, good[2], fontsize=14, color=S.NAVY_T, va="top")
    f.text(x0, 0.215, "Why: " + why, fontsize=15, color=S.NAVY, va="top", linespacing=1.35, wrap=True)
    f.text(0.03, 0.06, kind, fontsize=13, color=S.GREY)
    return f


# ---------------- L32 ----------------
def l32():
    R = N["L32"]["ridge_bv"]; bv = N["L32"]["bv"]; lam = np.array(R["lams"])
    f = fig_(f"Turn up λ: degree 9 goes from wiggly to stiff; best at λ = {R['best']}",
             "regularisation moves one model along the bias–variance curve (Ridge on the degree-9 model, same 300 synthetic sets)", 32)
    a = f.add_axes((0.08, 0.14, 0.58, 0.64))
    a.semilogx(lam, R["bias2"], "o-", color=S.NAVY, lw=3, ms=8, label="bias²")
    a.semilogx(lam, R["var"], "s-", color=S.RED, lw=3, ms=8, label="variance")
    a.semilogx(lam, R["total"], "D-", color=S.GREY, lw=3.5, ms=8, label="total test error")
    a.axvline(R["best"], color=S.NAVY, ls=":", lw=2); a.set_ylim(-0.02, 0.52)
    a.set_xlabel("Ridge penalty λ (log scale)  →  stronger pull"); a.set_ylabel("error"); a.legend(frameon=False, loc="upper left"); a.grid(color=S.LIGHT)
    a.text(1.5e-6, 0.33, "wiggly:\nhigh variance", fontsize=16, color=S.RED, fontweight="bold")
    a.text(1.2, 0.05, "stiff:\nhigh bias", fontsize=16, color=S.NAVY, fontweight="bold")
    i = R["lams"].index(R["best"])
    f.text(0.70, 0.72, "Degree 9, no penalty", fontsize=18, color=S.RED, fontweight="bold")
    f.text(0.70, 0.67, f"total {bv['total'][8]:.4f}", fontsize=17, color=S.NAVY, family="monospace")
    f.text(0.70, 0.57, f"Degree 9, λ = {R['best']}", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.52, f"total {R['total'][i]:.4f}", fontsize=17, color=S.NAVY, family="monospace")
    f.text(0.70, 0.42, f"Degree 3, no penalty", fontsize=18, color=S.NAVY, fontweight="bold")
    f.text(0.70, 0.37, f"total {bv['total'][2]:.4f}", fontsize=17, color=S.NAVY, family="monospace")
    f.text(0.70, 0.24, "λ does the same job as\nchoosing the degree.", fontsize=17, color=S.NAVY, linespacing=1.4)
    save(f, "4-32-ridge-bv.png")

    F = V["l32_fail"]
    f = fail_fig("4-32-fail.png", "65 features, 100 patients: plain regression memorises; Ridge does not",
                 f"diabetes data, 10 measurements + all their squares and products = {F['n_feat']} features; train on {F['n_train']} patients, test on {F['n_test']}; 10 random splits",
                 32, ("Plain least squares", f"MSE {F['plain']:,.0f}", f"training MSE only {F['train_plain']:,.0f} (split 1)"),
                 ("Ridge, λ by cross-validation", f"MSE {F['ridge']:,.0f}", f"lower on all {F['wins']} of 10 splits"),
                 "too many weights for too few rows:\nhigh variance. The penalty pulls\nweights back.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    k = np.arange(10)
    a.semilogy(k + 1, F["plain_runs"], "o-", color=S.RED, lw=3, ms=9, label="plain least squares")
    a.semilogy(k + 1, F["ridge_runs"], "s-", color=S.NAVY, lw=3, ms=9, label="Ridge")
    a.set_xticks(k + 1); a.set_xlabel("random split of the 442 patients"); a.set_ylabel("test MSE (log scale, lower is better)")
    a.legend(frameon=False, loc="upper right"); a.grid(color=S.LIGHT)
    save(f, "4-32-fail.png")


# ---------------- L34 ----------------
def l34():
    F = V["l34_fail"]; A = N["L34"]["arima"]
    t = np.arange(24)
    f = fail_fig("4-34-fail.png", "Plain ARIMA misses the yearly wave; add the yearly part",
                 "24-month forecast of Mauna Loa CO₂ (2000–2001), every model trained on 1958–1999; mean absolute error in ppm",
                 34, ("ARIMA(1,1,1), no yearly part", f"{F['mae_plain']:.2f} ppm", f"lags 1, 2 only (regression): {F['mae_lag2']:.2f} ppm"),
                 ("ARIMA + yearly part", f"{F['mae_seas']:.3f} ppm", f"or lag 12 in the table: {F['mae_lag12']:.2f} ppm"),
                 "the series repeats every 12 months;\na model with no 12-month memory\ncannot draw the wave.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    a.plot(t, A["test"], color=S.NAVY, lw=4, label="real CO₂ (held back)")
    a.plot(t, A["plain"], color=S.RED, lw=3, ls="--", label="ARIMA(1,1,1)")
    a.plot(t, A["seas"], color=S.NAVY_M, lw=2.5, marker="o", ms=5, label="ARIMA + yearly part")
    a.plot(t, F["lag12"], color=AMBER, lw=2.5, ls=":", label="lag 1, 2, 12 regression")
    a.set_xticks([0, 6, 12, 18, 23], ["Jan 2000", "Jul 2000", "Jan 2001", "Jul 2001", "Dec 2001"])
    a.set_ylabel("CO₂ (ppm)"); a.legend(frameon=False, loc="upper left", fontsize=14); a.grid(color=S.LIGHT)
    save(f, "4-34-fail.png")


# ---------------- L35 ----------------
def l35():
    F = V["l35_fail"]
    f = fail_fig("4-35-fail.png", "One straight border cannot follow a curve; a hidden layer can",
                 f"two half-moons (synthetic, scikit-learn make_moons, 400 points); test on {F['n_test']} points the models never saw",
                 35, ("One perceptron (a line)", f"{F['per'] * 100:.1f}%", "test accuracy"),
                 ("MLP, 2 hidden layers of 16", f"{F['mlp'] * 100:.1f}%", "test accuracy"),
                 "a single neuron draws one straight\nborder; hidden neurons bend it.", kind="synthetic data (the honest way to show a curved border)")
    gx, gy = np.array(F["gx"]), np.array(F["gy"]); X = np.array(F["test_x"]); y = np.array(F["test_y"])
    for k, (g, ttl, col) in enumerate(((F["per_grid"], "perceptron", S.RED), (F["mlp_grid"], "MLP", S.NAVY))):
        a = f.add_axes((0.06 + k * 0.30, 0.16, 0.26, 0.56))
        a.contourf(gx, gy, np.array(g), levels=[-0.5, 0.5, 1.5], colors=[S.LIGHT, S.NAVY_T], alpha=0.8)
        a.contour(gx, gy, np.array(g), levels=[0.5], colors=[col], linewidths=3)
        a.scatter(X[y == 0, 0], X[y == 0, 1], s=40, facecolor="white", edgecolor=S.NAVY, lw=1.5)
        a.scatter(X[y == 1, 0], X[y == 1, 1], s=40, color=S.NAVY)
        a.set_title(ttl + " border", fontsize=17, color=col); a.set_xticks([]); a.set_yticks([])
    f.text(0.06, 0.10, "filled dot = class 1, empty dot = class 0 (test points)", fontsize=14, color=S.NAVY)
    save(f, "4-35-fail.png")


# ---------------- L36 ----------------
def l36():
    F = V["l36_fail"]
    f = fail_fig("4-36-fail.png", "Step size too big: the loss jumps and the network learns nothing",
                 "plain gradient descent, one hidden layer of 32 on the 8×8 digits (1,257 train, 540 test), 30 passes, same start",
                 36, ("Step α = 5", f"{F['5.0']['acc'] * 100:.1f}%", "test accuracy: a random guess is 10%"),
                 ("Smaller step α = 1", f"{F['1.0']['acc'] * 100:.1f}%", f"α = 0.1 is slow: {F['0.1']['acc'] * 100:.1f}% after 30 passes"),
                 "w ← w − α × gradient: a huge α\njumps over the valley every time.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    for k, c, ls in (("5.0", S.RED, "-"), ("1.0", S.NAVY, "-"), ("0.1", S.NAVY_M, "--")):
        cv = F[k]["curve"]; a.plot(np.arange(1, len(cv) + 1), cv, color=c, lw=3, ls=ls, label=f"α = {float(k):g}")
    a.set_yscale("log"); a.set_xlabel("pass over the training digits (epoch)"); a.set_ylabel("training loss (log scale)")
    a.legend(frameon=False, loc="upper right"); a.grid(color=S.LIGHT)
    save(f, "4-36-fail.png")


# ---------------- L37 ----------------
def l37():
    F = V["l37_lve"]; e = np.arange(1, len(F["train_loss"]) + 1)
    f = fig_("Training loss keeps falling; the test error stops falling",
             f"loss = what training makes small (cross-entropy on the {F['n_train']} training digits); error = share wrong on {F['n_test']} new digits", 37)
    a = f.add_axes((0.07, 0.21, 0.40, 0.50)); b = f.add_axes((0.56, 0.21, 0.40, 0.50))
    a.plot(e, F["train_loss"], color=S.NAVY, lw=3.5); a.set_yscale("log"); a.set_xlabel("pass (epoch)"); a.set_ylabel("training loss (log scale)")
    f.text(0.07, 0.74, "LOSS on the 100 training digits", fontsize=18, color=S.NAVY, fontweight="bold"); a.grid(color=S.LIGHT)
    for k in (1, 50, 150): a.annotate(f"{F['train_loss'][k - 1]:.3f}", (k, F["train_loss"][k - 1]), xytext=(8, 4), textcoords="offset points", fontsize=15, color=S.NAVY, fontweight="bold")
    te = np.array(F["test_err"]) * 100
    b.plot(e, te, color=S.RED, lw=3.5); b.set_ylim(0, 90); b.set_xlabel("pass (epoch)"); b.set_ylabel("test error (% wrong)")
    f.text(0.56, 0.74, "ERROR on 540 new digits", fontsize=18, color=S.RED, fontweight="bold"); b.grid(color=S.LIGHT)
    for k in (1, 50, 150): b.annotate(f"{te[k - 1]:.1f}%", (k, te[k - 1]), xytext=(8, 8), textcoords="offset points", fontsize=15, color=S.RED, fontweight="bold")
    f.text(0.07, 0.065, f"Pass 50 → 150: loss {F['train_loss'][49]:.3f} → {F['train_loss'][-1]:.3f}, test error {te[49]:.1f}% → {te[-1]:.1f}%.  "
           "Lower loss ≠ fewer mistakes on new data.", fontsize=16, color=S.NAVY, fontweight="bold")
    save(f, "4-37-loss-vs-error.png")

    W = V["l37_fail"]; st = np.array(W["steps"])
    f = fail_fig("4-37-fail.png", "Squared error on classes learns slowly; cross-entropy pushes hard",
                 "softmax output on the 8×8 digits (no hidden layer), same start, same step 0.5, test on 540 digits",
                 37, ("MSE as the loss", f"{W['mse'][-1] * 100:.1f}%", "test accuracy after 200 steps"),
                 ("Cross-entropy as the loss", f"{W['ce'][-1] * 100:.1f}%", f"after only 10 steps: {W['ce'][0] * 100:.1f}%"),
                 "a sure-and-wrong answer gives MSE\na small push, cross-entropy a big one.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    a.plot(st, np.array(W["ce"]) * 100, "s-", color=S.NAVY, lw=3, ms=9, label="cross-entropy")
    a.plot(st, np.array(W["mse"]) * 100, "o-", color=S.RED, lw=3, ms=9, label="MSE")
    a.set_xscale("log"); a.set_xticks(st, [str(v) for v in st]); a.set_ylim(50, 100)
    a.set_xlabel("gradient steps"); a.set_ylabel("test accuracy (%)"); a.legend(frameon=False, loc="lower right"); a.grid(color=S.LIGHT)
    save(f, "4-37-fail.png")


# ---------------- L38 ----------------
def l38():
    T = N["L38"]["transfer"]
    f = fail_fig("4-38-fail.png", "Reused features lost to plain pixels on these tiny digits",
                 "transfer test: features of a small net trained on digits 0–4, reused to learn digits 5–9 from a few labels (mean of 5 runs)",
                 38, ("Reused features + logistic", f"{T['3']['reuse'] * 100:.1f}%", "3 labelled images per digit"),
                 ("Raw pixels + logistic", f"{T['3']['raw'] * 100:.1f}%", f"with 10 per digit: {T['10']['raw'] * 100:.1f}% vs {T['10']['reuse'] * 100:.1f}%"),
                 "the source net was tiny and saw\nonly 5 digits; transfer pays when\nthe source is big and varied.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62)); xs = np.arange(2); w = 0.35
    a.bar(xs - w / 2, [T["3"]["reuse"] * 100, T["10"]["reuse"] * 100], w, color=S.RED, label="reused features")
    a.bar(xs + w / 2, [T["3"]["raw"] * 100, T["10"]["raw"] * 100], w, color=S.NAVY, label="raw pixels")
    for i, n in enumerate(("3", "10")):
        a.text(i - w / 2, T[n]["reuse"] * 100 + 1, f"{T[n]['reuse'] * 100:.1f}%", ha="center", fontsize=16, color=S.RED, fontweight="bold")
        a.text(i + w / 2, T[n]["raw"] * 100 + 1, f"{T[n]['raw'] * 100:.1f}%", ha="center", fontsize=16, color=S.NAVY, fontweight="bold")
    a.set_xticks(xs, ["3 labelled per digit", "10 labelled per digit"]); a.set_ylim(0, 115); a.set_ylabel("test accuracy on digits 5–9 (%)")
    a.legend(frameon=False, loc="upper left", ncol=2)
    save(f, "4-38-fail.png")


# ---------------- L39 ----------------
def l39():
    C = V["l39_lc"]; s = np.array(C["sizes"])
    f = fig_("More images lift every model; on 1,257 tiny digits the SVM ends best",
             "learning curves on the 8×8 digits: train on 20 … 1,257 images, test on the same 540 (mean of 3 random draws)", 39)
    a = f.add_axes((0.08, 0.14, 0.56, 0.64))
    a.plot(s, np.array(C["mlp"]) * 100, "o-", color=S.RED, lw=3.5, ms=9, label="neural network (MLP, 64 hidden)")
    a.plot(s, np.array(C["svm"]) * 100, "s-", color=S.NAVY, lw=3, ms=9, label="SVM (RBF kernel)")
    a.plot(s, np.array(C["log"]) * 100, "^-", color=S.GREY, lw=3, ms=9, label="logistic regression")
    a.set_xscale("log"); a.set_xticks(s, [f"{v:,}" for v in s]); a.set_ylim(30, 101)
    a.set_xlabel("training images (log scale)"); a.set_ylabel("test accuracy (%)"); a.legend(frameon=False, loc="lower right"); a.grid(color=S.LIGHT)
    rows = [("20 images", C["mlp"][0], C["svm"][0], C["log"][0]), ("1,257 images", C["mlp"][-1], C["svm"][-1], C["log"][-1])]
    y = 0.72
    for name, m_, s_, l_ in rows:
        f.text(0.68, y, name, fontsize=18, color=S.NAVY, fontweight="bold"); y -= 0.05
        f.text(0.68, y, f"network {m_ * 100:.1f}%  SVM {s_ * 100:.1f}%", fontsize=16, color=S.NAVY, family="monospace"); y -= 0.045
        f.text(0.68, y, f"logistic {l_ * 100:.1f}%", fontsize=16, color=S.NAVY, family="monospace"); y -= 0.07
    f.text(0.68, 0.39, "Deep learning wins with LOTS of\nraw data: photos, speech, text\n(millions of examples).", fontsize=16, color=S.RED, fontweight="bold", linespacing=1.4, va="top")
    f.text(0.68, 0.22, "On 1,797 tiny images, a well-\nchosen classic model is as good.", fontsize=16, color=S.NAVY, linespacing=1.4, va="top")
    save(f, "4-39-when-dl.png")

    T = V["l39_fail"]; w_, c_ = T["wine"], T["cancer"]
    f = fail_fig("4-39-fail.png", "A small table of numbers: the network is no better than logistic",
                 f"wine data ({w_['rows']} rows, {w_['cols']} columns) and breast cancer ({c_['rows']} rows, {c_['cols']} columns); 5-fold cross-validated accuracy",
                 39, ("Network on raw wine numbers", f"{w_['mlp_raw'] * 100:.1f}%", f"scaled first: {w_['mlp_scaled'] * 100:.1f}%"),
                 ("Logistic regression (scaled)", f"{w_['logistic'] * 100:.1f}%", f"breast cancer: {c_['logistic'] * 100:.1f}% vs network {c_['mlp_scaled'] * 100:.1f}%"),
                 "few rows, few clean columns: a\nsimple model is as accurate, faster,\nand easy to explain.")
    a = f.add_axes((0.08, 0.14, 0.52, 0.62))
    names = ["logistic\n(scaled)", "tree\n(depth 3)", "network\n(scaled)", "network\n(raw)"]
    keys = ["logistic", "tree", "mlp_scaled", "mlp_raw"]; xs = np.arange(4); w = 0.38
    a.bar(xs - w / 2, [w_[k] * 100 for k in keys], w, color=S.NAVY, label="wine")
    a.bar(xs + w / 2, [c_[k] * 100 for k in keys], w, color=S.NAVY_T, edgecolor=S.NAVY, label="breast cancer")
    for i, k in enumerate(keys):
        a.text(i - w / 2, w_[k] * 100 + 1.2, f"{w_[k] * 100:.0f}", ha="center", fontsize=15, color=S.RED if k == "mlp_raw" else S.NAVY, fontweight="bold")
        a.text(i + w / 2, c_[k] * 100 + 1.2, f"{c_[k] * 100:.0f}", ha="center", fontsize=15, color=S.NAVY)
    a.set_xticks(xs, names); a.set_ylim(0, 112); a.set_ylabel("accuracy (%)"); a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save(f, "4-39-fail.png")


if __name__ == "__main__":
    for w in (sys.argv[1:] or ["l32", "l34", "l35", "l36", "l37", "l38", "l39"]): globals()[w]()
