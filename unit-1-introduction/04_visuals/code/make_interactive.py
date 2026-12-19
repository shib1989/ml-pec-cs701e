"""make_interactive.py — writes 1-5-overfit-underfit-interactive.html (Unit 1, Lecture 5).
Self-contained: no internet, no libraries. The 30 points come from u1_numbers.json (example curve
y = sin(2*pi*x) + noise, made by u1_numbers.py, seed 0). The page fits a polynomial of degree 1..12 by
least squares (Householder QR, the same problem numpy's lstsq solves) and shows train and test error.
Run: python3 make_interactive.py   then   node check_interactive.js   (compares JS and Python)"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
C = json.load(open(os.path.join(HERE, "u1_numbers.json")))["curve"]
DATA = json.dumps({k: C[k] for k in ("xtr", "ytr", "xte", "yte")})

MATH = r"""
// ---- MATH START (checked against Python by check_interactive.js) ----
function vander(xs, d) { return xs.map(x => { const t = 2 * x - 1, r = []; let p = 1; for (let j = 0; j <= d; j++) { r.push(p); p *= t; } return r; }); }
function lstsq(A, b) {            // Householder QR least squares: minimise |A w - b|
  const m = A.length, n = A[0].length, R = A.map(r => r.slice()), y = b.slice();
  for (let k = 0; k < n; k++) {
    let norm = 0; for (let i = k; i < m; i++) norm += R[i][k] * R[i][k]; norm = Math.sqrt(norm);
    if (norm === 0) continue;
    const alpha = R[k][k] > 0 ? -norm : norm, v = new Array(m).fill(0);
    for (let i = k; i < m; i++) v[i] = R[i][k]; v[k] -= alpha;
    let vv = 0; for (let i = k; i < m; i++) vv += v[i] * v[i]; if (vv === 0) continue;
    for (let j = k; j < n; j++) { let s = 0; for (let i = k; i < m; i++) s += v[i] * R[i][j]; s = 2 * s / vv; for (let i = k; i < m; i++) R[i][j] -= s * v[i]; }
    let s = 0; for (let i = k; i < m; i++) s += v[i] * y[i]; s = 2 * s / vv; for (let i = k; i < m; i++) y[i] -= s * v[i];
  }
  const w = new Array(n).fill(0);
  for (let k = n - 1; k >= 0; k--) { let s = y[k]; for (let j = k + 1; j < n; j++) s -= R[k][j] * w[j]; w[k] = s / R[k][k]; }
  return w;
}
function predict(w, xs) { return vander(xs, w.length - 1).map(r => r.reduce((a, v, j) => a + v * w[j], 0)); }
function meanAbs(p, y) { return p.reduce((a, v, i) => a + Math.abs(v - y[i]), 0) / y.length; }
function fitDegree(D, d) { const w = lstsq(vander(D.xtr, d), D.ytr); return { w, train: meanAbs(predict(w, D.xtr), D.ytr), test: meanAbs(predict(w, D.xte), D.yte) }; }
// ---- MATH END ----
"""

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Overfit or underfit? Drag the degree (ML Unit 1, Lecture 5)</title>
<style>
 body{font-family:Calibri,Arial,sans-serif;margin:0;background:#fff;color:#111827}
 header{background:#1B2A4A;color:#fff;padding:14px 28px}
 header h1{margin:0;font-size:28px} header p{margin:4px 0 0;font-size:17px;color:#C9D1E3}
 main{padding:18px 28px;max-width:1300px}
 .row{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start}
 label{font-size:24px;font-weight:bold;color:#1B2A4A}
 input[type=range]{width:420px;accent-color:#CC2027;vertical-align:middle}
 .big{font-size:26px;font-weight:bold;color:#1B2A4A;margin:10px 0}
 .verdict{font-size:24px;font-weight:bold}
 canvas{border:1px solid #D1D5DB;border-radius:6px}
 .note{font-size:16px;color:#6B7280;max-width:1200px}
 footer{font-size:14px;color:#6B7280;padding:10px 28px;border-top:2px solid #CC2027}
</style></head><body>
<header><h1>Too simple, just right, or memorising? Drag the degree.</h1>
<p>underfitting · good fit · overfitting — polynomial degree 1 to 12 on 15 training points; checked on 15 test points</p></header>
<main>
<div class="row"><div>
 <label for="deg">Polynomial degree: <span id="dv">3</span></label><br>
 <input id="deg" type="range" min="1" max="12" step="1" value="3">
 <div class="big">train miss <span id="tr"></span> &nbsp; test miss <span id="te"></span></div>
 <div class="verdict" id="vd"></div>
</div></div>
<div class="row">
 <canvas id="fit" width="700" height="440"></canvas>
 <canvas id="err" width="500" height="440"></canvas>
</div>
<p class="note">Navy dots: training points (the curve learns from these). White dots with amber ring: test points (never used for learning).
Red curve: the best polynomial of the chosen degree (least squares). "Miss" = average distance |y − ŷ| between a point and the curve.
Right: both misses for every degree, on a log scale (each grid step is ×10). Example data: y = sin(2πx) plus noise, made up for teaching (seed 0), the same numbers as the Lecture 5 slides.</p>
</main>
<footer>Machine Learning (PEC-CS701E) · Unit 1 · Lecture 5 · SKF · file 1-5-overfit-underfit-interactive.html · works offline</footer>
<script>
const D = __DATA__;
__MATH__
const NAVY = "#1B2A4A", RED = "#CC2027", AMBER = "#D97706", GREY = "#6B7280";
const ALL = []; for (let d = 1; d <= 12; d++) ALL.push(fitDegree(D, d));
const best = ALL.reduce((b, r, i) => r.test < ALL[b].test ? i : b, 0) + 1;
function axes(g, W, H, m, xl, yl) {
  g.strokeStyle = GREY; g.lineWidth = 1.5; g.beginPath(); g.moveTo(m, 20); g.lineTo(m, H - m); g.lineTo(W - 15, H - m); g.stroke();
  g.fillStyle = NAVY; g.font = "18px Calibri, Arial"; g.textAlign = "center"; g.fillText(xl, (W + m) / 2, H - 12);
  g.save(); g.translate(18, H / 2); g.rotate(-Math.PI / 2); g.fillText(yl, 0, 0); g.restore();
}
function drawFit(d) {
  const c = document.getElementById("fit"), g = c.getContext("2d"), W = c.width, H = c.height, m = 60;
  g.clearRect(0, 0, W, H); axes(g, W, H, m, "x", "y");
  const X = x => m + x * (W - m - 25), Y = y => 20 + (2 - y) / 4 * (H - m - 20);
  g.font = "15px Calibri, Arial"; g.fillStyle = GREY; g.textAlign = "right";
  for (const v of [-2, -1, 0, 1, 2]) g.fillText(v, m - 8, Y(v) + 5);
  g.textAlign = "center"; for (const v of [0, 0.25, 0.5, 0.75, 1]) g.fillText(v, X(v), H - m + 20);
  const xs = []; for (let i = 0; i <= 400; i++) xs.push(i / 400);
  const ys = predict(ALL[d - 1].w, xs);
  g.save(); g.beginPath(); g.rect(m, 20, W - m - 15, H - m - 20); g.clip();
  g.strokeStyle = RED; g.lineWidth = 3.5; g.beginPath(); xs.forEach((x, i) => i ? g.lineTo(X(x), Y(ys[i])) : g.moveTo(X(x), Y(ys[i]))); g.stroke(); g.restore();
  D.xte.forEach((x, i) => { g.beginPath(); g.arc(X(x), Y(D.yte[i]), 7, 0, 7); g.fillStyle = "#fff"; g.fill(); g.lineWidth = 2.5; g.strokeStyle = AMBER; g.stroke(); });
  D.xtr.forEach((x, i) => { g.beginPath(); g.arc(X(x), Y(D.ytr[i]), 7, 0, 7); g.fillStyle = NAVY; g.fill(); });
}
function drawErr(d) {
  const c = document.getElementById("err"), g = c.getContext("2d"), W = c.width, H = c.height, m = 60;
  g.clearRect(0, 0, W, H); axes(g, W, H, m, "degree", "average miss (log scale)");
  const lo = -2, hi = 1.2, X = k => m + 15 + (k - 1) / 11 * (W - m - 45), Y = v => 20 + (hi - Math.log10(v)) / (hi - lo) * (H - m - 20);
  g.font = "15px Calibri, Arial"; g.fillStyle = GREY; g.textAlign = "right";
  for (const v of [0.01, 0.1, 1, 10]) g.fillText(v, m - 8, Y(v) + 5);
  g.textAlign = "center"; for (let k = 1; k <= 12; k++) g.fillText(k, X(k), H - m + 20);
  g.strokeStyle = RED; g.lineWidth = 2; g.beginPath(); g.moveTo(X(d), 20); g.lineTo(X(d), H - m); g.stroke();
  for (const [key, col] of [["train", NAVY], ["test", AMBER]]) {
    g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 3; g.beginPath();
    ALL.forEach((r, i) => i ? g.lineTo(X(i + 1), Y(r[key])) : g.moveTo(X(i + 1), Y(r[key]))); g.stroke();
    ALL.forEach((r, i) => { g.beginPath(); g.arc(X(i + 1), Y(r[key]), 5, 0, 7); g.fill(); });
  }
  g.font = "17px Calibri, Arial"; g.textAlign = "left"; g.fillStyle = NAVY; g.fillText("● train miss", m + 20, 40); g.fillStyle = AMBER; g.fillText("● test miss", m + 20, 62);
}
function update() {
  const d = +document.getElementById("deg").value, r = ALL[d - 1];
  document.getElementById("dv").textContent = d;
  document.getElementById("tr").textContent = r.train.toFixed(3);
  document.getElementById("te").textContent = r.test.toFixed(3);
  const v = document.getElementById("vd");
  if (d <= 2) { v.textContent = "Underfitting: too simple, misses the wave (both misses high)."; v.style.color = RED; }
  else if (r.test > 3 * ALL[best - 1].test) { v.textContent = "Overfitting: hugs the training dots, wild on test points."; v.style.color = RED; }
  else { v.textContent = "Good fit: follows the wave. Lowest test miss is at degree " + best + "."; v.style.color = NAVY; }
  drawFit(d); drawErr(d);
}
document.getElementById("deg").addEventListener("input", update); update();
</script></body></html>
"""
out = HTML.replace("__DATA__", DATA).replace("__MATH__", MATH)
dst = os.path.normpath(os.path.join(HERE, "..", "1-5-overfit-underfit-interactive.html"))
open(dst, "w").write(out); print("wrote", dst)
