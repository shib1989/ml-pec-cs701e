"""make_interactive.py — writes 5-42-threshold-interactive.html (one self-contained file, no internet).
A slider sets the decision threshold on the 143 real test scores (Breast Cancer Wisconsin, 2-measurement screen,
from u5_numbers.json). It shows the confusion matrix, precision, recall, F1, false-alarm rate and the ROC point.
Check the JavaScript maths with: node check_interactive.js
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(os.path.join(HERE, "u5_numbers.json")))["L42"]
html = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>5-42 Threshold slider · Machine Learning (PEC-CS701E) · SKF</title>
<style>
 body{font-family:Calibri,Arial,sans-serif;margin:24px;color:#111827;max-width:1100px}
 h1{color:#1B2A4A;font-size:28px;margin:0 0 4px} .sub{color:#6B7280;font-size:17px;margin-bottom:18px}
 .row{display:flex;gap:36px;align-items:flex-start;flex-wrap:wrap}
 table.cm{border-collapse:collapse;font-size:18px} table.cm td,table.cm th{padding:10px 14px;text-align:center}
 td.ok{background:#1B2A4A;color:#fff;font-size:34px;font-weight:bold;width:110px}
 td.bad{background:#F2C4C6;color:#CC2027;font-size:34px;font-weight:bold;width:110px}
 td.ok small,td.bad small{display:block;font-size:14px;font-weight:normal}
 th{color:#1B2A4A} .m{font-size:22px;margin:8px 0;color:#1B2A4A} .m b{color:#CC2027}
 input[type=range]{width:420px;accent-color:#CC2027} .t{font-size:26px;font-weight:bold;color:#1B2A4A}
 .foot{color:#6B7280;font-size:14px;margin-top:22px}
</style></head><body>
<h1>Slide the threshold: catch more, or alarm less?</h1>
<div class="sub">143 real test patients, Breast Cancer Wisconsin (UCI via scikit-learn, CC BY 4.0). Model: logistic regression on 2 measurements (mean texture, mean compactness). Score &ge; t &rarr; "malignant".</div>
<div class="t">threshold t = <span id="tv">0.50</span></div>
<input id="t" type="range" min="0" max="1" step="0.01" value="0.5">
<div class="row" style="margin-top:18px">
 <table class="cm"><tr><th></th><th>says malignant</th><th>says benign</th></tr>
  <tr><th>truly malignant</th><td class="ok"><span id="tp"></span><small>caught (TP)</small></td><td class="bad"><span id="fn"></span><small>missed (FN)</small></td></tr>
  <tr><th>truly benign</th><td class="bad"><span id="fp"></span><small>false alarm (FP)</small></td><td class="ok"><span id="tn"></span><small>rightly cleared (TN)</small></td></tr></table>
 <div><div class="m">precision = TP &divide; (TP + FP) = <b id="prec"></b></div>
  <div class="m">recall = TP &divide; (TP + FN) = <b id="rec"></b></div>
  <div class="m">F1 = 2PR &divide; (P + R) = <b id="f1"></b></div>
  <div class="m">false-alarm rate = FP &divide; (FP + TN) = <b id="fpr"></b></div>
  <div class="m">accuracy = <b id="acc"></b></div></div>
 <canvas id="roc" width="360" height="360"></canvas>
</div>
<div class="foot">Machine Learning (PEC-CS701E) &middot; Unit 5 &middot; Lecture 42 &middot; SKF &middot; Shibdas Bhattacharya, Assistant Professor. Same numbers as the Python notebook and slides.</div>
<script id="calc">
const SCORES = __SCORES__;
const LABELS = __LABELS__;
function metricsAt(t) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < SCORES.length; i++) {
    const p = SCORES[i] >= t ? 1 : 0, y = LABELS[i];
    if (p && y) tp++; else if (p && !y) fp++; else if (!p && y) fn++; else tn++;
  }
  const prec = tp + fp ? tp / (tp + fp) : null, rec = tp / (tp + fn), fpr = fp / (fp + tn);
  const f1 = prec && rec ? 2 * prec * rec / (prec + rec) : 0;
  return { tp, fp, fn, tn, prec, rec, fpr, f1, acc: (tp + tn) / SCORES.length };
}
function rocPoints() {
  const ts = [Infinity, ...Array.from(new Set(SCORES)).sort((a, b) => b - a)];
  return ts.map((t) => { const m = metricsAt(t); return [m.fpr, m.rec]; });
}
</script>
<script>
const f3 = (v) => v === null ? "n/a" : v.toFixed(3);
const cv = document.getElementById("roc"), cx = cv.getContext("2d"), R = rocPoints();
function draw(m) {
  const W = 360, P = 40, S = W - 2 * P, X = (v) => P + v * S, Y = (v) => W - P - v * S;
  cx.clearRect(0, 0, W, W); cx.strokeStyle = "#9CA3AF"; cx.setLineDash([6, 6]); cx.beginPath(); cx.moveTo(X(0), Y(0)); cx.lineTo(X(1), Y(1)); cx.stroke();
  cx.setLineDash([]); cx.strokeStyle = "#6B7280"; cx.strokeRect(X(0), Y(1), S, S);
  cx.strokeStyle = "#1B2A4A"; cx.lineWidth = 3; cx.beginPath(); R.forEach(([a, b], i) => i ? cx.lineTo(X(a), Y(b)) : cx.moveTo(X(a), Y(b))); cx.stroke();
  cx.fillStyle = "#CC2027"; cx.beginPath(); cx.arc(X(m.fpr), Y(m.rec), 8, 0, 7); cx.fill();
  cx.fillStyle = "#1B2A4A"; cx.font = "15px Calibri, Arial"; cx.fillText("false-alarm rate", P + 100, W - 10);
  cx.save(); cx.translate(14, W / 2 + 20); cx.rotate(-Math.PI / 2); cx.fillText("recall", 0, 0); cx.restore();
  cx.fillText("ROC curve (AUC __AUC__)", P + 70, 24);
}
function update() {
  const t = +document.getElementById("t").value, m = metricsAt(t);
  document.getElementById("tv").textContent = t.toFixed(2);
  for (const k of ["tp", "fp", "fn", "tn"]) document.getElementById(k).textContent = m[k];
  for (const k of ["prec", "rec", "f1", "fpr", "acc"]) document.getElementById(k).textContent = f3(m[k]);
  draw(m);
}
document.getElementById("t").addEventListener("input", update); update();
</script></body></html>
"""
html = html.replace("__SCORES__", json.dumps(L["scores"])).replace("__LABELS__", json.dumps(L["labels"])).replace("__AUC__", f"{L['auc']:.3f}")
out = os.path.normpath(os.path.join(HERE, "..", "5-42-threshold-interactive.html"))
open(out, "w").write(html); print("wrote", out)
