// check_interactive.js — run the HTML's own maths in node and compare with Python's numbers (u5_numbers.json).
// Run: node check_interactive.js
const fs = require("fs"), path = require("path");
const html = fs.readFileSync(path.join(__dirname, "..", "5-42-threshold-interactive.html"), "utf8");
const calc = html.match(/<script id="calc">([\s\S]*?)<\/script>/)[1];
const { metricsAt, rocPoints } = new Function(calc + "; return { metricsAt, rocPoints };")();
const N = JSON.parse(fs.readFileSync(path.join(__dirname, "u5_numbers.json"))).L42;
let ok = true;
for (const t of ["0.3", "0.5", "0.7"]) {
  const js = metricsAt(+t), py = N.thr[t];
  const r = (v) => Math.round(v * 1000) / 1000;
  const same = js.tp === py.tp && js.fp === py.fp && js.fn === py.fn && js.tn === py.tn && r(js.prec) === py.prec && r(js.rec) === py.rec && r(js.fpr) === py.fpr;
  ok = ok && same;
  console.log(`t=${t}  JS: TP ${js.tp} FP ${js.fp} FN ${js.fn} TN ${js.tn} P ${r(js.prec)} R ${r(js.rec)} FPR ${r(js.fpr)}`);
  console.log(`        Py: TP ${py.tp} FP ${py.fp} FN ${py.fn} TN ${py.tn} P ${py.prec} R ${py.rec} FPR ${py.fpr}  ${same ? "SAME" : "DIFFERENT"}`);
}
// AUC from the JS ROC points (trapezium rule) vs Python
const R = rocPoints(); let auc = 0;
for (let i = 1; i < R.length; i++) auc += (R[i][0] - R[i - 1][0]) * (R[i][1] + R[i - 1][1]) / 2;
console.log(`AUC JS ${auc.toFixed(3)}  Py ${N.auc}`);
ok = ok && Math.abs(auc - N.auc) < 0.0015;
if (!ok) { console.log("MISMATCH"); process.exit(1); } else console.log("ALL MATCH");
