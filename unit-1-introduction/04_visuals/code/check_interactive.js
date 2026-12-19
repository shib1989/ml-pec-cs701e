// check_interactive.js — runs the page's own maths (between MATH START/END) in node and compares with Python.
// Run: node check_interactive.js   (needs python3 with numpy; prints both and fails on a mismatch)
const fs = require("fs"), path = require("path"), cp = require("child_process");
const html = fs.readFileSync(path.join(__dirname, "..", "1-5-overfit-underfit-interactive.html"), "utf8");
const math = html.slice(html.indexOf("// ---- MATH START"), html.indexOf("// ---- MATH END"));
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "u1_numbers.json"), "utf8")).curve;
const fitDegree = new Function(math + "; return fitDegree;")();
const py = JSON.parse(cp.execFileSync("python3", ["-c", `
import json, numpy as np
C = json.load(open("${path.join(__dirname, "u1_numbers.json")}"))["curve"]
xtr, ytr, xte, yte = (np.array(C[k]) for k in ("xtr", "ytr", "xte", "yte"))
out = {}
for d in (1, 3, 12):
    V = lambda x: np.vander(2 * x - 1, d + 1, increasing=True)
    w = np.linalg.lstsq(V(xtr), ytr, rcond=None)[0]
    out[d] = [float(np.abs(V(xtr) @ w - ytr).mean()), float(np.abs(V(xte) @ w - yte).mean())]
print(json.dumps(out))`]).toString());
let ok = true;
for (const d of [1, 3, 12]) {
  const r = fitDegree(D, d), p = py[d];
  console.log(`degree ${d}: JS train ${r.train.toFixed(4)} test ${r.test.toFixed(4)} | Python train ${p[0].toFixed(4)} test ${p[1].toFixed(4)}`);
  if (Math.abs(r.train - p[0]) > 1e-3 || Math.abs(r.test - p[1]) > 1e-3 * Math.max(1, p[1])) ok = false;
}
console.log(ok ? "MATCH" : "MISMATCH"); process.exit(ok ? 0 : 1);
