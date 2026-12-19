// check_interactive.js: runs the maths block of 4-35-activation-interactive.html and prints it beside Python's numbers.
// Run: node check_interactive.js
const fs = require("fs"), path = require("path");
const html = fs.readFileSync(path.join(__dirname, "..", "4-35-activation-interactive.html"), "utf8");
const block = html.split("// MATH-BEGIN")[1].split("// MATH-END")[0];
const ACT = eval(block + "; ACT");
const PY = JSON.parse(fs.readFileSync(path.join(__dirname, "u4_numbers.json"), "utf8")).L35.vals;
let bad = 0;
for (const z of ["-2.0", "0.0", "1.5"]) {
  const v = Number(z), js = {}, py = PY[z];
  for (const k of ["sig", "dsig", "tanh", "dtanh", "relu", "drelu"]) js[k] = Math.round(ACT[k](v) * 1e4) / 1e4;
  console.log(`z = ${z}  JS ${JSON.stringify(js)}\n         PY ${JSON.stringify(py)}`);
  for (const k in js) if (Math.abs(js[k] - py[k]) > 1e-9) { bad++; console.log("  MISMATCH", k); }
}
console.log(bad ? "FAIL" : "OK: JavaScript matches Python for 3 values of z");
process.exit(bad ? 1 : 0);
