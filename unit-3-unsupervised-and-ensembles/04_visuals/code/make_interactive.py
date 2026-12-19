"""make_interactive.py — writes 3-25-pca-interactive.html (Machine Learning PEC-CS701E, Unit 3, Lecture 25).

One slider: the angle of a line through the middle of 6 standardised iris flowers (the Lecture 25 example).
The page draws each flower's shadow on the line and shows the spread of the shadows and the % of spread kept.
Self-contained: no internet, no libraries. Then checks the page's JavaScript maths against numpy for 3 angles
(runs the same JS function with node and prints both).
Run: python3 make_interactive.py
"""
import json, os, math, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "u3_numbers.json")))["L25"]
X = np.array(N["X"], float); Z = (X - X.mean(0)) / X.std(0)

JS_MATH = """
function spread(Z, deg) {            // variance (divide by n) of the shadows on a line at angle deg
  const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t);
  const p = Z.map(z => z[0] * c + z[1] * s);
  const m = p.reduce((a, b) => a + b, 0) / p.length;
  return p.reduce((a, b) => a + (b - m) * (b - m), 0) / p.length;
}
"""

HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>3-25 PCA interactive: rotate the line</title>
<style>
 body { font-family: Calibri, Inter, Arial, sans-serif; margin: 0; background: #fff; color: #111827; }
 header { background: #1B2A4A; color: #fff; padding: 14px 28px; }
 header h1 { margin: 0; font-size: 26px; } header p { margin: 4px 0 0; font-size: 16px; color: #C9D1E3; }
 main { display: flex; gap: 28px; padding: 20px 28px; flex-wrap: wrap; }
 .panel { flex: 1; min-width: 320px; }
 .big { font-size: 30px; font-weight: bold; color: #1B2A4A; }
 .red { color: #CC2027; } .grey { color: #6B7280; font-size: 15px; }
 input[type=range] { width: 100%; accent-color: #CC2027; height: 28px; }
 table { border-collapse: collapse; font-family: "Courier New", monospace; font-size: 17px; margin-top: 10px; }
 td, th { padding: 3px 12px; border-bottom: 1px solid #D1D5DB; text-align: right; }
 th { color: #1B2A4A; } footer { padding: 8px 28px; color: #6B7280; font-size: 13px; border-top: 3px solid #CC2027; }
 button { font-size: 16px; padding: 6px 14px; margin: 6px 6px 0 0; border: 0; border-radius: 6px; background: #1B2A4A; color: #fff; cursor: pointer; }
</style></head>
<body>
<header><h1>Rotate the line: how much of the spread does one number keep?</h1>
<p>6 iris flowers (sepal length, petal length), standardised. Drag the slider. Each red dot is a flower's shadow on the line.</p></header>
<main>
 <div class="panel"><canvas id="cv" width="560" height="560" style="max-width:100%;border:1px solid #D1D5DB"></canvas></div>
 <div class="panel">
  <div class="big">angle: <span id="deg">30</span>°</div>
  <input id="sl" type="range" min="0" max="180" step="1" value="30">
  <div><button data-a="0">0°</button><button data-a="45">45°</button><button data-a="90">90°</button><button data-a="135">135°</button></div>
  <p class="big">spread of shadows: <span id="sp"></span></p>
  <p class="big">kept: <span id="kp"></span> <span class="grey">(spread ÷ 2, the total spread)</span></p>
  <p id="msg" class="big red"></p>
  <canvas id="cu" width="520" height="200" style="max-width:100%"></canvas>
  <p class="grey">Curve: spread for every angle. The red dot is your angle. The top of the curve is the first principal component.</p>
  <table id="tb"><tr><th>flower</th><th>z sepal</th><th>z petal</th><th>shadow</th></tr></table>
 </div>
</main>
<footer>Machine Learning (PEC-CS701E) · Unit 3 · Lecture 25 · SKF · Data: Iris, R. A. Fisher (1936), UCI via scikit-learn, CC BY 4.0 · file 3-25-pca-interactive.html</footer>
<script>
const Z = __Z__;
__JS__
const cv = document.getElementById("cv"), g = cv.getContext("2d"), cu = document.getElementById("cu"), h = cu.getContext("2d");
const S = 100, O = 280;                         // 1 unit = 100 px, centre at (280, 280)
const px = (x, y) => [O + x * S, O - y * S];
function draw(deg) {
  const t = deg * Math.PI / 180, c = Math.cos(t), s = Math.sin(t), sp = spread(Z, deg);
  g.clearRect(0, 0, 560, 560);
  g.strokeStyle = "#E5E7EB"; g.lineWidth = 1;
  for (let k = -2; k <= 2; k++) { g.beginPath(); g.moveTo(...px(k, -2.7)); g.lineTo(...px(k, 2.7)); g.stroke(); g.beginPath(); g.moveTo(...px(-2.7, k)); g.lineTo(...px(2.7, k)); g.stroke(); }
  g.fillStyle = "#6B7280"; g.font = "16px Calibri, Arial"; g.fillText("z sepal →", 450, 300); g.fillText("z petal ↑", 290, 20);
  g.strokeStyle = "#CC2027"; g.lineWidth = 3; g.beginPath(); g.moveTo(...px(-2.8 * c, -2.8 * s)); g.lineTo(...px(2.8 * c, 2.8 * s)); g.stroke();
  const rows = [];
  Z.forEach((z, i) => {
    const p = z[0] * c + z[1] * s, sx = p * c, sy = p * s;
    g.setLineDash([5, 4]); g.strokeStyle = "#6B7280"; g.lineWidth = 1.2; g.beginPath(); g.moveTo(...px(z[0], z[1])); g.lineTo(...px(sx, sy)); g.stroke(); g.setLineDash([]);
    g.fillStyle = "#CC2027"; g.beginPath(); g.arc(...px(sx, sy), 6, 0, 7); g.fill();
    g.fillStyle = "#1B2A4A"; g.beginPath(); g.arc(...px(z[0], z[1]), 11, 0, 7); g.fill();
    g.fillStyle = "#1B2A4A"; g.font = "bold 18px Calibri, Arial"; g.fillText(String(i + 1), px(z[0], z[1])[0] + 14, px(z[0], z[1])[1] - 8);
    rows.push(`<tr><td>${i + 1}</td><td>${z[0].toFixed(3)}</td><td>${z[1].toFixed(3)}</td><td>${p.toFixed(3)}</td></tr>`);
  });
  document.getElementById("tb").innerHTML = "<tr><th>flower</th><th>z sepal</th><th>z petal</th><th>shadow</th></tr>" + rows.join("");
  document.getElementById("deg").textContent = deg;
  document.getElementById("sp").textContent = sp.toFixed(3);
  document.getElementById("kp").textContent = (sp / 2 * 100).toFixed(1) + "%";
  document.getElementById("msg").textContent = deg === 45 ? "Best line: the first principal component." : (deg === 135 ? "Worst line: the short axis." : "");
  h.clearRect(0, 0, 520, 200); h.strokeStyle = "#4A5A7A"; h.lineWidth = 2.5; h.beginPath();
  for (let d = 0; d <= 180; d++) { const x = 30 + d * 2.6, y = 180 - spread(Z, d) * 85; d ? h.lineTo(x, y) : h.moveTo(x, y); }
  h.stroke(); h.fillStyle = "#CC2027"; h.beginPath(); h.arc(30 + deg * 2.6, 180 - sp * 85, 7, 0, 7); h.fill();
  h.fillStyle = "#6B7280"; h.font = "14px Calibri, Arial"; [0, 45, 90, 135, 180].forEach(d => h.fillText(d + "°", 22 + d * 2.6, 198));
}
const sl = document.getElementById("sl");
sl.addEventListener("input", () => draw(+sl.value));
document.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { sl.value = b.dataset.a; draw(+b.dataset.a); }));
draw(30);
</script></body></html>
"""

zjson = json.dumps([[float(a), float(b)] for a, b in Z])
html = HTML.replace("__Z__", zjson).replace("__JS__", JS_MATH)
out = os.path.join(OUT, "3-25-pca-interactive.html"); open(out, "w").write(html); print("wrote", out)

# ---- check the JavaScript maths against numpy for 3 angles ----
angles = [30, 45, 135]
js = f"const Z = {zjson};\n{JS_MATH}\nconsole.log(JSON.stringify([{', '.join(f'spread(Z, {a})' for a in angles)}]));"
res = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
for a, j in zip(angles, res):
    t = math.radians(a); py = float((Z @ np.array([math.cos(t), math.sin(t)])).var())
    print(f"angle {a:>3}°: JavaScript {j:.6f}   numpy {py:.6f}   kept {j / 2 * 100:.1f}%")
    assert abs(j - py) < 1e-9
assert abs(res[1] - N["lam"][0]) < 1e-4 and abs(res[2] - N["lam"][1]) < 1e-4
print("JS matches numpy for all 3 angles")
