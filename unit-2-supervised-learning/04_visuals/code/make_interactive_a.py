"""make_interactive_a.py — writes 2-12-logistic-boundary-interactive.html (Unit 2, Lecture 12) and checks its maths.

The page: 40 real tumours (breast cancer data, mean radius and mean texture, both scaled), a slider for C
(0.01 to 100, log scale). For each C the page fits L2-penalised logistic regression itself (Newton's method,
the same objective as scikit-learn: C x sum of log losses + half the squared weights, bias not penalised) and
redraws the boundary, the shading (chance of malignant), the two weights and the accuracy.
Self-contained: no internet, no libraries. Data and the 5 reference fits come from numbers_a.json.

Run: python3 make_interactive_a.py        (writes the HTML, then runs its JavaScript in node for C = 0.01, 1, 100
                                            and prints JS next to scikit-learn; stops if they differ by > 0.002)
"""
import json, os, re, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.normpath(os.path.join(HERE, ".."))
N = json.load(open(os.path.join(HERE, "numbers_a.json")))["L12"]
S = N["sample"]
DATA = dict(r=S["radius"], t=S["texture"], y=S["y"], mu=S["mu"], sd=S["sd"])

HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>2-12 Logistic regression: slide C, watch the boundary</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{font-family:Calibri,"Segoe UI",Arial,sans-serif;margin:0;background:#fff;color:#111827}
 header{background:#1B2A4A;color:#fff;padding:14px 24px}
 header h1{margin:0;font-size:26px} header p{margin:4px 0 0;font-size:16px;color:#C9D1E3}
 main{display:flex;flex-wrap:wrap;gap:24px;padding:20px 24px}
 #plot{border:1px solid #D1D5DB;border-radius:8px}
 .side{flex:1;min-width:320px;max-width:520px}
 .big{font-size:22px;font-weight:bold;color:#1B2A4A;margin:4px 0 10px}
 input[type=range]{width:100%;accent-color:#CC2027;height:28px}
 table{border-collapse:collapse;font-size:19px;width:100%;margin-top:10px}
 td{padding:6px 4px;border-bottom:1px solid #E5E7EB} td.v{text-align:right;font-family:"Courier New",monospace;font-weight:bold;color:#1B2A4A}
 .note{font-size:17px;line-height:1.45;color:#374151;margin-top:14px}
 .bar{height:18px;background:#1B2A4A;border-radius:3px;display:inline-block;vertical-align:middle}
 .legend span{display:inline-block;margin-right:16px;font-size:16px}
 footer{font-size:13px;color:#6B7280;padding:6px 24px 16px}
 button{font-size:16px;margin:6px 6px 0 0;padding:4px 12px;border:1px solid #1B2A4A;background:#fff;color:#1B2A4A;border-radius:6px;cursor:pointer}
</style></head>
<body>
<header><h1>Slide C and watch the boundary turn</h1>
<p>Logistic regression on 40 real tumours · two features: mean radius and mean texture (both scaled) · Machine Learning (PEC-CS701E) · Unit 2 · Lecture 12</p></header>
<main>
 <canvas id="plot" width="620" height="620"></canvas>
 <div class="side">
  <div class="big">C = <span id="cval"></span></div>
  <input id="c" type="range" min="-2" max="2" step="0.05" value="-1" aria-label="log10 of C">
  <div style="display:flex;justify-content:space-between;font-size:15px;color:#6B7280"><span>0.01 (strong penalty)</span><span>1</span><span>100 (weak penalty)</span></div>
  <div><button data-c="-2">C = 0.01</button><button data-c="0">C = 1</button><button data-c="2">C = 100</button></div>
  <table>
   <tr><td>weight on radius, w₁</td><td class="v" id="w1"></td></tr>
   <tr><td colspan="2"><span class="bar" id="b1"></span></td></tr>
   <tr><td>weight on texture, w₂</td><td class="v" id="w2"></td></tr>
   <tr><td colspan="2"><span class="bar" id="b2"></span></td></tr>
   <tr><td>bias b</td><td class="v" id="b"></td></tr>
   <tr><td>right on the 40 tumours</td><td class="v" id="acc"></td></tr>
  </table>
  <div class="legend" style="margin-top:12px"><span style="color:#1B2A4A">● benign (0)</span><span style="color:#CC2027">▲ malignant (1)</span><span>— boundary, p = 0.5</span></div>
  <div class="note"><b>What to notice.</b> Small C = strong penalty: the weights stay small, the shading is pale (the model is unsure) and some tumours are on the wrong side.
  Big C = weak penalty: the weights grow, the shading turns sharp and the line fits these 40 points tightly.
  C is the inverse of the penalty strength.</div>
 </div>
</main>
<footer>Data: Breast Cancer Wisconsin (Diagnostic), UCI via scikit-learn, CC BY 4.0 (40 of the 569 tumours, picked with a fixed random seed).
The page fits the model itself: C × (sum of log losses) + ½(w₁² + w₂²), bias not penalised, Newton's method. Same answers as scikit-learn's LogisticRegression.</footer>
<script>
const D = __DATA__;
// FIT-START
function prep(D){ const X=[]; for(let i=0;i<D.r.length;i++){ X.push([(D.r[i]-D.mu[0])/D.sd[0], (D.t[i]-D.mu[1])/D.sd[1]]); } return X; }
function fit(X, y, C){
  let w=[0,0,0];                                   // b, w1, w2
  for(let it=0; it<100; it++){
    const g=[0,0,0], H=[[0,0,0],[0,0,0],[0,0,0]];
    for(let i=0;i<X.length;i++){
      const a=[1,X[i][0],X[i][1]], z=w[0]+w[1]*a[1]+w[2]*a[2], p=1/(1+Math.exp(-z)), s=p*(1-p);
      for(let j=0;j<3;j++){ g[j]+=C*(p-y[i])*a[j]; for(let k=0;k<3;k++) H[j][k]+=C*s*a[j]*a[k]; }
    }
    g[1]+=w[1]; g[2]+=w[2]; H[1][1]+=1; H[2][2]+=1;  // penalty on the weights only
    const d=solve3(H,g); w=[w[0]-d[0], w[1]-d[1], w[2]-d[2]];
    if(Math.abs(d[0])+Math.abs(d[1])+Math.abs(d[2])<1e-12) break;
  }
  let right=0; for(let i=0;i<X.length;i++){ const z=w[0]+w[1]*X[i][0]+w[2]*X[i][1]; if((z>=0?1:0)===y[i]) right++; }
  return {b:w[0], w1:w[1], w2:w[2], acc:right/X.length};
}
function solve3(A,b){
  const M=A.map((r,i)=>[...r,b[i]]);
  for(let c=0;c<3;c++){ let p=c; for(let r=c+1;r<3;r++) if(Math.abs(M[r][c])>Math.abs(M[p][c])) p=r; [M[c],M[p]]=[M[p],M[c]];
    for(let r=0;r<3;r++){ if(r===c) continue; const f=M[r][c]/M[c][c]; for(let k=c;k<4;k++) M[r][k]-=f*M[c][k]; } }
  return [M[0][3]/M[0][0], M[1][3]/M[1][1], M[2][3]/M[2][2]];
}
// FIT-END
if (typeof document !== "undefined") {
  const X=prep(D), cv=document.getElementById("plot"), ctx=cv.getContext("2d"), L=-2.6, R=3.2, W=cv.width, Hh=cv.height, pad=46;
  const sx=v=>pad+(v-L)/(R-L)*(W-pad-10), sy=v=>Hh-pad-(v-L)/(R-L)*(Hh-pad-10);
  function draw(lc){
    const C=Math.pow(10,lc), m=fit(X,D.y,C);
    document.getElementById("cval").textContent = C>=10? C.toFixed(0) : C>=1? C.toFixed(1) : C.toFixed(C<0.1?3:2);
    document.getElementById("w1").textContent=m.w1.toFixed(3); document.getElementById("w2").textContent=m.w2.toFixed(3);
    document.getElementById("b").textContent=m.b.toFixed(3); document.getElementById("acc").textContent=(100*m.acc).toFixed(1)+"%";
    document.getElementById("b1").style.width=Math.min(100,Math.abs(m.w1)*8)+"%"; document.getElementById("b2").style.width=Math.min(100,Math.abs(m.w2)*8)+"%";
    ctx.clearRect(0,0,W,Hh);
    const n=62; for(let i=0;i<n;i++) for(let j=0;j<n;j++){
      const x=L+(i+0.5)*(R-L)/n, y=L+(j+0.5)*(R-L)/n, p=1/(1+Math.exp(-(m.b+m.w1*x+m.w2*y)));
      ctx.fillStyle = p>=0.5 ? `rgba(204,32,39,${(p-0.5)*0.7})` : `rgba(27,42,74,${(0.5-p)*0.6})`;
      ctx.fillRect(sx(x-(R-L)/n/2), sy(y+(R-L)/n/2), (W-pad-10)/n+1, (Hh-pad-10)/n+1); }
    ctx.strokeStyle="#9CA3AF"; ctx.lineWidth=1; ctx.strokeRect(pad,10,W-pad-10,Hh-pad-10);
    ctx.fillStyle="#1B2A4A"; ctx.font="16px Calibri, Arial"; ctx.textAlign="center";
    for(let v=-2; v<=3; v++){ ctx.fillText(v, sx(v), Hh-pad+20); ctx.save(); ctx.textAlign="right"; ctx.fillText(v, pad-8, sy(v)+5); ctx.restore(); }
    ctx.font="18px Calibri, Arial"; ctx.fillText("mean radius (scaled: 0 = average)", (W+pad)/2, Hh-6);
    ctx.save(); ctx.translate(16,(Hh-pad)/2); ctx.rotate(-Math.PI/2); ctx.fillText("mean texture (scaled)",0,0); ctx.restore();
    ctx.save(); ctx.beginPath(); ctx.rect(pad,10,W-pad-10,Hh-pad-10); ctx.clip();
    ctx.strokeStyle="#1B2A4A"; ctx.lineWidth=4; ctx.beginPath(); ctx.moveTo(sx(L), sy(-(m.b+m.w1*L)/m.w2)); ctx.lineTo(sx(R), sy(-(m.b+m.w1*R)/m.w2)); ctx.stroke(); ctx.restore();
    for(let i=0;i<X.length;i++){ const x=sx(X[i][0]), y=sy(X[i][1]); ctx.lineWidth=1.5; ctx.strokeStyle="#fff";
      if(D.y[i]===1){ ctx.fillStyle="#CC2027"; ctx.beginPath(); ctx.moveTo(x,y-9); ctx.lineTo(x+8,y+6); ctx.lineTo(x-8,y+6); ctx.closePath(); ctx.fill(); ctx.stroke(); }
      else { ctx.fillStyle="#1B2A4A"; ctx.beginPath(); ctx.arc(x,y,7,0,2*Math.PI); ctx.fill(); ctx.stroke(); } }
  }
  const sl=document.getElementById("c"); sl.addEventListener("input",()=>draw(+sl.value));
  document.querySelectorAll("button").forEach(b=>b.addEventListener("click",()=>{ sl.value=b.dataset.c; draw(+b.dataset.c); }));
  draw(+sl.value);
}
if (typeof module !== "undefined") module.exports = { prep, fit, D };
</script>
</body></html>
"""

html = HTML.replace("__DATA__", json.dumps(DATA))
out = os.path.join(OUT, "2-12-logistic-boundary-interactive.html"); open(out, "w").write(html); print("wrote", out)

# ---- check the page's JavaScript against scikit-learn for C = 0.01, 1, 100 ----
js = re.search(r"<script>(.*)</script>", html, re.S).group(1)
test = js + "\nfor (const c of [0.01, 1, 100]) { const m = fit(prep(D), D.y, c); console.log(JSON.stringify([c, m.b, m.w1, m.w2, m.acc])); }\n"
res = subprocess.run(["node", "-e", test], capture_output=True, text=True, check=True).stdout.split("\n")
print(f"{'C':>6} | {'JS b':>8} {'JS w1':>8} {'JS w2':>8} {'JS acc':>7} | {'sk b':>8} {'sk w1':>8} {'sk w2':>8} {'sk acc':>7}")
for line in filter(None, res):
    c, b, w1, w2, acc = json.loads(line)
    ref = N["fits"][str(float(c))]
    print(f"{c:>6} | {b:8.4f} {w1:8.4f} {w2:8.4f} {acc:7.3f} | {ref['b']:8.4f} {ref['w'][0]:8.4f} {ref['w'][1]:8.4f} {ref['acc']:7.3f}")
    assert abs(b - ref["b"]) < 2e-3 and abs(w1 - ref["w"][0]) < 2e-3 and abs(w2 - ref["w"][1]) < 2e-3 and abs(acc - ref["acc"]) < 1e-9
print("JS matches scikit-learn for all 3 values")
