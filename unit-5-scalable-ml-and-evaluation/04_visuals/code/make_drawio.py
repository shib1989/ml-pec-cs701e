"""make_drawio.py — writes 5-41-mapreduce-flow.drawio (draw.io XML) for the main flow of Lecture 41:
data → split → 3 map workers (sum, count) → reduce → mean. Numbers from u5_numbers.json.
Open in draw.io (diagrams.net) to edit. Run: python3 make_drawio.py
"""
import json, os
from xml.sax.saxutils import escape
HERE = os.path.dirname(os.path.abspath(__file__))
mr = json.load(open(os.path.join(HERE, "u5_numbers.json")))["L41"]["mr"]
NAVY = "fillColor=#1B2A4A;fontColor=#FFFFFF;strokeColor=#1B2A4A;"
RED = "fillColor=#CC2027;fontColor=#FFFFFF;strokeColor=#CC2027;"
LIGHT = "fillColor=#F3F4F6;fontColor=#1B2A4A;strokeColor=#D1D5DB;"
BASE = "rounded=1;whiteSpace=wrap;html=1;fontSize=16;fontStyle=1;"
cells, n = [], [1]
def node(text, x, y, w, h, style):
    n[0] += 1; i = f"n{n[0]}"
    cells.append(f'<mxCell id="{i}" value="{escape(text)}" style="{BASE}{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i
def edge(a, b):
    n[0] += 1
    cells.append(f'<mxCell id="e{n[0]}" style="endArrow=block;html=1;strokeColor=#1B2A4A;strokeWidth=3;" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')
data = node("Data: 6 patients' mean radius<br>" + ", ".join(f"{v:g}" for v in mr["rad"]), 20, 160, 200, 90, LIGHT)
split = node("SPLIT<br>rows to 3 workers", 270, 170, 140, 70, NAVY)
edge(data, split)
red = node(f"REDUCE<br>sum = {mr['S']:.2f}<br>count = {mr['C']}", 760, 160, 170, 90, RED)
for k, (wv, m) in enumerate(zip(mr["workers"], mr["maps"])):
    w = node(f"MAP worker {k + 1}<br>rows {' + '.join(f'{v:g}' for v in wv)}<br>sends ({m[0]:.2f}, {m[1]})", 470, 40 + k * 120, 230, 90, NAVY)
    edge(split, w); edge(w, red)
res = node(f"RESULT<br>mean = {mr['S']:.2f} ÷ {mr['C']} = {mr['mean']:.2f}", 980, 160, 190, 90, LIGHT)
edge(red, res)
node("Machine Learning (PEC-CS701E) · Unit 5 · Lecture 41 · MapReduce for a mean (Breast Cancer Wisconsin, first 6 patients)",
     20, 420, 1150, 40, "fillColor=none;strokeColor=none;fontColor=#6B7280;fontStyle=0;fontSize=14;align=left;")
xml = ('<mxfile host="drawio"><diagram name="5-41 MapReduce flow"><mxGraphModel dx="1200" dy="500" grid="1" gridSize="10" page="1" '
       'pageWidth="1200" pageHeight="500"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       '</root></mxGraphModel></diagram></mxfile>')
out = os.path.normpath(os.path.join(HERE, "..", "5-41-mapreduce-flow.drawio"))
open(out, "w").write(xml); print("wrote", out)
