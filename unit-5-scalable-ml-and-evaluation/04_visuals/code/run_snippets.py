"""run_snippets.py — run every Python snippet shown on a slide and save its exact code and stdout.
Writes snippets_out.json: {"l40_stream": {"code": ..., "out": ...}, ...}. make_slides.js reads it.
Run: python3 run_snippets.py
"""
import json, os, subprocess, sys, glob
HERE = os.path.dirname(os.path.abspath(__file__))
res = {}
for f in sorted(glob.glob(os.path.join(HERE, "snippets", "*.py"))):
    name = os.path.basename(f)[:-3]
    code = open(f).read()
    p = subprocess.run([sys.executable, f], capture_output=True, text=True, cwd=os.path.join(HERE, "snippets"),
                       env=dict(os.environ, PYTHONWARNINGS="ignore"))
    assert p.returncode == 0, f"{name} failed:\n{p.stderr}"
    lines = code.rstrip().split("\n")
    assert len(lines) <= 15, f"{name}: {len(lines)} code lines (max 15)"
    res[name] = {"code": code.rstrip(), "out": p.stdout.rstrip()}
    print(f"== {name} ({len(lines)} lines)\n{p.stdout.rstrip()}")
json.dump(res, open(os.path.join(HERE, "snippets_out.json"), "w"), indent=1)
print("wrote snippets_out.json")
