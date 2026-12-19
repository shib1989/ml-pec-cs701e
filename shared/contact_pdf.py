"""contact_pdf.py: render a deck's PDF into one contact image (numbered slides) for a visual check.
Usage: python3 contact_pdf.py deck.pdf out.png [first last]"""
import sys, subprocess, tempfile, glob, os
from PIL import Image, ImageDraw
pdf, out = sys.argv[1], sys.argv[2]
d = tempfile.mkdtemp()
args = ["pdftoppm", "-r", "60", "-png"]
if len(sys.argv) > 4: args += ["-f", sys.argv[3], "-l", sys.argv[4]]
subprocess.run(args + [pdf, os.path.join(d, "p")], check=True)
fs = sorted(glob.glob(os.path.join(d, "p*.png")))
first = int(sys.argv[3]) if len(sys.argv) > 4 else 1
W, H, cols = 600, 338, 3
rows = (len(fs) + cols - 1) // cols
M = Image.new("RGB", (W * cols + 10 * (cols - 1), (H + 24) * rows), "white")
dr = ImageDraw.Draw(M)
for i, f in enumerate(fs):
    im = Image.open(f).convert("RGB").resize((W, H))
    x, y = (i % cols) * (W + 10), (i // cols) * (H + 24)
    M.paste(im, (x, y + 22)); dr.rectangle([x, y + 22, x + W - 1, y + 22 + H - 1], outline="gray")
    dr.text((x + 4, y + 4), f"slide {first + i}", fill="red")
M.save(out); print(out, len(fs))
