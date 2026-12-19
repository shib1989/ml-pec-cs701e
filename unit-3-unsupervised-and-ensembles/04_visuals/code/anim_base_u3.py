"""anim_base_u3.py — shared frame tools for the Unit 3 animations (K-Means, Lecture 21; PCA, Lecture 25). Copied from the Unit 2 animation base.

Same structure as the Computer Vision K-Means animation (make_kmeans_animation.py): a step bar on top
(current step in red), a hook line in plain words with the formal name small under it, the lecturer's photo as a
faint watermark in the top-right corner, a footer, and four modes: numbers | check | contact | video.
The watermark is made with PIL and SciPy (no scikit-image here); it is skipped if the photo is missing.
"""
import os, sys, subprocess, shutil
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/mnt/project-files/course-materials/machine-learning-v2/shared")
import skf_style as S
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

S.setup()
OUT = os.path.normpath(os.path.join(HERE, ".."))
FPS = 24
AMBER = "#D97706"           # second class colour (red is kept for 'current' and 'wrong')
MONO = "DejaVu Sans Mono"

# ---------- watermark: the lecturer's photo drawn as soft edges (pencil-sketch look) ----------
PHOTO = os.environ.get("WATERMARK_PHOTO", "/mnt/project-files/personal-website/site/assets/photo.jpg")
def make_watermark(alpha=0.42):
    from PIL import Image
    from scipy import ndimage
    g = np.asarray(Image.open(PHOTO).convert("L"), float) / 255.0
    # histogram equalisation (stands in for adaptive equalisation)
    hist, bins = np.histogram(g.ravel(), 256, (0, 1)); cdf = hist.cumsum() / hist.sum()
    g = np.interp(g.ravel(), bins[:-1], cdf).reshape(g.shape) * 0.85 + g * 0.15
    sk = np.clip(g / (1 - ndimage.gaussian_filter(1 - g, 6) + 1e-3), 0, 1)
    h, w = g.shape; yy, xx = np.mgrid[:h, :w]
    d = ((xx - w * 0.49) / (w * 0.36)) ** 2 + ((yy - h * 0.45) / (h * 0.47)) ** 2
    mask = np.clip((1.05 - d) / 0.25, 0, 1)
    ink = (1 - sk) * mask
    rgba = np.zeros((h, w, 4)); rgba[..., :3] = [int(S.NAVY[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    rgba[..., 3] = np.clip(ink * 1.6, 0, 1) * alpha
    return rgba
WATERMARK = make_watermark() if os.path.exists(PHOTO) else None
def watermark(fig):
    if WATERMARK is None: return
    a = fig.add_axes((0.905, 0.755, 0.075, 0.135)); a.imshow(WATERMARK); a.axis("off")

def ease(p): return 0.5 - 0.5 * np.cos(np.pi * np.clip(p, 0, 1))
def seg(p, a, b): return np.clip((p - a) / (b - a), 0, 1)

class Anim:
    """SCENES: list of (key, seconds, step name, hook line, formal line). The last scene (key 'summary') is the recap."""
    def __init__(self, scenes, draw, foot, prefix):
        self.SCENES, self.DRAW, self.FOOT, self.PREFIX = scenes, draw, foot, prefix
        self.STARTS = np.cumsum([0] + [s[1] for s in scenes]); self.TOTAL = self.STARTS[-1]
        self.STEPS = [sc for sc in scenes if sc[0] != "summary"]
        self.KEYS = [sc[0] for sc in scenes]

    def steps_bar(self, fig, cur):
        n = len(self.STEPS)
        for i, sc in enumerate(self.STEPS):
            x = 0.03 + i * (0.94 / n)
            col = S.RED if i == cur else (S.NAVY if i < cur else S.LIGHT)
            tc = S.WHITE if i <= cur else S.GREY
            fig.patches.append(FancyBboxPatch((x, 0.915), 0.94 / n - 0.01, 0.055, boxstyle="round,pad=0,rounding_size=0.01",
                                              transform=fig.transFigure, facecolor=col, edgecolor="none"))
            fig.text(x + (0.94 / n - 0.01) / 2, 0.9425, f"{i + 1} {sc[2]}", ha="center", va="center", fontsize=12.5,
                     color=tc, fontweight="bold")

    def header(self, fig, cur):
        self.steps_bar(fig, cur)
        fig.text(0.03, 0.845, self.SCENES[cur][3], ha="left", va="center", fontsize=27, fontweight="bold", color=S.NAVY)
        fig.text(0.03, 0.79, self.SCENES[cur][4], ha="left", va="center", fontsize=15, color=S.GREY)
        fig.text(0.97, 0.02, self.FOOT, ha="right", fontsize=12, color=S.GREY)

    def frame(self, fig, t):
        fig.clf()
        i = min(int(np.searchsorted(self.STARTS, t, side="right") - 1), len(self.SCENES) - 1)
        p = (t - self.STARTS[i]) / self.SCENES[i][1]
        self.header(fig, i); watermark(fig)
        self.DRAW[self.SCENES[i][0]](fig, p)

    def at(self, key, frac): i = self.KEYS.index(key); return self.STARTS[i] + self.SCENES[i][1] * frac
    def label(self, t):
        i = min(int(np.searchsorted(self.STARTS, t, side="right") - 1), len(self.SCENES) - 1)
        sc = self.SCENES[i]
        return (f"Step {self.STEPS.index(sc) + 1}: " if sc in self.STEPS else "Recap") + sc[2]

    def render(self, fig, times, folder):
        d = os.path.join(OUT, folder); os.makedirs(d, exist_ok=True)
        for old in os.listdir(d): os.remove(os.path.join(d, old))
        files = []
        for k, t in enumerate(times):
            self.frame(fig, t); fn = os.path.join(d, f"frame-{k + 1:02d}.png"); fig.savefig(fn, dpi=150); files.append(fn)
        return files

    def contact_sheet(self, files, labels, name):
        from PIL import Image, ImageDraw, ImageFont
        W, H = 640, 360; cols = 3; rows = (len(files) + cols - 1) // cols; B = 44
        sheet = Image.new("RGB", (cols * W + (cols + 1) * 16, rows * (H + B) + (rows + 1) * 16), "white")
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 26); small = ImageFont.truetype("DejaVuSans.ttf", 17)
        d = ImageDraw.Draw(sheet)
        for i, fn in enumerate(files):
            im = Image.open(fn).convert("RGB").resize((W, H), Image.LANCZOS)
            x = 16 + (i % cols) * (W + 16); y = 16 + (i // cols) * (H + B + 16)
            sheet.paste(im, (x, y)); d.rectangle([x, y, x + W - 1, y + H - 1], outline=S.NAVY, width=2)
            d.rectangle([x, y + H + 4, x + 40, y + H + B - 2], fill=S.NAVY)
            d.text((x + 20, y + H + 4 + (B - 6) // 2), str(i + 1), fill="white", font=font, anchor="mm")
            d.text((x + 52, y + H + 4 + (B - 6) // 2), labels[i], fill=S.NAVY, font=small, anchor="lm")
        out = os.path.join(OUT, name); sheet.save(out); return out

    def check(self, fig):
        worst = (99, None, None)
        for t in np.arange(0.05, self.TOTAL, 0.5):
            self.frame(fig, t)
            for txt in fig.findobj(lambda o: hasattr(o, "get_fontsize") and hasattr(o, "get_text")):
                if txt.get_text().strip() and txt.get_visible():
                    fs = txt.get_fontsize()
                    if fs < worst[0]: worst = (fs, t, txt.get_text()[:40])
        px = worst[0] * 150 / 72
        print(f"smallest text: {worst[0]} pt = {px:.1f} px at t = {worst[1]:.1f} s: {worst[2]!r}")
        print(f"total length {self.TOTAL} s, {len(self.STEPS)} steps + recap")
        assert px >= 24, "text smaller than 24 px"
        assert 60 <= self.TOTAL <= 120 and 8 <= len(self.STEPS) <= 12

    def main(self, mode, contact_keys, numbers_fn):
        fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
        if mode == "storyboard":
            picks = [self.at(k, 0.97) for k in self.KEYS]
            files = self.render(fig, picks, f"anim-storyboard-{self.PREFIX}")
            print(self.contact_sheet(files, [self.label(t) for t in picks], f"{self.PREFIX}-animation-storyboard.png"))
        elif mode == "contact":
            picks = [self.at(k, 0.97) for k in contact_keys]
            files = self.render(fig, picks, f"anim-contact-{self.PREFIX}")
            print(self.contact_sheet(files, [self.label(t) for t in picks], f"{self.PREFIX}-animation-contact-sheet.png"))
        elif mode == "cover":
            self.frame(fig, self.at(contact_keys[0], 0.97)); fn = os.path.join(OUT, f"{self.PREFIX}-animation-cover.png")
            fig.savefig(fn, dpi=150); print(fn)
        elif mode == "numbers":
            numbers_fn()
        elif mode == "check":
            self.check(fig)
        elif mode == "video":
            tmp = f"/tmp/u3-frames-{self.PREFIX}"; shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp)
            n = int(self.TOTAL * FPS)
            for k in range(n):
                self.frame(fig, min(k / FPS, self.TOTAL - 1e-3)); fig.savefig(f"{tmp}/f{k:05d}.png", dpi=150)
            out = os.path.join(OUT, f"{self.PREFIX}-animation.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", f"{tmp}/f%05d.png",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", out], check=True)
            shutil.rmtree(tmp, ignore_errors=True)
            print(out, f"{n / FPS:.1f} s")
        else:
            raise SystemExit("mode: numbers | check | contact | cover | storyboard | video")

def panel(fig, lines, x=0.62, y0=0.70, dy=0.062):
    """Right-hand text panel: list of (text, size, colour, bold, mono)."""
    y = y0
    for t, fs, c, b, mono in lines:
        fig.text(x, y, t, fontsize=fs, color=c, fontweight="bold" if b else "normal", family=MONO if mono else None, va="top")
        y -= dy * fs / 16
def L(t, fs=17, c=S.NAVY, b=False, mono=False): return (t, fs, c, b, mono)
