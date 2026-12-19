"""skf_style.py — shared colours and plot style for Machine Learning (PEC-CS701E) visuals (SKF brand)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RED = "#CC2027"        # SKF red
NAVY = "#1B2A4A"       # SKF navy
WHITE = "#FFFFFF"
GREY = "#6B7280"
LIGHT = "#E5E7EB"
RED_T = "#F2C4C6"      # light tint of red
NAVY_T = "#C9D0DE"     # light tint of navy
NAVY_M = "#4A5A7A"     # mid navy
RED_M = "#E0757A"      # mid red
OK = NAVY              # "correct / accepted" colour
BAD = RED              # "wrong / rejected" colour

FIGSIZE = (12.8, 7.2)  # 16:9, saved at 150 dpi -> 1920x1080
DPI = 150


def setup():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Inter" if "Inter" in names else ("Calibri" if "Calibri" in names else "DejaVu Sans")
    plt.rcParams.update({
        "font.family": family,
        "font.size": 15,
        "axes.titlesize": 20,
        "axes.titleweight": "bold",
        "axes.titlecolor": NAVY,
        "axes.labelcolor": NAVY,
        "axes.labelsize": 16,
        "xtick.color": NAVY,
        "ytick.color": NAVY,
        "axes.edgecolor": GREY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
    })
    return family


def title(fig, text, sub=None):
    fig.suptitle(text, x=0.03, ha="left", y=0.975, fontsize=21, fontweight="bold", color=NAVY)
    if sub:
        fig.text(0.03, 0.872, sub, ha="left", fontsize=14, color=GREY)


def footer(fig, text="Machine Learning (PEC-CS701E) · SKF"):
    fig.text(0.97, 0.015, text, ha="right", fontsize=10, color=GREY)
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.045, 0.045], color=RED, lw=2, transform=fig.transFigure))


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
