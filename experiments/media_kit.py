"""Shared look for infographics and animations (copied into each repo's experiments/ folder).
Only numpy, matplotlib and Pillow. Every number shown must come from a results CSV or a seeded run."""
from __future__ import annotations
import io, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
from PIL import Image

INK, PAPER, MUTED, CARD, LINE = "#14213d", "#f6f2ea", "#6b7280", "#ffffff", "#e4ddd0"
ACC = dict(teal="#0f8b8d", amber="#e09f1f", coral="#d1495b", indigo="#4361ee", green="#2a9d4a", violet="#7b5ea7")
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b9b2a3", "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.titleweight": "bold", "figure.facecolor": PAPER, "axes.facecolor": CARD})
FOOT = "Yusuf N. Yahaya  |  simulation, not hardware"


def wrap(s, n):
    return "\n".join(textwrap.wrap(s, n, break_long_words=False))


def _card(ax, x, y, w, h, fc=CARD, ec=LINE, r=1.2, lw=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))


def infographic(path, *, kicker, title, story, steps, stats, caveat, accent="teal", repo=""):
    """One-page explainer, 1920x1080. story: str (plain-words paragraph). steps: 3 (head, text). stats: 3 (value, label).
    Text is wrapped to fixed widths; keep story <= 330 chars, step text <= 95, labels <= 70, caveat <= 230."""
    a = ACC[accent]
    fig = plt.figure(figsize=(16, 9), dpi=120)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 90); ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 160, 90, fc=PAPER, ec="none", zorder=0))
    ax.add_patch(Rectangle((0, 86.2), 160, 3.8, fc=a, ec="none", zorder=1))
    ax.text(6, 82.2, kicker.upper(), fontsize=11.5, color=a, fontweight="bold", va="top")
    ax.text(6, 78.6, wrap(title, 66), fontsize=24, fontweight="bold", va="top", linespacing=1.15)
    # left: story
    _card(ax, 6, 21.5, 46, 44.5)
    ax.text(9, 63.6, "IN PLAIN WORDS", fontsize=10.5, color=a, fontweight="bold", va="top")
    ax.text(9, 59.6, wrap(story, 40), fontsize=13, va="top", linespacing=1.45)
    # centre: steps
    ax.text(58, 63.6, "HOW IT WORKS", fontsize=10.5, color=a, fontweight="bold", va="top")
    for i, (h, t) in enumerate(steps):
        yb = 49.0 - i * 14.2
        _card(ax, 58, yb, 50, 12.6)
        ax.add_patch(Circle((63.2, yb + 6.3), 2.5, fc=a, ec="none", zorder=3))
        ax.text(63.2, yb + 6.3, str(i + 1), color="white", fontsize=14, fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(67.5, yb + 11.3, h, fontsize=12.5, fontweight="bold", va="top")
        ax.text(67.5, yb + 7.6, wrap(t, 49), fontsize=10, va="top", color="#2b3a55", linespacing=1.3)
    # right: stat tiles
    ax.text(114, 63.6, "WHAT THE NUMBERS SAY", fontsize=10.5, color=a, fontweight="bold", va="top")
    for i, (v, lab) in enumerate(stats):
        yb = 49.0 - i * 14.2
        _card(ax, 114, yb, 40, 12.6)
        ax.add_patch(Rectangle((114.0, yb + 1.0), 0.9, 10.6, fc=a, ec="none", zorder=3))
        ax.text(117.5, yb + 11.9, v, fontsize=26, fontweight="bold", color=a, va="top")
        ax.text(117.5, yb + 7.0, wrap(lab, 42), fontsize=9.5, va="top", color="#2b3a55", linespacing=1.25)
    # bottom: caveat
    _card(ax, 6, 5.0, 148, 13.5, fc="#fff7e6", ec="#f0d9a8")
    ax.text(9, 17.0, "WHAT THIS DOES NOT SHOW", fontsize=10, color="#9a6b00", fontweight="bold", va="top")
    ax.text(9, 13.6, wrap(caveat, 150), fontsize=11, va="top", linespacing=1.3)
    ax.text(6, 2.2, (repo + "   |   " if repo else "") + FOOT, fontsize=9, color=MUTED)
    fig.savefig(path, dpi=120, facecolor=PAPER)
    plt.close(fig)


def stage(w=9.6, h=5.4, title="", sub=""):
    """Animation frame scaffold: returns fig and a dict of header texts (update with set_text)."""
    fig = plt.figure(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(PAPER)
    t = fig.text(0.035, 0.945, title, fontsize=15, fontweight="bold", va="top")
    s = fig.text(0.035, 0.895, sub, fontsize=10, color=MUTED, va="top")
    fig.text(0.035, 0.015, FOOT, fontsize=7.5, color=MUTED)
    return fig, t, s


def caption(fig, text, y=0.055, color=INK):
    return fig.text(0.035, y, text, fontsize=11, color=color, fontweight="bold", va="bottom")


def render_gif(fig, update, n_frames, path, fps=20, colors=96, hold_last=15):
    """update(i) mutates fig artists. Renders frames, quantises (adaptive palette), writes optimised GIF."""
    frames = []
    for i in range(n_frames):
        update(i)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor=PAPER)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    frames += [frames[-1]] * hold_last
    q = [f.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=0, optimize=True, disposal=1)
    plt.close(fig)
    import os
    return os.path.getsize(path)
