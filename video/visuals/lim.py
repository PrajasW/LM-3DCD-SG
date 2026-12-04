"""Chapter 12: limitations and future work, one card per limitation."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

import slides as SL

DEPENDS = []
CARDS = [
    ("Ambiguous geometry", SL.ORANGE,
     ["distances and heights cannot tell a room from its mirror image",
      "repeated layouts allow several consistent static sets"],
     "next: symmetry-breaking cues, several pose hypotheses"),
    ("Scope", SL.VIOLET,
     ["moved objects evaluated with annotated segmentation only",
      "added, removed or unseen objects need visibility reasoning"],
     "next: per-object histories over many visits"),
    ("Segmentation", SL.BLUE,
     ["grouping starts from the superpoints released with 3RScan",
      "the annotation was built from them, so they respect objects"],
     "next: compute our own over-segmentation, and count its cost"),
    ("Evaluation", SL.GREEN,
     ["one indoor dataset of reconstructed meshes",
      "GPU encoders vs CPU baselines; randomized steps"],
     "next: other datasets and sensors, matched hardware"),
]


def prepare():
    pass


def _icon(S, k, x, y, col):
    """Small drawing per card (pixel coordinates, centred on x, y)."""
    r = S.root
    if k == 0:      # a room and its mirror image
        for sgn in (-1, 1):
            cx = x + sgn * 55
            r.add_patch(Rectangle((cx - 42, y - 34), 84, 68, fc="none", ec=SL.MUTED, lw=2.5))
            r.add_patch(Rectangle((cx - 30 * sgn - 10, y - 22), 20, 20, fc=col, ec="none"))
            r.add_patch(Rectangle((cx + 12 * sgn - 8, y + 6), 16, 16, fc=SL.BLUE, ec="none"))
        r.plot([x, x], [y - 44, y + 44], color=col, lw=2.5, ls=(0, (3, 3)))
    elif k == 1:    # added / removed / unseen
        for j, (sym, c) in enumerate((("+", SL.GREEN), ("−", SL.RED), ("?", SL.MUTED))):
            r.text(x - 70 + j * 70, y, sym, fontsize=SL.px(54), color=c, weight="bold", ha="center", va="center")
    elif k == 2:    # superpoint patchwork
        rng = np.random.default_rng(4)
        for i in range(4):
            for j in range(3):
                r.add_patch(Rectangle((x - 80 + i * 40, y - 45 + j * 30), 38, 28,
                                      fc=SL.BLUE, alpha=0.25 + 0.6 * rng.random(), ec="white", lw=1.5))
    else:           # one dataset: a single stack of scans
        for j in range(3):
            r.add_patch(Polygon([[x - 60 + j * 8, y - 30 + j * 16], [x + 40 + j * 8, y - 30 + j * 16],
                                 [x + 60 + j * 8, y - 10 + j * 16], [x - 40 + j * 8, y - 10 + j * 16]],
                                closed=True, fc=col + "40", ec=col, lw=2))


def main(S, show):
    w, h = 850, 335
    for k, (title, col, lines, nxt) in enumerate(CARDS):
        x = 90 + (k % 2) * 890
        y = 595 - (k // 2) * 370
        on = k <= show
        cur = k == show
        S.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=20",
                                        fc=(col + "12") if on else "#f7f6f2", ec=col if on else SL.FAINT,
                                        lw=4 if cur else 2))
        S.text(x + 30, y + h - 25, f"{k + 1}  {title}", size=36, color=SL.DARK if on else SL.FAINT, weight="bold",
               va="top")
        if not on:
            continue
        _icon(S, k, x + w - 120, y + h - 70, col)
        S.text(x + 30, y + h - 95, "\n".join("•  " + SL.wrap(s, 44).replace("\n", "\n    ") for s in lines),
               size=26, color=SL.INK, va="top", linespacing=1.3)
        S.text(x + 30, y + 24, SL.wrap(nxt, 50), size=26, color=col, weight="bold", va="bottom", linespacing=1.25)
