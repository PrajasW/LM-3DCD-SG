"""1920x1080 slide template (matplotlib) and drawing helpers shared by every scene.

Layout in pixels (origin bottom-left):
  title bar     y 955-1080   chapter label, slide title, CLANKER tag, chapter progress bar
  content       y 205-945    figures, bullets, tables
  subtitle band y   0-195    left empty here; the burned-in subtitles go there
"""
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

W, H = 1920, 1080
DPI = 100
BAND = 195          # subtitle band height
TOP = 945           # top of the content area
CONTENT = (60, 205, 1800, TOP - 205)   # x, y, w, h

DARK = "#002060"
BLUE = "#2a78d6"
INK = "#1f1e1c"
MUTED = "#52514e"
FAINT = "#a8a69f"
GRID = "#e4e2dc"
BAND_BG = "#f2f1ed"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
RED = "#d64545"
GOLD = "#eda100"
PINK = "#e87ba4"
VIOLET = "#6250d6"
LIGHTBLUE = "#8fb7e8"

FONT = "DejaVu Sans"
PT = 0.72           # points per pixel at DPI 100


def px(size_px):
    """Font size in points for a glyph height of size_px pixels."""
    return size_px * PT


def reset_rc():
    matplotlib.rcdefaults()
    plt.rcParams.update({
        "font.family": FONT, "mathtext.fontset": "dejavusans", "font.size": px(26),
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlecolor": INK,
        "axes.titlesize": px(28), "axes.labelsize": px(26), "xtick.labelsize": px(22), "ytick.labelsize": px(22),
        "legend.fontsize": px(22), "legend.frameon": False, "axes.grid": False, "grid.color": GRID,
        "savefig.facecolor": "white", "figure.facecolor": "white", "lines.solid_capstyle": "round",
    })


reset_rc()


class Slide:
    """One frame: the template plus helpers that place things in pixel coordinates."""

    def __init__(self, chapter_no=None, chapter=None, title=None, progress=None, tag=True):
        reset_rc()
        self.fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
        self.root = self.fig.add_axes([0, 0, 1, 1])
        self.root.set_xlim(0, W), self.root.set_ylim(0, H), self.root.axis("off")
        self.root.add_patch(Rectangle((0, 0), W, BAND, color=BAND_BG, zorder=0))
        self.root.plot([0, W], [BAND, BAND], color=GRID, lw=1.5)
        if title:
            if chapter:
                lab = f"{chapter_no}  ·  {chapter}" if chapter_no not in (None, "") else chapter
                self.root.text(70, 1032, lab.upper(), fontsize=px(21), color=BLUE, weight="bold",
                               va="center", ha="left")
            self.root.text(70, 984, title, fontsize=px(44), color=DARK, weight="bold", va="center", ha="left")
        self._tag = None
        if tag:
            self._tag = self.root.text(W - 70, 1032, "CLANKER", fontsize=px(21), color=DARK, weight="bold", va="center",
                           ha="right", alpha=0.85)
        if progress is not None:      # (index, total) of chapters
            i, n = progress
            x0, x1, y = 70, W - 70, 952
            seg = (x1 - x0) / n
            for k in range(n):
                self.root.plot([x0 + k * seg + 3, x0 + (k + 1) * seg - 3], [y, y], lw=4,
                               color=BLUE if k == i else (LIGHTBLUE if k < i else GRID),
                               solid_capstyle="butt")

    def no_tag(self):
        if self._tag is not None:
            self._tag.remove()
            self._tag = None

    # ------------------------------------------------------------------ placement
    def axes(self, x, y, w, h, off=False, equal=False):
        ax = self.fig.add_axes([x / W, y / H, w / W, h / H])
        if off:
            ax.axis("off")
        if equal:
            ax.set_aspect("equal")
        return ax

    def canvas(self, x, y, w, h):
        """Axes in pixel units (0..w, 0..h) with nothing drawn: for diagrams."""
        ax = self.axes(x, y, w, h, off=True)
        ax.set_xlim(0, w), ax.set_ylim(0, h)
        return ax

    def text(self, x, y, s, size=30, color=INK, weight="normal", ha="left", va="top", width=None, alpha=1.0,
             style="normal", linespacing=1.35, **kw):
        if width:
            s = wrap(s, width)
        return self.root.text(x, y, s, fontsize=px(size), color=color, weight=weight, ha=ha, va=va,
                              alpha=alpha, style=style, linespacing=linespacing, **kw)

    def bullets(self, items, x=80, y=TOP - 40, upto=None, size=30, width=48, gap=26, color=INK, mark="•",
                highlight=None, dim_others=False):
        """Bulleted list; items after `upto` are hidden, item `highlight` is drawn in blue."""
        n = len(items) if upto is None else upto
        cy = y
        for k, it in enumerate(items[:n]):
            col = BLUE if highlight == k else (FAINT if dim_others and highlight is not None else color)
            body = wrap(it, width)
            self.root.text(x, cy, mark, fontsize=px(size), color=BLUE if highlight == k else MUTED, va="top")
            t = self.root.text(x + size * 1.1, cy, body, fontsize=px(size), color=col, va="top", linespacing=1.3,
                               weight="bold" if highlight == k else "normal")
            lines = body.count("\n") + 1
            cy -= lines * size * 1.3 * 1.0 + gap
        return cy

    def callout(self, x, y, w, h, title, body, color=BLUE, size=28, title_size=26, alpha=1.0):
        """Rounded box: the 'what we infer' / key-point box."""
        self.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=18",
                                           fc=color + "14", ec=color, lw=2.5, zorder=3))
        self.root.add_patch(Rectangle((x, y + 10), 8, h - 20, color=color, zorder=4))
        if title:
            self.root.text(x + 30, y + h - 22, title.upper(), fontsize=px(title_size), color=color, weight="bold",
                           va="top", zorder=5, alpha=alpha)
        cpl = max(10, int((w - 60) / (size * 0.56)))
        body = wrap(body, cpl)
        need = (68 if title else 26) + (body.count("\n") + 1) * size * 1.3 + 12
        if need > h + 1:
            import sys
            print(f"[callout overflow] {title!r}: needs h >= {need:.0f}, has {h}", file=sys.stderr)
        self.root.text(x + 30, y + h - (68 if title else 26), body, fontsize=px(size), color=INK,
                       va="top", linespacing=1.3, zorder=5, alpha=alpha)

    def box(self, x, y, w, h, color=BLUE, lw=3.5, fill=False, alpha=1.0, z=6):
        """The teacher's pointer: a rounded highlight rectangle (figure-pixel coordinates)."""
        self.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=12",
                                           fc=(color + "22") if fill else "none", ec=color, lw=lw, zorder=z))

    def image(self, arr, x, y, w=None, h=None):
        """Place an RGB(A) array; give w or h (pixels) and the other follows the aspect ratio."""
        ih, iw = arr.shape[:2]
        if w is None:
            w = h * iw / ih
        if h is None:
            h = w * ih / iw
        ax = self.axes(x, y, w, h, off=True)
        ax.imshow(arr, interpolation="lanczos")
        return ax, w, h

    def formula(self, x, y, tex, size=34, color=INK, ha="left", va="center"):
        return self.root.text(x, y, tex, fontsize=px(size), color=color, ha=ha, va=va)

    # ------------------------------------------------------------------ output
    def rgb(self):
        self.fig.canvas.draw()
        buf = np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(self.fig)
        return buf

    def save(self, path):
        self.fig.savefig(path, dpi=DPI)
        plt.close(self.fig)


def wrap(s, width):
    out = []
    for para in str(s).split("\n"):
        out.append(textwrap.fill(para, width) if para else "")
    return "\n".join(out)


def table(S, x, y, cols, rows, col_w, row_h=52, size=25, header_size=23, highlight_rows=(), highlight_cols=(),
          dim_rows=(), bold_cells=(), color_rows=None, align=None, header_color=MUTED, rule_color=MUTED):
    """Simple booktabs-like table drawn on the root canvas. Returns the (x, y, w, h) box of every cell."""
    r = S.root
    tw = sum(col_w)
    boxes = {}
    r.plot([x, x + tw], [y, y], color=rule_color, lw=2)
    cy = y - 12
    # header
    cx = x
    hl = max(c.count("\n") + 1 for c in cols)
    for j, c in enumerate(cols):
        a = (align or ["l"] + ["c"] * (len(cols) - 1))[j]
        tx = cx + 12 if a == "l" else cx + col_w[j] / 2
        r.text(tx, cy, c, fontsize=px(header_size), color=header_color, weight="bold", va="top",
               ha="left" if a == "l" else "center", linespacing=1.15)
        cx += col_w[j]
    cy -= hl * header_size * 1.2 + 12
    r.plot([x, x + tw], [cy, cy], color=rule_color, lw=1.2)
    for i, row in enumerate(rows):
        if row == "---":
            r.plot([x, x + tw], [cy - 4, cy - 4], color=GRID, lw=1.5)
            cy -= 8
            continue
        top = cy
        if i in highlight_rows:
            r.add_patch(Rectangle((x, cy - row_h), tw, row_h, color=BLUE, alpha=0.10, zorder=0))
        cx = x
        for j, c in enumerate(row):
            a = (align or ["l"] + ["c"] * (len(cols) - 1))[j]
            tx = cx + 12 if a == "l" else cx + col_w[j] / 2
            col = (color_rows or {}).get(i, INK)
            if i in dim_rows:
                col = FAINT
            if j in highlight_cols and i not in dim_rows:
                r.add_patch(Rectangle((cx, cy - row_h), col_w[j], row_h, color=GOLD, alpha=0.13, zorder=0))
            r.text(tx, cy - row_h / 2, str(c), fontsize=px(size), color=col, va="center",
                   ha="left" if a == "l" else "center",
                   weight="bold" if (i, j) in bold_cells or (i, -1) in bold_cells else "normal")
            boxes[(i, j)] = (cx, cy - row_h, col_w[j], row_h)
            cx += col_w[j]
        cy -= row_h
        boxes[(i, None)] = (x, cy, tw, top - cy)
    r.plot([x, x + tw], [cy - 4, cy - 4], color=rule_color, lw=2)
    boxes["bottom"] = cy - 4
    return boxes


def ease(t):
    """Smooth 0->1 for animations."""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)
