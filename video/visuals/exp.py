"""Chapter 6: the evaluation protocol, how to read the statistics, and how time is measured."""
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import slides as SL
from visuals import common as C  # noqa: F401
from visuals import data as D

DEPENDS = ["data.py"]


def prepare():
    D.per_pair(), D.moved_objects(), D.pairs()


def _tile(S, x, y, w, h, big, small, color=SL.DARK):
    S.root.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=18", fc=SL.BAND_BG,
                                    ec="none"))
    S.text(x + w / 2, y + h - 30, big, size=64, color=color, weight="bold", ha="center", va="top")
    S.text(x + w / 2, y + 30, small, size=26, color=SL.MUTED, ha="center", va="bottom")


def _rot_angles():
    out = []
    for p in D.pairs():
        R = np.asarray(p["T_rand"])[:3, :3]
        out.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return np.array(out)


def protocol(S, show):
    if show == 0:
        mo = D.moved_objects()
        m = mo[(mo.method == "ours") & (mo["gt"] == "moved")]
        npairs = len(D.pairs())
        nrooms = len({p["ref"] for p in D.pairs()})
        for k, (big, small) in enumerate(((f"{nrooms}", "rooms (validation split)"), (f"{npairs}", "map / visit pairs"),
                                          (f"{len(m)}", "objects that moved"),
                                          (f"{int((m.gt_disp >= 0.1).sum())}", "of them by ≥ 10 cm"))):
            _tile(S, 80 + k * 445, 700, 405, 220, big, small, SL.BLUE if k >= 2 else SL.DARK)
        ax = S.axes(170, 290, 1250, 330)
        d = 100 * m.gt_disp.clip(upper=4.0)
        bins = np.logspace(0, np.log10(400), 31)
        ax.hist(d, bins=bins, color=SL.BLUE, edgecolor="white", lw=1)
        ax.set_xscale("log")
        ax.axvline(10, color=SL.ORANGE, lw=3, ls="--")
        ax.text(10.8, ax.get_ylim()[1] * 0.92, "10 cm", color=SL.ORANGE, fontsize=SL.px(26), weight="bold", va="top")
        ax.set_xlabel("how far each moved object moved (cm, log scale)")
        ax.set_ylabel("objects")
        S.text(1500, 520, f"median move:\n{np.median(d):.1f} cm", size=34, color=SL.DARK, weight="bold", va="center")
        return
    if show == 1:
        ang = _rot_angles()
        ax = S.axes(170, 330, 820, 520)
        ax.hist(ang, bins=np.linspace(0, 180, 19), color=SL.VIOLET, edgecolor="white", lw=1)
        ax.set_xlabel("rotation angle of the stored random transform (°)")
        ax.set_ylabel("pairs")
        ax.set_xlim(0, 180)
        S.text(1120, 860, "One random rigid transform per pair", size=36, color=SL.DARK, weight="bold")
        S.bullets(["rotation: uniformly random in 3D", "shift: up to 2 m along each axis",
                   "stored once, applied to the visit before any method sees it",
                   "every method faces exactly the same problem"], x=1120, y=780, size=29, width=36, gap=20)
        return
    if show == 2:
        r = S.root
        for k, (title, body, col) in enumerate((
                ("training rooms", "6 rooms (22 pairs): graph and relocalization settings\n40 other rooms (78 pairs): "
                                   "moved-object thresholds\nand each encoder's segmentation settings", SL.GREEN),
                ("validation: 47 rooms, 110 pairs", "used once, to report results\nno setting was chosen here",
                 SL.BLUE))):
            x = 90 + k * 890
            r.add_patch(FancyBboxPatch((x, 420), 850, 460, boxstyle="round,pad=0,rounding_size=20", fc=col + "12",
                                       ec=col, lw=3.5))
            S.text(x + 40, 850, title, size=36, color=SL.DARK, weight="bold", va="top")
            S.text(x + 40, 770, body, size=29, color=SL.INK, va="top", linespacing=1.4)
        r.annotate("", xy=(975, 650), xytext=(945, 650), arrowprops=dict(arrowstyle="-|>", lw=4, color=SL.MUTED,
                                                                         mutation_scale=30))
        S.text(960, 320, "tuning on test data makes the numbers come out too optimistic", size=31, color=SL.ORANGE,
               weight="bold", ha="center", va="center")
        return
    cards = [("FPFH + RANSAC", "dense registration, refined by ICP", "training-free", SL.MUTED),
             ("FPFH + TEASER++", "dense registration, refined by ICP", "training-free", SL.MUTED),
             ("SGAligner", "learned scene-graph aligner", "released weights", SL.VIOLET),
             ("SG-PGM", "learned scene-graph aligner", "released weights", SL.VIOLET)]
    for k, (name, desc, tag, col) in enumerate(cards):
        x = 80 + k * 445
        S.root.add_patch(FancyBboxPatch((x, 420), 405, 400, boxstyle="round,pad=0,rounding_size=20", fc="white",
                                        ec=col, lw=3))
        S.text(x + 30, 790, name, size=34, color=SL.DARK, weight="bold", va="top")
        S.text(x + 30, 720, SL.wrap(desc, 20), size=28, color=SL.INK, va="top")
        S.text(x + 30, 470, tag, size=27, color=col, weight="bold", va="bottom")
    S.text(960, 900, "Four baselines, same 110 pairs, same random transforms", size=36, color=SL.DARK, weight="bold",
           ha="center", va="top")
    S.text(960, 330, "and CLANKER: with annotated objects, and with each of the three encoders", size=30,
           color=SL.MUTED, ha="center", va="center")


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


METHODS = [("ours_gtseg", "CLANKER, annotated"), ("ours_pred", "CLANKER + Utonia"),
           ("fpfh_ransac", "FPFH + RANSAC"), ("fpfh_teaser", "FPFH + TEASER++")]


def _counts(a, b):
    d = D.per_pair()
    A = d[d.method == a].set_index(["ref", "rescan"]).succ_20cm_20deg
    B = d[d.method == b].set_index(["ref", "rescan"]).succ_20cm_20deg.reindex(A.index)
    return int((A & B).sum()), int((A & ~B).sum()), int((~A & B).sum()), int((~A & ~B).sum())


def stats(S, show):
    d = D.per_pair()
    if show == "wilson":
        ax = S.axes(470, 370, 1000, 500)
        for k, (m, name) in enumerate(METHODS):
            s = int(d[d.method == m].succ_20cm_20deg.sum())
            lo, hi = wilson(s, 110)
            y = len(METHODS) - 1 - k
            col = SL.BLUE if k == 0 else SL.MUTED
            ax.plot([100 * lo, 100 * hi], [y, y], color=col, lw=8, solid_capstyle="round", alpha=0.45)
            ax.scatter([100 * s / 110], [y], s=260, c=col, zorder=3)
            ax.text(100 * hi + 0.8, y, f"{s}/110 = {100 * s / 110:.1f}%   [{100 * lo:.1f}, {100 * hi:.1f}]",
                    va="center", fontsize=SL.px(25), color=SL.INK)
            ax.text(78.5, y, name, ha="right", va="center", fontsize=SL.px(27), color=SL.DARK, weight="bold")
        ax.set_xlim(79, 108), ax.set_ylim(-0.6, len(METHODS) - 0.4)
        ax.set_yticks([]), ax.spines["left"].set_visible(False)
        ax.set_xticks([80, 85, 90, 95, 100])
        ax.set_xlabel("success at 20 cm / 20° (%), with 95% Wilson interval")
        S.text(960, 240, "98 of 110: the true rate could plausibly be anywhere from about 82% to 94%", size=31,
               color=SL.DARK, weight="bold", ha="center", va="center")
        return
    if show in ("mcnemar", "coin"):
        both, oa, ob, neither = _counts("ours_gtseg", "fpfh_ransac")
        cells = {(0, 0): (both, "both succeed"), (0, 1): (oa, "only CLANKER"), (1, 0): (ob, "only RANSAC"),
                 (1, 1): (neither, "both fail")}
        x0, y0, w, h = 160, 330, 340, 230
        for (r, c), (v, lab) in cells.items():
            x, y = x0 + c * w, y0 + (1 - r) * h
            hot = (r, c) in ((0, 1), (1, 0))
            S.root.add_patch(Rectangle((x, y), w - 12, h - 12, fc=(SL.ORANGE + "22") if hot else SL.BAND_BG,
                                       ec=SL.ORANGE if hot else "none", lw=3))
            S.text(x + w / 2 - 6, y + h / 2 + 10, str(v), size=64, color=SL.DARK if hot else SL.FAINT, weight="bold",
                   ha="center", va="center")
            S.text(x + w / 2 - 6, y + 34, lab, size=25, color=SL.MUTED, ha="center", va="center")
        S.text(160 + w - 6, 870, "CLANKER (annotated) vs FPFH + RANSAC\non the same 110 pairs", size=30,
               color=SL.DARK, weight="bold", ha="center", va="center", linespacing=1.3)
        if show == "mcnemar":
            S.text(950, 760, "Only the disagreements count", size=38, color=SL.DARK, weight="bold")
            S.bullets(["pairs both solve, or both fail, say nothing about which method is better",
                       f"here: {ob} pairs only RANSAC solves, {oa} only CLANKER"], x=950, y=690, size=29, width=40)
        else:
            ax = S.axes(1000, 330, 800, 430)
            k = np.arange(7)
            from math import comb
            pk = np.array([comb(6, i) for i in k]) / 64
            cols = [SL.ORANGE if i in (0, 6) else SL.LIGHTBLUE for i in k]
            ax.bar(k, pk, color=cols, edgecolor="white", width=0.8)
            ax.set_xticks(k, [f"{i}–{6 - i}" for i in k])
            ax.set_xlabel("split of 6 coin flips")
            ax.set_ylabel("probability")
            ax.text(6, pk[6] + 0.02, "6–0", ha="center", fontsize=SL.px(24), color=SL.ORANGE, weight="bold")
            S.text(1000, 890, "If the methods were equally good:", size=32, color=SL.DARK, weight="bold")
            S.formula(1000, 815, r"$p = 2 \times (1/2)^6 = 0.031$", size=40)
            S.text(160, 270, "a 5–5 split (Sonata vs annotated) gives p = 1: it tells us nothing", size=28,
                   color=SL.MUTED)
        return
    S.root.add_patch(FancyBboxPatch((260, 400), 1400, 360, boxstyle="round,pad=0,rounding_size=24",
                                    fc=SL.BLUE + "10", ec=SL.BLUE, lw=4))
    S.text(960, 650, "We call a method better only when p < 0.05.", size=46, color=SL.DARK, weight="bold",
           ha="center", va="center")
    S.text(960, 530, "Otherwise: \"not significantly different\", even if one number looks bigger.", size=33,
           color=SL.INK, ha="center", va="center")


# ------------------------------------------------------------------------------------------------ time
def time(S, show):
    r = S.root
    rows = [("time per pair", "both scans processed from scratch",
             [("segment map", SL.VIOLET), ("segment visit", SL.VIOLET), ("graphs", SL.GOLD), ("relocalize", SL.GREEN)]),
            ("time online", "only the new scan; the map was processed once, earlier",
             [("segment visit", SL.VIOLET), ("graphs", SL.GOLD), ("relocalize", SL.GREEN)])]
    for k, (name, sub, parts) in enumerate(rows):
        y = 730 - k * 250
        S.text(100, y + 120, name, size=38, color=SL.DARK, weight="bold", va="top")
        S.text(100, y + 62, SL.wrap(sub, 26), size=25, color=SL.MUTED, va="top", linespacing=1.2)
        x = 560
        for lab, col in parts:
            w = 340 if "segment" in lab else 260
            r.add_patch(FancyBboxPatch((x, y), w - 14, 120, boxstyle="round,pad=0,rounding_size=16", fc=col + "30",
                                       ec=col, lw=3))
            S.text(x + (w - 14) / 2, y + 60, lab, size=31, color=SL.DARK, ha="center", va="center", weight="bold")
            x += w
    if show >= 1:
        S.callout(100, 228, 1720, 170, "same machine, one method at a time",
                  "neural encoders on a GPU; FPFH baselines on the CPU. Keep this in mind when comparing speeds.",
                  size=30, color=SL.ORANGE)
