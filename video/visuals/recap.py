"""Chapter 13: five take-aways, then the closing slide."""
from matplotlib.patches import Circle, FancyBboxPatch

import slides as SL
from visuals import data as D

DEPENDS = ["data.py"]


def prepare():
    D.per_pair()


def _pct(m):
    d = D.per_pair()
    return 100 * d[d.method == m].succ_20cm_20deg.mean()


def _items():
    enc = [_pct(m) for m in ("ours_pred", "ours_pred_sonata", "ours_pred_concerto")]
    mt = D.moved_table()
    rec = float(mt.loc["Ours (Step 4)"]["recall ≥10cm (%)"])
    fa, fa_nc = int(mt.loc["Ours (Step 4)"]["FP: static"]), int(mt.loc["Nearest centroid"]["FP: static"])
    return [
        ("Static objects keep their mutual distances", "a maximum clique of consistent matches finds them, "
         "without knowing the pose", "max clique", SL.BLUE),
        ("A few dozen objects are enough to relocalize", f"{_pct('ours_gtseg'):.0f}% with annotated objects, "
         f"{min(enc):.0f}–{max(enc):.0f}% with predicted pieces; few wrong poses; any frame",
         f"{_pct('ours_gtseg'):.0f}%", SL.DARK),
        ("No annotation needed", "a frozen encoder and a simple grouping; the settings that relocalize best "
         "over-segment", "frozen", SL.VIOLET),
        ("The same idea finds moved objects", f"{rec:.1f}% of the moves of at least 10 cm; {fa} false alarms "
         f"vs {fa_nc} for the nearest centre", "≈ half", SL.GREEN),
        ("Be honest about failure", "declining is better than guessing; repeated and symmetric rooms remain hard",
         "decline", SL.ORANGE),
    ]


def main(S, show):
    if show >= 6:
        return _thanks(S)
    for k, (head, body, badge, col) in enumerate(_items()):
        y = 860 - k * 132
        on = k + 1 <= show
        cur = k + 1 == show
        S.root.add_patch(FancyBboxPatch((90, y - 112), 1740, 118, boxstyle="round,pad=0,rounding_size=18",
                                        fc=(col + "10") if on else "#f7f6f2", ec=col if cur else "none", lw=3))
        S.root.add_patch(Circle((160, y - 53), 36, fc=col if on else SL.FAINT, ec="none"))
        S.text(160, y - 53, str(k + 1), size=38, color="white", weight="bold", ha="center", va="center")
        S.text(230, y - 18, head, size=33, color=SL.DARK if on else SL.FAINT, weight="bold", va="top")
        if on:
            S.text(230, y - 66, body, size=26, color=SL.INK, va="top")
            S.text(1790, y - 53, badge, size=40, color=col, weight="bold", ha="right", va="center")


def _thanks(S):
    S.no_tag()
    S.text(960, 760, "Thank you", size=96, color=SL.DARK, weight="bold", ha="center", va="center")
    S.text(960, 640, "CLANKER", size=50, color=SL.BLUE, weight="bold", ha="center", va="center")
    S.text(960, 560, "training-free relocalization and moved-object detection\non object-level 3D scene graphs",
           size=32, color=SL.INK, ha="center", va="top", linespacing=1.3)
    S.text(960, 330, "what it does  ·  why it works  ·  where it does not", size=30, color=SL.MUTED, ha="center",
           va="center")
