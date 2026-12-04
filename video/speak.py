"""Display text (subtitles) -> spoken text (TTS input).

The subtitles show the text as written ("FPFH + RANSAC: 94.5% at 20 cm / 20°"); the voice gets a normalised version
with acronyms spelled the way they should be said and units written out. A beat can override the spoken text.
"""
import re

# whole-word replacements, applied in order (longest first where they overlap)
WORDS = [
    ("CLANKER", "Clanker"),
    ("3RScan", "three R scan"),
    ("3DSSG", "three D S S G"),
    ("SGAligner", "S G aligner"),
    ("SG-PGM", "S G P G M"),
    ("SG-Reg", "S G reg"),
    ("FPFH", "F P F H"),
    ("RANSAC", "ran-sack"),
    ("TEASER++", "teaser plus plus"),
    ("GC-RANSAC", "G C ran-sack"),
    ("ROMAN", "Roman"),
    ("REACT", "react"),
    ("REGRACE", "re-grace"),
    ("PCM", "P C M"),
    ("CLIPPER", "clipper"),
    ("PTv3", "point transformer version three"),
    ("Point Transformer V3", "point transformer version three"),
    ("ScanNet-20", "scan net twenty"),
    ("ScanNet", "scan net"),
    ("Utonia", "you-tonia"),
    ("Kabsch", "kahbsh"),
    ("Umeyama", "oo-meh-yama"),
    ("ICP", "I C P"),
    ("RRE", "R R E"),
    ("RTE", "R T E"),
    ("RR", "R R"),
    ("ADD-S", "A D D S"),
    ("AP@50", "A P at fifty"),
    ("AP@25", "A P at twenty-five"),
    ("mIoU", "mean I o U"),
    ("IoU", "I o U"),
    ("GPU", "G P U"),
    ("CPU", "C P U"),
    ("IMU", "I M U"),
    ("SLAM", "slam"),
    ("LiDAR", "lidar"),
    ("SE(3)", "S E three"),
    ("SO(3)", "S O three"),
    ("F1", "F one"),
    ("RQ1", "research question one"),
    ("RQ2", "research question two"),
    ("RQ3", "research question three"),
    ("RQ4", "research question four"),
    ("vs.", "versus"),
    ("e.g.", "for example"),
    ("i.e.", "that is"),
    ("2D", "two D"),
    ("3D", "three D"),
    ("k-th", "kth"),
]

UNITS = [  # (regex after a number, spoken)
    (r"\s?%", " percent"),
    (r"\s?°", " degrees"),
    (r"\s?cm\b", " centimetres"),
    (r"\s?mm\b", " millimetres"),
    (r"\s?m\b", " metres"),
    (r"\s?s\b", " seconds"),
    (r"\s?ms\b", " milliseconds"),
    (r"\s?×", " times"),
    (r"\s?GB\b", " gigabytes"),
    (r"M\b(?= parameters)", " million"),
]

NUM = r"(\d+(?:[.,]\d+)?)"


def spoken(text):
    s = text
    for a, b in WORDS:
        s = re.sub(r"(?<![\w-])" + re.escape(a) + r"(?![\w+])", b, s)
    # ranges: 88.2–93.6% -> 88.2 to 93.6%
    s = re.sub(NUM + r"\s?[–—-]\s?" + NUM + r"(?=\s?(%|°|cm|m\b|s\b|×|\b))", r"\1 to \2", s)
    s = re.sub(NUM + r"\s?/\s?" + NUM + r"(?=\s?°)", r"\1 slash \2", s)
    # 10 cm / 10° -> "10 centimetres and 10 degrees"
    s = re.sub(r"(\d+)\s?cm\s?/\s?(\d+)\s?°", r"\1 centimetres and \2 degrees", s)
    for pat, word in UNITS:
        s = re.sub(NUM + pat, r"\1" + word, s)
    s = re.sub(r"\bp\s?=\s?", "p equals ", s)
    s = re.sub(r"\bp\s?<\s?", "p less than ", s)
    s = re.sub(r"\bp\s?≥\s?", "p at least ", s)
    s = re.sub(r"\bp\s?≤\s?", "p at most ", s)
    s = re.sub(r"ρ\s?=\s?", "rho equals ", s)
    s = s.replace("≈", " about ").replace("≥", " at least ").replace("≤", " at most ")
    s = s.replace("κ", "kappa").replace("τ", "tau").replace("θ", "theta").replace("ε", "epsilon")
    s = s.replace("→", " to ").replace("+", " plus ").replace("&", " and ")
    s = s.replace("“", '"').replace("”", '"').replace("’", "'")
    s = re.sub(r"(\d),(\d{3})", r"\1\2", s)          # 3,104 -> 3104
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace(" ,", ",").replace(" .", ".")
    return s


def sentences(text):
    """Split a beat's narration into sentences (keeps abbreviations like e.g. and numbers like 0.5 intact)."""
    t = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])", t)
    out = []
    for p in parts:
        if out and re.search(r"\b(e\.g|i\.e|vs|approx|Fig|No)\.$", out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [p for p in out if p]


if __name__ == "__main__":
    for t in ["FPFH + RANSAC relocalizes 94.5% of the visits at 20 cm / 20°.",
              "It takes 2.04–2.12 s per pair, 2.2–2.3× less than RANSAC (p = 0.031).",
              "Utonia (137M parameters) on 3RScan; AP@50 is 6.8 and RRE 0.97°."]:
        print(spoken(t))
