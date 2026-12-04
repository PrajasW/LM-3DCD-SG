"""Quality checks for the built lecture (run after build.py).

  python video/check.py               # timing, subtitles, chapters, loudness, numbers, contact sheets
  ~/venvs/tts/bin/python video/qa_asr.py   # pronunciation: Whisper transcript vs the spoken text (separate env)

Checks
  1. audio and video stream durations agree (<= 0.1 s)
  2. every subtitle cue lies inside its sentence's audio; no gap longer than 1.5 s without a cue
  3. chapters are present
  4. loudness and clipping (ffmpeg volumedetect)
  5. every number in the narration appears in the paper or the result files (exceptions listed)
  6. contact sheets: one frame from the middle of every beat -> video/build/qa/sheet_*.png
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "out")
BUILD = os.path.join(HERE, "build")
MP4 = os.path.join(OUT, "clanker_lecture.mp4")
SRT = os.path.join(OUT, "clanker_lecture.srt")


def probe(path, stream):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", "stream=duration",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    return float(r.stdout.strip())


def srt_cues(path):
    def t(s):
        h, m, rest = s.split(":")
        sec, ms = rest.split(",")
        return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000
    out = []
    for block in open(path, encoding="utf-8").read().strip().split("\n\n"):
        lines = block.splitlines()
        a, b = lines[1].split(" --> ")
        out.append((t(a), t(b), " ".join(lines[2:])))
    return out


def check_timing():
    va, au = probe(MP4, "v:0"), probe(MP4, "a:0")
    ok = abs(va - au) <= 0.1
    print(f"[1] video {va:.2f} s, audio {au:.2f} s, diff {abs(va - au):.3f} s -> {'OK' if ok else 'FAIL'}")
    return ok, va


def check_subs(total):
    cs = srt_cues(SRT)
    tl = json.load(open(os.path.join(BUILD, "timeline.json")))
    sents = [(s["start"], s["start"] + s["dur"]) for sc in tl for b in sc["beats"] for s in b["sent"]]
    # every cue starts while its sentence is being spoken (cues are then held through the pause that follows)
    outside = [c for c in cs if not any(a - 0.05 <= c[0] < b for a, b in sents)]
    gaps = []
    prev = 0.0
    for a, b, txt in cs:
        if a - prev > 1.5:
            gaps.append((prev, a))
        prev = max(prev, b)
    if total - prev > 1.5:
        gaps.append((prev, total))
    print(f"[2] {len(cs)} cues; {len(outside)} start outside their sentence audio; {len(gaps)} gaps > 1.5 s")
    for g in gaps[:20]:
        print(f"      gap {g[0]:8.2f} -> {g[1]:8.2f}  ({g[1] - g[0]:.2f} s)")
    for c in outside[:10]:
        print(f"      outside: {c}")
    return not outside, gaps


def check_chapters():
    r = subprocess.run(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", MP4], capture_output=True,
                       text=True, check=True)
    ch = json.loads(r.stdout)["chapters"]
    print(f"[3] {len(ch)} chapters")
    for c in ch:
        print(f"      {float(c['start_time']) / 60:6.2f} min  {c['tags'].get('title', '')}")
    return len(ch) > 0


def check_loudness():
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", MP4, "-map", "0:a", "-af", "volumedetect", "-f", "null",
                        "-"], capture_output=True, text=True)
    vals = dict(re.findall(r"(mean_volume|max_volume): (-?[\d.]+) dB", r.stderr))
    mean, peak = float(vals["mean_volume"]), float(vals["max_volume"])
    ok = peak < -0.1
    print(f"[4] mean {mean:.1f} dB, peak {peak:.1f} dB -> {'OK' if ok else 'CLIPPING?'}")
    return ok


NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)")


def check_numbers():
    """Every number in the narration should appear in the paper or a result table; list the rest."""
    import yaml
    doc = yaml.safe_load(open(os.path.join(HERE, "lecture.yaml")))
    sources = [os.path.join(REPO, "report", "final.tex")]
    for root in ("results/full_val_pred", "results/full_val", "results/tune_moved", "results/tune_seg"):
        for dp, _, fs in os.walk(os.path.join(REPO, root)):
            sources += [os.path.join(dp, f) for f in fs if f.endswith((".md", ".csv", ".json"))]
    text = ""
    for p in sources:
        try:
            text += open(p, errors="ignore").read()
        except OSError:
            pass
    known = set(NUM.findall(text))
    trivial = {str(i) for i in range(0, 21)} | {"30", "40", "50", "60", "100", "2025", "2026"}
    missing = []
    for ch in doc["chapters"]:
        for sc in ch["scenes"]:
            for b in sc["beats"]:
                for n in NUM.findall(b["say"]):
                    if n not in known and n not in trivial:
                        missing.append((sc["id"], n))
    print(f"[5] numbers not found verbatim in the paper/results: {len(missing)}")
    for m in missing:
        print(f"      {m[0]}: {m[1]}")
    return missing


def contact_sheets():
    """One frame from the middle of every beat, 4 x 4 per sheet."""
    from PIL import Image
    tl = json.load(open(os.path.join(BUILD, "timeline.json")))
    qa = os.path.join(BUILD, "qa")
    os.makedirs(qa, exist_ok=True)
    times = []
    for sc in tl:
        for k, b in enumerate(sc["beats"]):
            times.append((f"{sc['id']}#{k}", b["start"] + b["frames"] / 30 / 2))
    frames = []
    for i, (name, t) in enumerate(times):
        p = os.path.join(qa, f"f{i:04d}.png")
        if not os.path.exists(p):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", MP4, "-frames:v", "1", "-vf",
                            "scale=480:270", p], check=True)
        frames.append(p)
    per = 16
    for s in range(0, len(frames), per):
        sheet = Image.new("RGB", (4 * 480, 4 * 270), "white")
        for k, p in enumerate(frames[s:s + per]):
            sheet.paste(Image.open(p), ((k % 4) * 480, (k // 4) * 270))
        sheet.save(os.path.join(qa, f"sheet_{s // per:02d}.png"))
    print(f"[6] {len(frames)} frames -> {qa}/sheet_*.png")


def main():
    if not os.path.exists(MP4):
        sys.exit(f"missing {MP4}: run build.py first")
    _, total = check_timing()
    check_subs(total)
    check_chapters()
    check_loudness()
    check_numbers()
    contact_sheets()


if __name__ == "__main__":
    main()
