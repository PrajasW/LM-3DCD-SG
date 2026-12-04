"""Build the narrated, subtitled lecture video from lecture.yaml.

  python video/build.py                    # everything -> video/out/clanker_lecture.mp4 (+ .srt, transcript.md)
  python video/build.py --scenes a,b       # preview only these scenes -> video/build/preview/<a>_<b>.mp4
  python video/build.py --no-tts           # silent build with estimated timings (layout checks)

Pipeline: sentences -> Kokoro TTS (cached per sentence, ~/venvs/tts) -> timeline (frame-aligned beats)
-> one audio track -> ASS/SRT subtitles -> one clip per beat (still or animated, cached, rendered in parallel)
-> concat -> burn subtitles + mux audio + chapters.
"""
import argparse
import hashlib
import importlib
import inspect
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.io import wavfile
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))
from speak import sentences, spoken  # noqa: E402

BUILD = os.path.join(HERE, "build")
OUT = os.path.join(HERE, "out")
TTS_PY = os.path.expanduser("~/venvs/tts/bin/python")
VOICE, SPEED = "af_heart", 1.0
FPS, SR = 30, 24000
GAP_SENT, LEAD, TAIL, SCENE_TAIL = 0.38, 0.45, 0.55, 0.7

# --------------------------------------------------------------------------------------------- script


def load_lecture(path=os.path.join(HERE, "lecture.yaml")):
    doc = yaml.safe_load(open(path))
    scenes, chapters = [], []
    for ci, ch in enumerate(doc["chapters"]):
        chapters.append(ch["title"])
        for sc in ch["scenes"]:
            sc = dict(sc)
            sc["chapter_index"] = ci
            sc["chapter"] = ch["title"]
            sc["chapter_no"] = ch.get("no", "")
            beats = []
            for bi, b in enumerate(sc["beats"]):
                b = dict(b)
                b.setdefault("show", bi)
                disp = sentences(b["say"])
                sp = sentences(b["spoken"]) if b.get("spoken") else [spoken(s) for s in disp]
                if len(sp) != len(disp):
                    sys.exit(f"{sc['id']} beat {bi}: spoken override has {len(sp)} sentences, display {len(disp)}")
                b["sent"] = [{"text": d, "spoken": s, "key": hashlib.sha1(f"{VOICE}|{SPEED}|{s}".encode()).hexdigest()[:16]}
                             for d, s in zip(disp, sp)]
                beats.append(b)
            sc["beats"] = beats
            scenes.append(sc)
    return chapters, scenes


# --------------------------------------------------------------------------------------------- audio


def run_tts(scenes, no_tts=False):
    cache = os.path.join(BUILD, "audio")
    os.makedirs(cache, exist_ok=True)
    jobs = [{"key": s["key"], "text": s["spoken"]} for sc in scenes for b in sc["beats"] for s in b["sent"]]
    if no_tts:
        return {j["key"]: max(1.2, 0.066 * len(j["text"])) for j in jobs}, cache
    jf = os.path.join(BUILD, "tts_jobs.json")
    json.dump(jobs, open(jf, "w"))
    subprocess.run([TTS_PY, os.path.join(HERE, "tts.py"), jf, cache, "--voice", VOICE, "--speed", str(SPEED)],
                   check=True)
    return json.load(open(os.path.join(cache, "durations.json"))), cache


def timeline(scenes, dur):
    """Frame-aligned beat boundaries and sentence start times (seconds from the video start)."""
    t = 0.0
    for sc in scenes:
        sc["start"] = t
        for bi, b in enumerate(sc["beats"]):
            b["start"] = t
            c = t + (LEAD if bi == 0 else 0.12)
            for s in b["sent"]:
                s["start"], s["dur"] = c, dur[s["key"]]
                c += s["dur"] + GAP_SENT
            end = c - GAP_SENT + TAIL + float(b.get("hold", 0)) + (SCENE_TAIL if bi == len(sc["beats"]) - 1 else 0)
            nf = int(np.ceil((end - t) * FPS))
            b["frames"] = nf
            t += nf / FPS
        sc["end"] = t
    return t


def mix_audio(scenes, total, cache, path, no_tts=False, t0=0.0):
    out = np.zeros(int(np.ceil((total - t0) * SR)) + SR, dtype=np.float32)
    if not no_tts:
        for sc in scenes:
            for b in sc["beats"]:
                for s in b["sent"]:
                    sr, a = wavfile.read(os.path.join(cache, s["key"] + ".wav"))
                    a = a.astype(np.float32)
                    i = int(round((s["start"] - t0) * SR))
                    out[i:i + len(a)] += a
    peak = np.abs(out).max()
    if peak > 0:
        out *= min(1.0, 0.89 / peak)
    wavfile.write(path, SR, (np.clip(out[:int(round((total - t0) * SR))], -1, 1) * 32767).astype(np.int16))


# --------------------------------------------------------------------------------------------- subtitles


def wrap2(text, width=54):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def chunk_sentence(text, max_chars=100):
    """Split a long sentence into subtitle chunks of <= 2 lines, preferring clause boundaries."""
    if len(text) <= max_chars and len(wrap2(text)) <= 2:
        return [text]
    words, chunks, cur = text.split(), [], []
    for w in words:
        cur.append(w)
        joined = " ".join(cur)
        if len(joined) >= max_chars * 0.55 and w[-1] in ",;:—" or len(joined) >= max_chars - 12:
            chunks.append(joined)
            cur = []
    if cur:
        if chunks and len(" ".join(cur)) < 22 and len(wrap2(chunks[-1] + " " + " ".join(cur))) <= 2:
            chunks[-1] += " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def balance(text, width=54):
    lines = wrap2(text, width)
    if len(lines) == 2:     # balance two lines
        words = text.split()
        best = min(range(1, len(words)), key=lambda k: abs(len(" ".join(words[:k])) - len(" ".join(words[k:]))))
        a, b = " ".join(words[:best]), " ".join(words[best:])
        if max(len(a), len(b)) <= width + 4:
            lines = [a, b]
    return lines


def cues(scenes, t0=0.0):
    out = []
    for sc in scenes:
        for b in sc["beats"]:
            for s in b["sent"]:
                parts = chunk_sentence(s["text"])
                w = np.array([len(spoken(p)) for p in parts], float)
                edges = s["start"] + s["dur"] * np.concatenate([[0], np.cumsum(w) / w.sum()])
                for p, a, z in zip(parts, edges[:-1], edges[1:]):
                    out.append([a - t0, z - t0, p])
    for i in range(len(out) - 1):     # keep the subtitle on screen through pauses (incl. animation holds)
        gap = out[i + 1][0] - out[i][1]
        out[i][1] = out[i + 1][0] - 0.02 if gap < 4.5 else out[i][1] + 0.4
    if out:
        out[-1][1] += 0.6
    return out


def ts_ass(t):
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ts_srt(t):
    t = max(t, 0)
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms % 3600000 // 60000:02d}:{ms % 60000 // 1000:02d},{ms % 1000:03d}"


def write_subs(cs, ass_path, srt_path):
    head = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,DejaVu Sans,46,&H001C1E1F,&H001C1E1F,&H00EDF1F2,&H00EDF1F2,0,0,0,0,100,100,0,0,1,0,0,5,60,60,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    with open(ass_path, "w") as f:
        f.write(head)
        for a, z, txt in cs:
            # ASS y runs from the top: the band's centre is 98 px above the bottom edge
            f.write(f"Dialogue: 0,{ts_ass(a)},{ts_ass(z)},Sub,,0,0,0,,{{\\an5\\pos(960,{1080 - 98})}}"
                    + "\\N".join(balance(txt)) + "\n")
    with open(srt_path, "w") as f:
        for i, (a, z, txt) in enumerate(cs, 1):
            f.write(f"{i}\n{ts_srt(a)} --> {ts_srt(z)}\n" + "\n".join(balance(txt)) + "\n\n")


# --------------------------------------------------------------------------------------------- video


def visual_fn(name):
    mod, fn = name.rsplit(".", 1)
    m = importlib.import_module("visuals." + mod)
    return m, getattr(m, fn)


def src_hash(name):
    m, f = visual_fn(name)
    h = hashlib.sha1(open(m.__file__, "rb").read())
    h.update(open(os.path.join(HERE, "slides.py"), "rb").read())
    for dep in getattr(m, "DEPENDS", []):
        h.update(open(os.path.join(HERE, "visuals", dep), "rb").read())
    return h.hexdigest()[:10]


def render_beat(job):
    """Render one beat to an H.264 clip (worker process)."""
    import slides
    sc, bi, path, n_chapters = job["scene"], job["beat"], job["path"], job["n_chapters"]
    b = sc["beats"][bi]
    _, fn = visual_fn(sc["visual"])
    nf = b["frames"]

    def slide():
        title = sc.get("title")
        return slides.Slide(sc["chapter_no"], sc["chapter"], title,
                            progress=(sc["chapter_index"], n_chapters) if title else None)

    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p", "-r", str(FPS)]
    fade = ["-vf", "fade=t=in:st=0:d=0.35:color=white"] if bi == 0 and sc.get("fade", True) else []
    tmp = path + ".tmp.mp4"
    if b.get("anim"):
        p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{slides.W}x{slides.H}", "-r", str(FPS), "-i", "-", *fade, *enc, tmp],
                             stdin=subprocess.PIPE)
        T = nf / FPS
        for k in range(nf):
            S = slide()
            fn(S, b["show"], t=k / FPS, T=T)
            p.stdin.write(S.rgb().tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError(f"ffmpeg failed for {path}")
    else:
        S = slide()
        fn(S, b["show"])
        png = path + ".png"
        S.save(png)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS), "-i", png,
                        "-frames:v", str(nf), *fade, *enc, tmp], check=True)
    os.replace(tmp, path)
    return path


def render_all(scenes, n_chapters, workers):
    seg_dir = os.path.join(BUILD, "segments")
    os.makedirs(seg_dir, exist_ok=True)
    prepared = set()
    jobs, paths = [], []
    for sc in scenes:
        m, _ = visual_fn(sc["visual"])
        if hasattr(m, "prepare") and m.__name__ not in prepared:
            m.prepare()
            prepared.add(m.__name__)
        sh = src_hash(sc["visual"])
        for bi, b in enumerate(sc["beats"]):
            key = hashlib.sha1(json.dumps([sc["id"], sc["visual"], sc.get("title"), sc["chapter"], bi,
                                           b["show"], bool(b.get("anim")), b["frames"], sh, n_chapters,
                                           sc["chapter_index"]], default=str).encode()).hexdigest()[:12]
            path = os.path.join(seg_dir, f"{sc['id']}__{bi:02d}__{key}.mp4")
            paths.append(path)
            if not os.path.exists(path):
                jobs.append({"scene": sc, "beat": bi, "path": path, "n_chapters": n_chapters})
    print(f"render: {len(jobs)} of {len(paths)} beat clips to render", flush=True)
    jobs.sort(key=lambda j: -j["scene"]["beats"][j["beat"]]["frames"] * (20 if j["scene"]["beats"][j["beat"]].get("anim") else 1))
    t0 = time.time()
    if jobs:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(render_beat, j): j for j in jobs}
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 10 == 0 or i == len(jobs):
                    print(f"  rendered {i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    return paths


def concat(paths, out):
    lst = out + ".txt"
    with open(lst, "w") as f:
        for p in paths:
            f.write(f"file '{p}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", out],
                   check=True)


def chapters_meta(scenes, chapters, path, t0=0.0):
    starts = {}
    for sc in scenes:
        starts.setdefault(sc["chapter_index"], sc["start"] - t0)
    ends = sorted(starts.items())
    total = scenes[-1]["end"] - t0
    with open(path, "w") as f:
        f.write(";FFMETADATA1\ntitle=CLANKER: a lecture on training-free relocalization and moved-object detection\n")
        for k, (ci, a) in enumerate(ends):
            z = ends[k + 1][1] if k + 1 < len(ends) else total
            f.write(f"\n[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(a * 1000)}\nEND={int(z * 1000)}\ntitle={chapters[ci]}\n")


def final_mux(video, audio, ass, meta, out):
    vf = f"ass={ass}"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", audio, "-i", meta,
                    "-map", "0:v", "-map", "1:a", "-map_metadata", "2", "-map_chapters", "2",
                    "-vf", vf, "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", out], check=True)


def transcript(scenes, chapters, path):
    with open(path, "w") as f:
        f.write("# CLANKER — lecture transcript\n")
        last = None
        for sc in scenes:
            if sc["chapter_index"] != last:
                f.write(f"\n## {chapters[sc['chapter_index']]}\n")
                last = sc["chapter_index"]
            m, s = divmod(int(sc["start"]), 60)
            f.write(f"\n**[{m:02d}:{s:02d}] {sc.get('title') or sc['id']}**\n\n")
            f.write(" ".join(s["text"] for b in sc["beats"] for s in b["sent"]) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", help="comma-separated scene ids: preview only these")
    ap.add_argument("--no-tts", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--plan", action="store_true", help="print the timeline and stop")
    args = ap.parse_args()
    chapters, scenes = load_lecture()
    dur, cache = run_tts(scenes, args.no_tts)
    total = timeline(scenes, dur)
    n_sent = sum(len(b["sent"]) for sc in scenes for b in sc["beats"])
    n_words = sum(len(s["text"].split()) for sc in scenes for b in sc["beats"] for s in b["sent"])
    print(f"{len(scenes)} scenes, {sum(len(sc['beats']) for sc in scenes)} beats, {n_sent} sentences, "
          f"{n_words} words, {total / 60:.1f} min", flush=True)
    if args.plan:
        for sc in scenes:
            print(f"  {sc['start'] / 60:6.2f}  {sc['id']:<28} {sc['end'] - sc['start']:6.1f} s")
        return
    sel = scenes
    if args.scenes:
        ids = args.scenes.split(",")
        sel = [sc for sc in scenes if sc["id"] in ids]
        if not sel:
            sys.exit("no such scene")
    os.makedirs(OUT, exist_ok=True)
    work = os.path.join(BUILD, "preview" if args.scenes else "full")
    os.makedirs(work, exist_ok=True)
    tag = "_".join(sc["id"] for sc in sel)[:80] if args.scenes else "clanker_lecture"
    if args.scenes:
        timeline(sel, dur)          # the preview starts at 0
    t0 = 0.0
    paths = render_all(sel, len(chapters), args.workers)
    end = sel[-1]["end"]
    video = os.path.join(work, tag + "_video.mp4")
    concat(paths, video)
    audio = os.path.join(work, tag + ".wav")
    mix_audio(sel, end, cache, audio, args.no_tts, t0=t0)
    cs = cues(sel, t0=t0)
    ass, srt = os.path.join(work, tag + ".ass"), os.path.join(work, tag + ".srt")
    write_subs(cs, ass, srt)
    meta = os.path.join(work, tag + ".meta")
    chapters_meta(sel, chapters, meta, t0=t0)
    out = os.path.join(work if args.scenes else OUT, tag + ".mp4")
    final_mux(video, audio, ass, meta, out)
    if not args.scenes:
        import shutil
        shutil.copy(srt, os.path.join(OUT, tag + ".srt"))
        transcript(scenes, chapters, os.path.join(OUT, "transcript.md"))
        json.dump([{"id": sc["id"], "start": sc["start"], "end": sc["end"],
                    "beats": [{"start": b["start"], "frames": b["frames"], "show": b["show"],
                               "sent": [{"text": s["text"], "spoken": s["spoken"], "start": s["start"],
                                         "dur": s["dur"], "key": s["key"]} for s in b["sent"]]}
                              for b in sc["beats"]]} for sc in scenes],
                  open(os.path.join(BUILD, "timeline.json"), "w"), indent=0)
    print("->", out)


if __name__ == "__main__":
    main()
