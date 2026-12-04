"""Fast layout preview: render every beat of some scenes as PNG (animated beats at start, middle and end) and a
contact sheet with the narration under each frame.

  python video/preview.py --scenes title,roadmap        -> video/build/preview_png/sheet.png
"""
import argparse
import json
import os
import sys
import textwrap
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build  # noqa: E402

OUTD = os.path.join(build.BUILD, "preview_png")


def render(job):
    try:
        return _render(job)
    except Exception:
        import traceback
        raise RuntimeError(f"{job[0]['id']} beat {job[1]}:\n" + traceback.format_exc())


def _render(job):
    import slides
    sc, bi, k, t, T, path = job
    b = sc["beats"][bi]
    _, fn = build.visual_fn(sc["visual"])
    title = sc.get("title")
    S = slides.Slide(sc["chapter_no"], sc["chapter"], title,
                     progress=(sc["chapter_index"], job_n[0]) if title else None)
    if b.get("anim"):
        fn(S, b["show"], t=t, T=T)
    else:
        fn(S, b["show"])
    S.save(path)
    return path


job_n = [14]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="sheet.png")
    args = ap.parse_args()
    chapters, scenes = build.load_lecture()
    job_n[0] = len(chapters)
    durf = os.path.join(build.BUILD, "audio", "durations.json")
    dur = json.load(open(durf)) if os.path.exists(durf) else {}
    est = {s["key"]: max(1.2, 0.066 * len(s["spoken"])) for sc in scenes for b in sc["beats"] for s in b["sent"]}
    est.update({k: v for k, v in dur.items() if k in est})
    build.timeline(scenes, est)
    ids = args.scenes.split(",") if args.scenes != "all" else [sc["id"] for sc in scenes]
    sel = [sc for sc in scenes if sc["id"] in ids]
    os.makedirs(OUTD, exist_ok=True)
    for sc in sel:
        m, _ = build.visual_fn(sc["visual"])
        if hasattr(m, "prepare"):
            m.prepare()
    jobs, caps = [], []
    for sc in sel:
        for bi, b in enumerate(sc["beats"]):
            T = b["frames"] / build.FPS
            ts = [0.0, T * 0.5, T - 1 / build.FPS] if b.get("anim") else [None]
            for k, t in enumerate(ts):
                path = os.path.join(OUTD, f"{sc['id']}_{bi:02d}_{k}.png")
                jobs.append((sc, bi, k, t, T, path))
                cap = f"{sc['id']} #{bi} show={b['show']}" + (f" t={t:.1f}/{T:.1f}" if t is not None else "")
                caps.append((path, cap, " ".join(s["text"] for s in b["sent"])))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(render, jobs))
    sheet(caps, os.path.join(OUTD, args.out))


def sheet(caps, out, cols=3, tw=640):
    from PIL import Image, ImageDraw, ImageFont
    th = tw * 9 // 16
    capt_h = 92
    rows = (len(caps) + cols - 1) // cols
    im = Image.new("RGB", (cols * tw, rows * (th + capt_h)), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype("DejaVuSans.ttf", 14)
    fontb = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    for k, (path, cap, text) in enumerate(caps):
        r, c = divmod(k, cols)
        x, y = c * tw, r * (th + capt_h)
        im.paste(Image.open(path).convert("RGB").resize((tw, th), Image.LANCZOS), (x, y))
        d.text((x + 6, y + th + 4), cap, fill="#002060", font=fontb)
        for li, ln in enumerate(textwrap.wrap(text, 84)[:4]):
            d.text((x + 6, y + th + 22 + li * 17), ln, fill="#333", font=font)
    im.save(out)
    print(out, im.size)


if __name__ == "__main__":
    main()
