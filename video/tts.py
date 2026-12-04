"""Synthesise narration sentences with Kokoro-82M (runs in ~/venvs/tts).

usage: python tts.py jobs.json cache_dir [--voice af_heart] [--speed 1.0]
jobs.json: [{"key": ..., "text": spoken text}, ...]; writes cache_dir/<key>.wav (24 kHz mono, float32) for every
job whose wav is missing, then cache_dir/durations.json {key: seconds} for all jobs.
"""
import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

SR = 24000


def trim(a, thresh=0.004, pad=0.06):
    """Cut leading/trailing near-silence, keep `pad` seconds on each side."""
    idx = np.nonzero(np.abs(a) > thresh)[0]
    if len(idx) == 0:
        return a
    p = int(pad * SR)
    return a[max(0, idx[0] - p): min(len(a), idx[-1] + p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("cache")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args()
    jobs = json.load(open(args.jobs))
    os.makedirs(args.cache, exist_ok=True)
    todo = [j for j in jobs if not os.path.exists(os.path.join(args.cache, j["key"] + ".wav"))]
    if todo:
        from kokoro import KPipeline
        pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
        for i, j in enumerate(todo):
            chunks = [r.audio.numpy() for r in pipe(j["text"], voice=args.voice, speed=args.speed,
                                                    split_pattern=None) if r.audio is not None]
            if not chunks:
                sys.exit(f"no audio for {j['key']}: {j['text']!r}")
            a = trim(np.concatenate(chunks).astype(np.float32))
            sf.write(os.path.join(args.cache, j["key"] + ".wav"), a, SR, subtype="FLOAT")
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"tts {i + 1}/{len(todo)}", flush=True)
    dur = {j["key"]: sf.info(os.path.join(args.cache, j["key"] + ".wav")).duration for j in jobs}
    json.dump(dur, open(os.path.join(args.cache, "durations.json"), "w"))


if __name__ == "__main__":
    main()
