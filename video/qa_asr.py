"""Pronunciation check: transcribe every narration sentence with Whisper and compare with the spoken text.

usage: ~/venvs/tts/bin/python video/qa_asr.py [--model openai/whisper-small] [--thresh 0.15]
Reads video/build/tts_jobs.json and the cached wavs; writes video/build/qa/asr.csv (worst first) and prints the
sentences whose word error rate is above the threshold. Both texts go through Whisper's English normalizer, so
"eighty-nine point one percent" and "89.1%" compare equal.
"""
import argparse
import csv
import json
import os

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "build")


def wer(ref, hyp):
    r, h = ref.split(), hyp.split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d[0] = d.copy(), i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--thresh", type=float, default=0.15)
    args = ap.parse_args()
    import torch
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=args.model, device=0 if torch.cuda.is_available() else -1,
                   torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    norm = asr.tokenizer._normalize   # Whisper's English text normalizer
    jobs = json.load(open(os.path.join(BUILD, "tts_jobs.json")))
    rows = []
    for k, j in enumerate(jobs):
        a, sr = sf.read(os.path.join(BUILD, "audio", j["key"] + ".wav"), dtype="float32")
        n = int(len(a) * 16000 / sr)                                # Whisper expects 16 kHz
        a = np.interp(np.arange(n) * sr / 16000, np.arange(len(a)), a).astype(np.float32)
        hyp = asr({"raw": a, "sampling_rate": 16000}, generate_kwargs={"language": "en", "task": "transcribe"})["text"]
        r, h = norm(j["text"]), norm(hyp)
        rows.append((wer(r, h), j["key"], j["text"], hyp.strip()))
        if (k + 1) % 50 == 0:
            print(f"asr {k + 1}/{len(jobs)}", flush=True)
    rows.sort(key=lambda x: -x[0])
    os.makedirs(os.path.join(BUILD, "qa"), exist_ok=True)
    with open(os.path.join(BUILD, "qa", "asr.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wer", "key", "spoken", "heard"])
        w.writerows(rows)
    bad = [r for r in rows if r[0] > args.thresh]
    print(f"{len(rows)} sentences, mean WER {np.mean([r[0] for r in rows]):.3f}, {len(bad)} above {args.thresh}")
    for r in bad:
        print(f"\n{r[0]:.2f}  {r[1]}\n  spoken: {r[2]}\n  heard:  {r[3]}")


if __name__ == "__main__":
    main()
