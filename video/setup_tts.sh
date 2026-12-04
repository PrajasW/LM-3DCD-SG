#!/usr/bin/env bash
# Narration voice for the video lecture: Kokoro-82M (Apache-2.0), voice af_heart, run offline on the GPU.
# Creates ~/venvs/tts from the project's Python 3.10 (kokoro needs Python < 3.13).
set -euxo pipefail
~/miniconda3/envs/mrproj/bin/python -m venv ~/venvs/tts
~/venvs/tts/bin/pip install -q --upgrade pip
~/venvs/tts/bin/pip install -q torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
~/venvs/tts/bin/pip install -q kokoro==0.9.4 misaki==0.9.4 transformers==4.48.3 soundfile==0.14.0
~/venvs/tts/bin/python -m spacy download en_core_web_sm || true
# the voice weights (hexgrad/Kokoro-82M) are fetched from Hugging Face on first use
