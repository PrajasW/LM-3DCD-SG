#!/bin/bash
# Sonata (Wu et al., CVPR 2025; github.com/facebookresearch/sonata) and Concerto (Zhang et al., NeurIPS 2025;
# github.com/Pointcept/Concerto) for `scripts/predict_utonia.py --encoder sonata|concerto`.
#   - Both are Point Transformer V3 encoders from the same group as Utonia, with the same dependencies, so they are
#     installed into the Utonia venv ($UTONIA_VENV, default ~/venvs/utonia; run scripts/setup_utonia.sh first).
#   - Code: GitHub tarballs at the pinned commits below (codeload; the GitHub API is rate-limited on the cluster).
#     Installed with --no-deps, so torch 2.5.0+cu124 in the venv is left as it is.
#   - Weights from Hugging Face to ~/.cache/encoders/ckpt: the encoder and its released linear ScanNet-20 head
#     (facebook/sonata: sonata.pth + sonata_linear_prob_head_sc.pth; Pointcept/Concerto: concerto_large.pth +
#     concerto_large_linear_prob_head_sc.pth, the only Concerto size with a ScanNet head).
# Neither code nor weights are committed.
set -euo pipefail
V=${UTONIA_VENV:-$HOME/venvs/utonia}
SRC=${ENC_SRC:-$HOME/.cache/encoders/src}
CKPT=$HOME/.cache/encoders/ckpt
SONATA_COMMIT=18c09ff8d713494f78a8213792262b910977a65d
CONCERTO_COMMIT=5b41117160cdd92c3538be1911277b17e7ef5871

[ -x "$V/bin/python" ] || { echo "no venv at $V: run scripts/setup_utonia.sh first" >&2; exit 1; }
mkdir -p "$SRC" "$CKPT"

fetch() {  # fetch <owner/repo> <commit> <name>
  local d="$SRC/$3"
  rm -rf "$d" && mkdir -p "$d"
  curl -sfL --retry 3 "https://codeload.github.com/$1/tar.gz/$2" | tar -xz -C "$d" --strip-components=1
  echo "$2" > "$d/COMMIT"
  "$V/bin/pip" install -q --no-deps --no-build-isolation "$d"
  echo "installed $1 @ ${2:0:7}"
}
fetch facebookresearch/sonata "$SONATA_COMMIT" sonata
fetch Pointcept/Concerto "$CONCERTO_COMMIT" concerto

dl() {  # dl <hf repo> <file>
  [ -s "$CKPT/$2" ] || curl -sfL --retry 3 -o "$CKPT/$2" "https://huggingface.co/$1/resolve/main/$2"
  echo "$CKPT/$2 $(du -h --apparent-size "$CKPT/$2" | cut -f1)"
}
dl facebook/sonata sonata.pth
dl facebook/sonata sonata_linear_prob_head_sc.pth
dl Pointcept/Concerto concerto_large.pth
dl Pointcept/Concerto concerto_large_linear_prob_head_sc.pth

"$V/bin/python" -c "import sonata, concerto, utonia, torch; print('ok: sonata, concerto, utonia; torch', torch.__version__)"
