#!/bin/bash
# Environment for scripts/predict_utonia.py: Utonia (Zhang et al., ICML 2026; github.com/Pointcept/Utonia, code
# Apache-2.0, weights CC-BY-NC-4.0) in its own venv, since it needs spconv + torch-scatter.
#   - venv at $UTONIA_VENV (default ~/venvs/utonia) on a Python 3.10 interpreter ($PY, default the mrproj env's);
#   - torch 2.5.0+cu124, torch-scatter, spconv-cu124; no FlashAttention (the RTX 2080 Ti is Turing, sm_75), so the
#     model is loaded with enable_flash=False;
#   - Utonia's code is fetched file by file from GitHub (git clone is slow on the cluster) and installed;
#   - weights (utonia.pth, 549 MB; utonia_linear_prob_head_sc.pth, ScanNet-20 linear head) go to ~/.cache/utonia/ckpt.
# Neither code nor weights are committed.
set -euo pipefail
V=${UTONIA_VENV:-$HOME/venvs/utonia}
PY=${PY:-$HOME/miniconda3/envs/mrproj/bin/python}
SRC=${UTONIA_SRC:-$HOME/.cache/utonia/src}
CKPT=$HOME/.cache/utonia/ckpt

[ -x "$V/bin/python" ] || "$PY" -m venv "$V"
"$V/bin/pip" install -q --upgrade pip
# torch/torchvision pinned in every call: timm would otherwise pull a newer torch (built for CUDA 13) from PyPI
PIN=(torch==2.5.0 torchvision==0.20.0 --extra-index-url https://download.pytorch.org/whl/cu124)
"$V/bin/pip" install torch==2.5.0 torchvision==0.20.0 --index-url https://download.pytorch.org/whl/cu124
"$V/bin/pip" install torch-scatter "${PIN[@]}" -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
"$V/bin/pip" install spconv-cu124 timm addict huggingface_hub scipy "numpy==1.26.4" plyfile einops "${PIN[@]}"

mkdir -p "$SRC" "$CKPT"
"$V/bin/python" - "$SRC" <<'EOF'
import json, os, sys, urllib.request
dst = sys.argv[1]
tree = json.load(urllib.request.urlopen("https://api.github.com/repos/Pointcept/Utonia/git/trees/main?recursive=1"))
for x in tree["tree"]:
    if x["type"] == "blob" and (x["path"].startswith("utonia/") or x["path"] in ("setup.py", "LICENSE")):
        p = os.path.join(dst, x["path"])
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        urllib.request.urlretrieve("https://raw.githubusercontent.com/Pointcept/Utonia/main/" + x["path"], p)
print("fetched Utonia code ->", dst)
EOF
"$V/bin/pip" install --no-deps --no-build-isolation "$SRC"

for f in utonia.pth utonia_linear_prob_head_sc.pth; do
  [ -s "$CKPT/$f" ] || curl -sL -o "$CKPT/$f" "https://huggingface.co/Pointcept/Utonia/resolve/main/$f"
done
"$V/bin/python" -c "import torch, torch_scatter, spconv, utonia; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
