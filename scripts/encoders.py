"""Point-cloud encoders for scripts/predict_utonia.py --encoder (runs in the Utonia venv).

All three are Point Transformer V3 encoders from the same group, pretrained without labels, each with its released
linear ScanNet-20 head (trained by the authors on ScanNet labels). They are used identically: features of every
un-pooling level are concatenated back to full resolution (as in each repo's demo/2_sem_seg.py), the head gives
class probabilities, and FlashAttention is off (the RTX 2080 Ti is Turing), with 1024-point attention patches.

  utonia    Zhang et al., ICML 2026   ~/.cache/utonia/ckpt    (scripts/setup_utonia.sh)    input scaled by --scale
  sonata    Wu et al., CVPR 2025      ~/.cache/encoders/ckpt  (scripts/setup_encoders.sh)  ScanNet-scale input as is
  concerto  Zhang et al., NeurIPS 2025 (large; the only size with a ScanNet head), same as sonata
"""
import importlib
import os

import torch
import torch.nn as nn

ENCODERS = {  # name -> (python package, encoder checkpoint, linear ScanNet-20 head checkpoint)
    "utonia": ("utonia", "~/.cache/utonia/ckpt/utonia.pth", "~/.cache/utonia/ckpt/utonia_linear_prob_head_sc.pth"),
    "sonata": ("sonata", "~/.cache/encoders/ckpt/sonata.pth", "~/.cache/encoders/ckpt/sonata_linear_prob_head_sc.pth"),
    "concerto": ("concerto", "~/.cache/encoders/ckpt/concerto_large.pth",
                 "~/.cache/encoders/ckpt/concerto_large_linear_prob_head_sc.pth"),
}


class SegHead(nn.Module):
    def __init__(self, backbone_out_channels, num_classes):
        super().__init__()
        self.seg_head = nn.Linear(backbone_out_channels, num_classes)

    def forward(self, x):
        return self.seg_head(x)


def chunk_attention(pkg, budget=2 << 30):
    """Without FlashAttention, Sonata's and Concerto's SerializedAttention (identical code in both packages) forms the
    (patches, heads, K, K) score tensor of all patches at once; for Concerto-large on the largest 3RScan scans
    (~0.5M input points) that needs more than the 11 GB of the RTX 2080 Ti. This forward runs the same operations
    over chunks of patches, so each score tensor stays under `budget` bytes. When everything fits in one chunk it is
    exactly the package's code path. Utonia's attention (with RoPE) is not touched."""
    mod = pkg.model

    def forward(self, point):
        assert not self.enable_flash and not self.enable_rpe and not self.training
        self.patch_size = min(mod.offset2bincount(point.offset).min().tolist(), self.patch_size_max)
        H, K, C = self.num_heads, self.patch_size, self.channels
        pad, unpad, _ = self.get_padding_and_inverse(point)
        order = point.serialized_order[self.order_index][pad]
        inverse = unpad[point.serialized_inverse[self.order_index]]
        qkv = self.qkv(point.feat)[order]
        q, k, v = qkv.reshape(-1, K, 3, H, C // H).permute(2, 0, 3, 1, 4).unbind(dim=0)  # (N', H, K, C')
        if self.upcast_attention:
            q, k = q.float(), k.float()
        step = max(1, budget // (H * K * K * 4))
        out = []
        for s in range(0, q.shape[0], step):
            attn = (q[s:s + step] * self.scale) @ k[s:s + step].transpose(-2, -1)
            if self.upcast_softmax:
                attn = attn.float()
            attn = self.attn_drop(self.softmax(attn)).to(qkv.dtype)
            out.append(attn @ v[s:s + step])
            del attn
        feat = torch.cat(out).transpose(1, 2).reshape(-1, C)[inverse]
        point.feat = self.proj_drop(self.proj(feat))
        return point

    mod.SerializedAttention.forward = forward


def load_encoder(name, patch=1024, scale=0.5):
    """(model, head, transform) on the GPU in eval mode. `scale` only applies to Utonia, whose default transform
    takes it (0.5 for indoor scenes, as in its demo); Sonata and Concerto expect metric ScanNet-scale input."""
    pkg_name, ckpt, head_ckpt = ENCODERS[name]
    pkg = importlib.import_module(pkg_name)
    if name != "utonia":
        chunk_attention(pkg)
    pkg.utils.set_seed(0)
    model = pkg.model.load(os.path.expanduser(ckpt),
                           custom_config=dict(enable_flash=False, enc_patch_size=[patch] * 5)).cuda().eval()
    h = pkg.model.load(os.path.expanduser(head_ckpt), ckpt_only=True)
    head = SegHead(**h["config"]).cuda().eval()
    head.load_state_dict(h["state_dict"])
    transform = pkg.transform.default(scale) if name == "utonia" else pkg.transform.default()
    return model, head, transform
