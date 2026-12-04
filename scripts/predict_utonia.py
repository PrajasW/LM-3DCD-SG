"""Per-vertex class probabilities and per-superpoint features of a point-cloud encoder for every scan (cached for
lifelong/segment.py). --encoder picks Utonia (default), Sonata or Concerto (scripts/encoders.py); everything else,
including the timing, is the same for all three.

Runs in its own environment (scripts/setup_utonia.sh, plus scripts/setup_encoders.sh for Sonata and Concerto; they
need spconv + torch-scatter). Each scan is processed in its own frame, which in 3RScan is gravity-aligned (z up), as
the encoders expect; the protocol's random transform is applied
later, to points and predicted ids together. Nothing here uses the ground-truth labels.

Input per scan: the vertices, colours and faces of labels.instances.annotated.v2.ply (labels ignored) and the
label-free superpoints of mesh.refined.0.010000.segs.v2.json. With --spacing > 0 the mesh faces are also sampled at
about that spacing, so the network sees a denser surface; only the vertices' outputs are kept.

Output <out>/<scan_id>.npz:
  prob     (N, 20) float16  ScanNet-20 class probabilities per vertex (lifelong.segment.CLASS_NAMES order)
  sp       (N,)    int32    superpoint index per vertex, 0..S-1
  sp_feat  (S, D)  float16  mean feature per superpoint, projected on its top-D right singular vectors (no centring,
                            so dot products and cosines of the full features are kept up to the truncation)
  time_s   float            whole per-scan stage as a robot would run it, from loaded mesh to class probabilities and
                            superpoint features in CPU memory: normals, optional face sampling, transform, GPU forward
                            and head (CUDA-synchronised), superpoint pooling. Excludes file I/O, the one-off model load,
                            and the SVD that only compresses the cache.
  net_time_s float          the network part alone (transform + forward + head)

usage: python scripts/predict_utonia.py --roots data/3RScan data/3RScan_dev --out data/pred_seg/utonia
       python scripts/predict_utonia.py --encoder sonata --roots data/3RScan --out data/pred_seg/sonata
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from plyfile import PlyData

from encoders import ENCODERS, load_encoder

LABEL_PLY = "labels.instances.annotated.v2.ply"
SEGS = "mesh.refined.0.010000.segs.v2.json"


def read_mesh(scan_dir):
    ply = PlyData.read(os.path.join(scan_dir, LABEL_PLY))
    v = ply["vertex"].data
    pts = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32)
    col = np.stack([v["red"], v["green"], v["blue"]], 1).astype(np.float32)
    faces = np.stack(ply["face"].data["vertex_indices"]).astype(np.int64)
    with open(os.path.join(scan_dir, SEGS)) as f:
        seg = np.asarray(json.load(f)["segIndices"])
    assert len(seg) == len(pts), "superpoints do not match the vertices"
    _, sp = np.unique(seg, return_inverse=True)
    return pts, col, faces, sp.astype(np.int32)


def vertex_normals(pts, faces):
    fn = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])  # area-weighted
    vn = np.zeros_like(pts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12), fn


def sample_faces(pts, col, faces, fn, spacing, rng):
    """Points on the mesh faces, about one per spacing^2 of area, with interpolated colour and the face normal."""
    area = 0.5 * np.linalg.norm(fn, axis=1)
    k = rng.poisson(area / spacing ** 2)
    idx = np.repeat(np.arange(len(faces)), k)
    if len(idx) == 0:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
    u, w = rng.random((2, len(idx)))
    flip = u + w > 1
    u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
    bary = np.stack([1 - u - w, u, w], 1)[:, :, None]
    f = faces[idx]
    p = (pts[f] * bary).sum(1)
    c = (col[f] * bary).sum(1)
    n = fn[idx] / np.maximum(np.linalg.norm(fn[idx], axis=1, keepdims=True), 1e-12)
    return p.astype(np.float32), c.astype(np.float32), n.astype(np.float32)


@torch.inference_mode()
def predict(model, head, transform, pts, col, nrm):
    point = transform({"coord": pts.copy(), "color": col.copy(), "normal": nrm.copy()})
    for key in point.keys():
        if isinstance(point[key], torch.Tensor):
            point[key] = point[key].cuda(non_blocking=True)
    point = model(point)
    while "pooling_parent" in point.keys():
        parent = point.pop("pooling_parent")
        inverse = point.pop("pooling_inverse")
        parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
        point = parent
    feat = point.feat[point.inverse]          # back to every input point
    prob = torch.softmax(head(feat), dim=-1)
    return feat, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="utonia", choices=sorted(ENCODERS))
    ap.add_argument("--roots", nargs="+", required=True, help="folders with one sub-folder per scan")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="Utonia only: coordinate scale before its 1 cm grid (demo: 0.5)")
    ap.add_argument("--spacing", type=float, default=0.0, help="also sample mesh faces at this spacing (m); 0 = off")
    ap.add_argument("--dim", type=int, default=128, help="stored superpoint feature dimension")
    ap.add_argument("--patch", type=int, default=1024, help="attention patch size (no FlashAttention on Turing)")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these scan ids")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    model, head, transform = load_encoder(args.encoder, args.patch, args.scale)

    scans = [(r, s) for r in args.roots for s in sorted(os.listdir(r))
             if os.path.exists(os.path.join(r, s, LABEL_PLY)) and (args.only is None or s in args.only)]
    warm = False
    for k, (root, sid) in enumerate(scans):
        out = os.path.join(args.out, f"{sid}.npz")
        if os.path.exists(out) and not args.overwrite:
            continue
        pts, col, faces, sp = read_mesh(os.path.join(root, sid))
        if not warm:   # one untimed pass: CUDA context, kernel selection and allocator warm-up are one-off costs
            predict(model, head, transform, pts, col, vertex_normals(pts, faces)[0])
            warm = True
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        nrm, fn = vertex_normals(pts, faces)
        rng = np.random.default_rng(0)
        if args.spacing > 0:
            p2, c2, n2 = sample_faces(pts, col, faces, fn, args.spacing, rng)
            P, C, N = np.concatenate([pts, p2]), np.concatenate([col, c2]), np.concatenate([nrm, n2])
        else:
            P, C, N = pts, col, nrm
        t = time.perf_counter()
        feat, prob = predict(model, head, transform, P, C, N)
        torch.cuda.synchronize()
        t_net = time.perf_counter() - t
        feat, prob = feat[: len(pts)], prob[: len(pts)]
        # per-superpoint mean features (part of the method), then class probabilities and features to the CPU
        S = int(sp.max()) + 1
        spt = torch.as_tensor(sp, device=feat.device, dtype=torch.long)
        F = torch.zeros(S, feat.shape[1], device=feat.device).index_add_(0, spt, feat.float())
        F /= torch.bincount(spt, minlength=S).clamp(min=1)[:, None].float()
        prob_np, F_np = prob.cpu().numpy(), F.cpu().numpy()
        t_all = time.perf_counter() - t0
        # storage only: reduce the superpoint features to D dims without centring (keeps dot products)
        U, sv, Vt = torch.linalg.svd(F, full_matrices=False)
        D = min(args.dim, len(sv))
        Fd = F @ Vt[:D].T
        kept = float((sv[:D] ** 2).sum() / (sv ** 2).sum())
        np.savez_compressed(out, prob=prob_np.astype(np.float16), sp=sp,
                            sp_feat=Fd.cpu().numpy().astype(np.float16), time_s=t_all, net_time_s=t_net,
                            n_input=len(P), energy_kept=kept)
        print(f"[{k + 1}/{len(scans)}] {sid} N={len(pts)} in={len(P)} S={S} stage {t_all:.2f}s net {t_net:.2f}s "
              f"energy={kept:.3f}", flush=True)
        del feat, prob, F, F_np
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
