# LM-3DCD-SG: Lifelong Mapping & 3D Change Detection on Object-Level Scene Graphs

Training-free relocalization and change detection for a robot that revisits a changing indoor scene with a map from an
earlier visit. The map is an object-level 3D scene graph. On every visit the robot builds a graph of what it currently sees,
matches it to the map, recovers its pose without an initial guess, labels each object as static, moved, added, removed or
not observed, and edits the map per object.

CS7.503 Mobile Robotics (IIIT Hyderabad) course project by **Ch Shreyash** (2024121008), **Farzana S** (2024121006) and
**Prajas Wadekar** (2024121009).

| Document | File |
|---|---|
| **Final report**: *Lifelong Mapping & 3D Change Detection* (final submission) | [`report/final.pdf`](report/final.pdf) (source [`report/final.tex`](report/final.tex), bibliography [`report/final_references.bib`](report/final_references.bib); on Overleaf as `final.tex`, uploaded with [`scripts/overleaf_push.py`](scripts/overleaf_push.py)) |
| **Video lecture** (42 min, subtitles, 14 chapters) | embedded below and on the [project page](https://prajasw.github.io/LM-3DCD-SG/#video); file [`docs/video/lecture.mp4`](docs/video/lecture.mp4), transcript [`video/out/transcript.md`](video/out/transcript.md) |
| **Project page** | <https://prajasw.github.io/LM-3DCD-SG/> (source in [`docs/`](docs/)) |
| **Mid-submission report (Phase 1)** | [`report/main.pdf`](report/main.pdf) (LaTeX source in [`report/`](report/)) |
| Proposal and timeline | [`docs/proposal_timeline.pdf`](docs/proposal_timeline.pdf) (course LaTeX template: [`docs/proposal_timeline.tex`](docs/proposal_timeline.tex)) |

### Video lecture (watch)

[![Video lecture: click to play](docs/img/video_thumb.jpg)](https://prajasw.github.io/LM-3DCD-SG/#video)

<video src="https://prajasw.github.io/LM-3DCD-SG/video/lecture.mp4" controls width="100%"></video>


**Status (Dec 2026)**

| Phase | Due | Scope | Status |
|---|---|---|---|
| Phase 1 | mid-submission, Oct 26 | data loading, graph construction, Steps 1–3, two-visit relocalization, baselines | ✅ done (full validation split, Nov 4) |
| Phase 2 | final, Nov 23 | Steps 1–3 on predicted segmentation from three pretrained encoders (Utonia, Sonata, Concerto) | ✅ done (full validation split, Dec 3) |
| | | Step 4, moved objects | ✅ done, on the annotated segments |
| | | Step 5 | dropped (Dec 3) |
| Demo | Nov 26 | relocalization, change detection and map editing on 3RScan rooms | planned |

The mid-submission report describes Phase 1 on the annotated segments. This README also has the results on predicted segmentation.

![pipeline](docs/img/pipeline.png)

---

## Method

**Segmentation.** Our method takes an object segmentation of each scan as input. **Ours** is given the 3RScan annotation. Without it, a frozen pretrained point-cloud encoder provides the segmentation, and we report three such variants side by side: **Ours + Utonia**, **Ours + Sonata** and **Ours + Concerto**.

| Encoder | Venue | Pretraining (no labels) | Parameters | Feature size |
|---|---|---|---|---|
| [Utonia](https://arxiv.org/abs/2603.03283) | ICML 2026 | one encoder for indoor, outdoor, object and CAD point clouds | 137M | 1386 |
| [Sonata](https://github.com/facebookresearch/sonata) | CVPR 2025 | self-distillation on 3D point clouds | 108M | 1232 |
| [Concerto](https://github.com/Pointcept/Concerto) (large) | NeurIPS 2025 | joint 2D–3D self-distillation | 208M | 1728 |

All three are Point Transformer V3 encoders from the same group, each with the linear ScanNet-20 head its authors released. Nothing is trained or fine-tuned here. Each scan is segmented on its own, in its gravity-aligned frame, before the protocol's random transform is applied ([`lifelong/segment.py`](lifelong/segment.py), [`scripts/predict_utonia.py`](scripts/predict_utonia.py) `--encoder`, [`scripts/encoders.py`](scripts/encoders.py)):
1. The encoder and its head run on the mesh vertices, optionally plus points sampled on the mesh faces every 2 cm. This gives class probabilities and a feature per vertex. The features of all decoder levels are concatenated, as in the authors' demos.
2. Probabilities and features are averaged over the label-free superpoints that ship with 3RScan (`mesh.refined.0.010000.segs.v2.json`). Each superpoint takes its most likely class. Floor and wall become structure, and a height rule marks the ceiling.
3. Neighbouring superpoints (within a radius) of the same class are merged greedily while the cosine similarity of their mean features stays above a threshold. Regions under 50 points are merged into a neighbour or dropped.

**Thresholds, per encoder, on train only.** Feature threshold × radius (7 × 3) and input (vertices, or vertices + 2 cm face samples) were chosen on the 78 *train* pairs of `configs/tune_moved.yaml` ([`scripts/tune_segmentation.py`](scripts/tune_segmentation.py)). The rule was the same for every encoder: highest success at 20 cm / 20°, ties broken by AP@50, then by the cheaper input. The choices were frozen in [`configs/seg/`](configs/seg/) before each encoder's validation run.

| Encoder | Input | Feature threshold / radius | Train succ. 20cm/20° | Best with the other input | Train AP@50 | Pieces per annotated object |
|---|---|---|---|---|---|---|
| Utonia | vertices + 2 cm face samples | 0.90 / 5 cm | 88.5% | 85.9% (vertices) | 6.9 | 2.5 |
| Sonata | vertices + 2 cm face samples | 0.90 / 3 cm | 88.5% | 87.2% (vertices) | 2.4 | 3.8 |
| Concerto | vertices | 0.90 / 10 cm | 88.5% | 87.2% (with face samples) | 5.4 | 2.9 |
| *Ours (annotation)* | – | – | *88.5%* | – | – | *1* |

All three encoders tie with the annotation on the training pairs (69 of 78), so the training split does not rank them. Across the 42 settings tried per encoder, success ranged from 69% (Utonia), 76% (Sonata) and 74% (Concerto) up to 88.5%. The best settings over-segment on purpose: settings that cut closer to one piece per object (Utonia AP@50 near 30) relocalized worse, at 69–85%. Grids: [`results/tune_seg/`](results/tune_seg/).

**Graph construction.**
- Inputs per scan: the segments and classes from the step above (for Ours, the annotated 3RScan instances and labels), and the 3DSSG relations when they exist (annotated segments only).
- Floor, wall and ceiling segments become structural nodes. Every other segment with at least 50 points becomes an object node, which stores its points, centroid $\mathbf c$, class, height above the fitted floor plane $h$, and change history.
- Object extents $\mathbf e$ do not depend on the robot's pose:
  - the vertical extent is measured along the floor normal;
  - the two horizontal extents come from the minimum-area bounding rectangle of the object's footprint. PCA axes are unstable for square footprints.
- Edges are 3DSSG relations plus proximity edges.

**Step 1: candidate matches.** Objects of the same class are compared with

$$\kappa(a,b)=\sum_{k=1}^{3}\bigl|\log(e_{a,k}+\epsilon)-\log(e_{b,k}+\epsilon)\bigr|+\frac{|h_a-h_b|}{\sigma_h}.$$

Each object keeps its $k=3$ cheapest counterparts, in both directions. Identical objects therefore get several candidates, and the choice between them is left to geometry in Step 2.

**Step 2: largest consistent set.** Two candidate matches $(a,b)$ and $(a',b')$ are compatible when three conditions hold:
- they are one-to-one;
- the distance between the two objects is the same in both visits;
- the height difference between the two objects is the same in both visits.

Each test uses the tolerance $\tau=\varepsilon+\beta(r+r')$, where the $r$ terms are the object radii, because the centroid of a partly seen large object shifts. The maximum clique of the compatibility graph is the **static set** $S$. Re-solving on the remaining candidates gives further cliques, which are candidate groups of objects that **moved together** (input to Step 4).

**Step 3: pose.**
1. Solve a weighted Kabsch/Umeyama alignment on the centroids of $S$, with the two floor normals added as an extra direction pair. The normal term is weighted by the weighted variance of the visit centroids, so it counts as much as their spread.
2. Refine with point-to-plane ICP on the points of $S$ and the floor, walls and ceiling.
3. Return failure ($\bot$) instead of a pose if $|S|<3$, the centroids are collinear, or the ICP fitness is below 0.3.

All parameters are in [`configs/default.yaml`](configs/default.yaml). The parameters of Steps 1–3 were chosen on annotated segments of 6 **train** rooms ([`configs/dev.yaml`](configs/dev.yaml)) and were not re-tuned for predicted segmentation. The segmentation thresholds were chosen on the 78 train pairs above. Nothing was tuned on the validation pairs.

The height test rejects matches that only fit with the scene upside down. It does **not** reject a reflection through a vertical plane, which keeps every distance and height difference; nothing in Steps 1–3 checks for that case yet.

<p align="center"><img src="docs/img/scene_graphs.png" width="80%"></p>

## Evaluation protocol

Every method sees exactly the same input:
- **Pairs.** A 3RScan reference scan is the map and one of its rescans is the new visit. Ours (and the Phase 1 results) uses the annotated segments; Ours + an encoder segments both scans with that encoder.
- **Random transform.** Each pair has one stored random rigid transform: a uniform rotation on SO(3) and a translation drawn from U(−2, 2)³ m. It is applied to the rescan before any method sees it ([`data/pairs_val_full.json`](data/pairs_val_full.json); the earlier 17-pair subset is [`data/pairs_val.json`](data/pairs_val.json)). The one exception is the segmentation stage. The encoder segments each scan in the scan's own gravity-aligned frame, as it could with an IMU, and the transform is then applied to the points and segment ids together. Steps 1–3 see only the transformed scan.
- **Ground truth.** $\mathbf T^\star = \mathbf T_{\text{rescan}\to\text{ref}}\,\mathbf T_\text{rand}^{-1}$, using the transform from `3RScan.json`, which is stored column-major. It is used only for scoring.
- **Metrics:**
  - success at the RIO thresholds, 10 cm / 10° and 20 cm / 20°;
  - registration recall (RMSE of the visit's points below 0.2 m, as in SGAligner, SG-PGM and SG-Reg);
  - median rotation (RRE) and translation (RTE) error;
  - time, counted two ways (see below).
- **Time.**
  - **Time per pair** processes both scans from scratch. For Ours + an encoder that is segmenting both scans, building both graphs and Steps 1–3; for Ours it is both graphs and Steps 1–3, since the segmentation is given. This is the same accounting as the FPFH baselines, which compute features for both clouds on every pair.
  - **Time online** assumes the map side was processed once and cached, as in lifelong use. For Ours + an encoder that is segmenting the new scan, building its graph and Steps 1–3. The FPFH baselines get the same allowance: their map features are cached too.
  - Reading the PLY files is excluded for every method. The 3RScan superpoints come precomputed, and their cost is not counted.
  - The encoders run on the GPU (RTX 2080 Ti) without FlashAttention, which needs a newer GPU. The rest of our method and both FPFH baselines run on the CPU; SGAligner and SG-PGM use the GPU.
  - All methods were timed on the same node (gnode067), one run at a time.
- **Failures.** A pair on which a method declines to return a pose counts as a failure.
- **Aligned run.** A second run gives the rescan already aligned to the reference. This is the setting the learned baselines were trained and evaluated in, and it also checks that their adapters work.

## Results (full validation split: 47 rooms, 110 pairs)

"Wrong" means a pose was returned but lies outside 20 cm / 20°. Times are means per pair, as defined under *Time* above. For the three encoder rows, *time/pair* includes segmenting both scans and *time online* segmenting the new one. **Ours** is given the 3RScan segmentation, so its times include no segmentation. SGAligner and SG-PGM consume the annotated 3DSSG graphs, so theirs include none either. All rows come from [`results/full_val_pred/`](results/full_val_pred/).

| Method | Pose returned | Wrong | succ. 10cm/10° | succ. 20cm/20° | RR@0.2m | median RRE | median RTE | time/pair | time online |
|---|---|---|---|---|---|---|---|---|---|
| SGAligner (ICCV'23), annotated graphs | 40.9% | 9.1% | 27.3% | 31.8% | 32.7% | 1.45° | 5.4 cm | 3.37 s | – |
| SG-PGM (CVPR'24), annotated graphs | 100% | 66.4% | 27.3% | 33.6% | 35.5% | 17.9° | 68.3 cm | 4.09 s | – |
| FPFH + TEASER++ | 100% | 9.1% | 75.5% | 90.9% | 93.6% | 0.98° | 3.8 cm | 1.90 s | 1.74 s |
| FPFH + RANSAC | 100% | 5.5% | **79.1%** | **94.5%** | **97.3%** | **0.96°** | **3.7 cm** | 4.78 s | 4.60 s |
| **Ours** (annotated segmentation) | 93.6% | **4.5%** | 72.7% | 89.1% | 91.8% | 0.97° | 4.0 cm | **0.24 s** | **0.18 s** |
| **Ours + Utonia** | 98.2% | **4.5%** | 77.3% | 93.6% | 96.4% | 1.03° | 4.1 cm | 2.07 s | 0.99 s |
| **Ours + Sonata** | 96.4% | 7.3% | 74.5% | 89.1% | 91.8% | 0.98° | 3.8 cm | 2.04 s | 0.99 s |
| **Ours + Concerto** | 93.6% | 5.5% | 72.7% | 88.2% | 90.9% | 0.99° | 3.8 cm | 2.12 s | 1.03 s |

The four *Ours* rows run the same Steps 1–3 with the same parameters. They differ only in where the segmentation comes from: the annotation, or one of the three encoders followed by our grouping (see *Method*). The best value of each column except *pose returned* is in bold.

<p align="center"><img src="docs/img/runtime_predseg.png" width="92%"></p>

**Accuracy.**
- Success at 20 cm / 20°, with Wilson 95% intervals:
  - Ours: 98 of 110 (89.1%, 81.9–93.6%);
  - Ours + Utonia: 103 (93.6%, 87.4–96.9%);
  - Ours + Sonata: 98 (89.1%, 81.9–93.6%);
  - Ours + Concerto: 97 (88.2%, 80.8–93.0%);
  - FPFH + RANSAC: 104 (94.5%, 88.6–97.5%); FPFH + TEASER++: 100 (90.9%, 84.1–95.0%).
- Paired tests (exact McNemar, [`paired_tests.md`](results/full_val_pred/paired_tests.md)). Each cell gives the pairs only the row solves / only the column solves, and p:

  | | vs Ours | vs Ours + Utonia | vs FPFH + RANSAC | vs FPFH + TEASER++ |
  |---|---|---|---|---|
  | Ours | – | 0 / 5, p = 0.06 | 0 / 6, p = 0.03 | 3 / 5, p = 0.73 |
  | Ours + Utonia | 5 / 0, p = 0.06 | – | 1 / 2, p = 1.0 | 4 / 1, p = 0.38 |
  | Ours + Sonata | 5 / 5, p = 1.0 | 1 / 6, p = 0.13 | 0 / 6, p = 0.03 | 4 / 6, p = 0.75 |
  | Ours + Concerto | 5 / 6, p = 1.0 | 1 / 7, p = 0.07 | 1 / 8, p = 0.04 | 3 / 6, p = 0.51 |

- How we read this:
  - Ours + Utonia is the only variant level with FPFH + RANSAC. Ours, Ours + Sonata and Ours + Concerto each solve 6–7 fewer pairs than RANSAC (p = 0.03–0.04).
  - Utonia's lead over Sonata and Concerto (5 and 6 pairs) is not significant (p = 0.13 and 0.07). On the 78 training pairs all three encoders tied at 88.5%, so neither split clearly ranks them.
  - `paired_tests.md` holds 15 such tests on the same 110 pairs, with no correction for multiple comparisons.
- Wrong poses: 5 for Ours and Ours + Utonia, 6 for Ours + Concerto and FPFH + RANSAC, 8 for Ours + Sonata, 10 for TEASER++ and SGAligner, and 73 for SG-PGM. Declines: 7 for Ours, 2 for Utonia, 4 for Sonata and 7 for Concerto.
- **Predicted against annotated segments.**
  - Every encoder solves 3 pairs that Ours declines in two rooms (20c993bd, 20c993bf, 6bde607b), and each solves 2 more pairs that Ours fails on. Utonia loses none of the pairs Ours solves; Sonata loses 5 and Concerto 6.
  - The predicted graphs are cut finer than the annotation:

    | Per pair | Ours | + Utonia | + Sonata | + Concerto |
    |---|---|---|---|---|
    | objects in the map | 28 | 70 | 104 | 76 |
    | candidate matches (Step 1) | 38 | 164 | 277 | 189 |
    | static set | 13.3 | 15.5 | 20.4 | 16.5 |

    More objects give more candidates and larger static sets. This is the likely reason the encoders recover pairs that Ours declines, but we have not tested it in isolation.
  - The pose needs ICP more on predicted pieces. Centroids alone (Step 3 without ICP) reach 84.5% for Ours, against 79.1% (Utonia), 82.7% (Sonata) and 71.8% (Concerto). This is probably because a piece's centroid depends on how the object was cut in that visit.
- Ours also returns object correspondences and the static set, which change detection needs. Each predicted piece is mapped to the annotated instance that holds at least half of its points. Against unchanged annotated instances, the static set has the following precision / recall: 72.6 / 65.6% for Ours, 56.7 / 38.1% for Utonia, 58.0 / 41.1% for Sonata and 54.4 / 36.6% for Concerto.

**Cost** ([`runtime_breakdown.md`](results/full_val_pred/runtime_breakdown.md)). Mean seconds per pair; "map + new" gives the two scans separately.

| Stage | Ours | + Utonia | + Sonata | + Concerto |
|---|---|---|---|---|
| encoder stage, map + new (normals, face samples, network, superpoint pooling) | – | 0.62 + 0.49 | 0.58 + 0.46 | 0.44 + 0.36 |
| … of which the network on the GPU | – | 0.49 + 0.39 | 0.46 + 0.37 | 0.41 + 0.34 |
| grouping on the CPU, map + new | – | 0.34 + 0.27 | 0.26 + 0.21 | 0.51 + 0.41 |
| both graphs | 0.11 | 0.22 | 0.34 | 0.24 |
| Steps 1–2 | 0.002 | 0.020 | 0.060 | 0.034 |
| Step 3 | 0.13 | 0.13 | 0.13 | 0.12 |
| **time/pair** | 0.24 | 2.07 | 2.04 | 2.12 |
| **time online** | 0.18 | 0.99 | 0.99 | 1.03 |
| segmentation share of time/pair | 0 | 82% | 74% | 81% |

- The three encoders cost about the same in the end. Concerto has the most parameters but runs only on the vertices (no face samples), so its encoder stage is the shortest. Its 10 cm grouping radius makes its grouping the longest.
- **Per pair**, each encoder variant is 2.3× faster than FPFH + RANSAC (4.78 s) and 7–12% slower than FPFH + TEASER++ (1.90 s).
- **Online**, with the map side cached for every method, each takes 1.0 s: 4.5–4.6× faster than RANSAC (4.60 s) and 1.7–1.75× faster than TEASER++ (1.74 s).
- Caveats:
  - the encoders use the GPU while the FPFH baselines run on the CPU;
  - the 3RScan superpoints are taken as given;
  - given the segmentation, Ours takes 0.24 s per pair (Phase 1 reported 0.13 s for Steps 1–3 alone), so the earlier claim of "20× less than RANSAC" does not hold once segmentation is counted.

<p align="center"><img src="docs/img/segmentation.png" width="92%"><br><em>One validation room segmented by the annotation and by each encoder with our grouping (top-down; colours per segment are arbitrary).</em></p>

**Segmentation quality** (157 validation scans, 3,523 annotated objects; [`segmentation.md`](results/full_val_pred/segmentation.md) for Utonia, [`seg_sonata/`](results/full_val_pred/seg_sonata/) and [`seg_concerto/`](results/full_val_pred/seg_concerto/) for the others).

| Encoder | Pieces | Pieces per object | AP@25 | AP@50 | F1@50 | mean coverage | ScanNet-20 mIoU | per-vertex acc. | stage time per scan |
|---|---|---|---|---|---|---|---|---|---|
| Utonia | 9,030 | 2.6 | 20.5 | 6.8 | 21.5 | 42.4 | 60.5 | 81.8% | 0.5 s |
| Sonata | 12,933 | 3.7 | 12.8 | 2.2 | 11.7 | 36.9 | 54.0 | 78.0% | 0.5 s |
| Concerto | 9,745 | 2.8 | 17.2 | 4.8 | 18.7 | 40.8 | 56.3 | 80.9% | 0.4 s |

- Utonia is best on every quality measure, Concerto second and Sonata third. That order does not carry over to relocalization, where Sonata and Concerto are one pair apart.
- All three over-segment heavily, by the choice of thresholds. Relocalization needs pieces that are cut the same way in both visits, not one piece per object (see the tuning note under *Method*).

**Ablations: segmentation source** (Steps 1–3; same 110 pairs; run with Utonia only).

| Instances | Labels | Pose returned | Wrong | succ. 10cm/10° | succ. 20cm/20° | static P / R | time/pair | time online |
|---|---|---|---|---|---|---|---|---|
| annotated | annotated (**Ours**) | 93.6% | 4.5% | 72.7% | 89.1% | 72.6 / 65.6 | 0.24 s | 0.18 s |
| annotated | Utonia (majority vote per instance) | 84.5% | 3.6% | 65.5% | 80.9% | 63.9 / 55.5 | 1.35 s | 0.67 s |
| Utonia grouping | Utonia (**Ours + Utonia**) | 98.2% | 4.5% | 77.3% | 93.6% | 56.7 / 38.1 | 2.07 s | 0.99 s |
| Utonia grouping | Utonia, Step 1 may match across classes | 98.2% | 4.5% | 77.3% | 93.6% | 56.7 / 38.9 | 2.11 s | 1.02 s |

- Putting Utonia's labels on the annotated instances costs 8 points against Ours: it loses 9 pairs and gains none (p = 0.004). We have not yet isolated why the full predicted pipeline does better than this mix.
- Letting Step 1 match across classes, with a cost penalty, changes no outcome: the same 103 pairs succeed.

**Invariance** (Phase 1 run on annotated segments, [`results/full_val/`](results/full_val/)).
- At 20 cm / 20° and in RR our accuracy was the same with and without the random transform: 89.1% in both runs.
- At 10 cm / 10° it dropped from 78.2% to 72.7%. Translation error is measured at the frame origin, which the transform moves metres away from the scene, so a sub-degree rotation error adds centimetres.
- The learned scene-graph aligners collapse under the transform: SGAligner drops from 79% to 32%, and SG-PGM from 75% to 34%. Their node encoders take object points in world coordinates. SG-PGM's own random-transform evaluation rotated only the registration points, never the scene-graph objects.
- The encoders see each scan in its own gravity-aligned frame, as they would with an IMU. The random transform is applied afterwards, to the points and segment ids together, so the predicted segmentation is the same with or without it. We have not run the pre-aligned setting with predicted segments.

<p align="center"><img src="docs/img/success_curves.png" width="62%"></p>

**Failure modes** (Ours fails on 12 pairs, Ours + Utonia on 7, Ours + Sonata on 12 and Ours + Concerto on 13; 21 pairs in all. The 12 failures of Ours are discussed in the report's appendix.)
- **Near-misses, in every variant (3 pairs, 2 rooms):** 5630cfd3, f2c76fe9 and c7895f29, with rotation error 3.5–4.6° and translation error 22–34 cm. On each of these pairs all four variants and both FPFH baselines return the same pose, to within 0.13° and 0.6 cm.
- **The café** (0cac7540): a row of identical table, chair and menu sets, and no walls.
  - On one rescan, Ours, Ours + Utonia and Ours + Concerto match one set off (4.8–5.3°, 2.34–2.37 m) and pass the ICP fitness gate, which the floor dominates. Ours + Sonata solves it.
  - The other rescan is declined for low ICP fitness by all three encoder variants; Ours and FPFH + RANSAC return it flipped by about 180°.
- **A small living room** (6bde60cb: sofa, two armchairs, coffee table, TV; two rescans):
  - Ours declines both rescans.
  - Ours + Utonia declines one rescan and returns the other flipped 167° about the vertical. Ours + Sonata does the same, with the rescans swapped (169°).
  - Ours + Concerto declines one rescan and solves the other.
  - Both FPFH baselines also flip one of them (135–169°).
- **A room with a couch, desk, wardrobe and two chairs** (10b17940; 9 rescans in the split):
  - Ours + Sonata fails on 5 of them: 4 poses are off by 90–179° in rotation, and 1 is declined.
  - Ours + Concerto fails on 2: one pose is off by 89°, and one is declined.
  - Ours + Utonia fails on none, and Ours declines 1.
  - Sonata cuts the map of this room into 91 pieces, against 55 (Utonia) and 66 (Concerto). We have not checked whether the extra pieces cause the wrong rotations.
- **Other declines:**
  - Ours + Concerto: 4 pairs (4238490a, 6bde607d, 10b1794e, cdcaf5bd), for degenerate or too-small static sets;
  - Ours + Sonata: 1 pair (422885c5), for a degenerate static set;
  - Ours: 4 pairs (20c993bd, 20c993bf, 6bde607b, f2c76fed). The two 20c993 pairs are declined for a degenerate static set, 6bde607b and f2c76fed for low ICP fitness.

| | |
|---|---|
| ![consistency](docs/img/consistency.png) | ![relocalization](docs/img/relocalization.png) |
| Phase 1, annotated segments. Distance test on all candidate pairs of the 110 pairs: it keeps 90.9% of pairs between correct, unchanged matches and 23.3% of the rest. The maximum clique removes most of the remainder. | Phase 1, annotated segments. One pair after relocalization (RTE 3.3 cm): the static clique (blue), and the remaining consistent groups (orange), which are candidates for Step 4. |

## Results (Step 4: objects that moved, same 110 pairs, on annotated segments)

Step 4 has not been moved to predicted segmentation. It runs on the 3RScan annotated segments and the Step 3 poses of the Phase 1 run ([`results/full_val/`](results/full_val/)).

After Step 3 the visit is in the map frame. Step 4 ([`lifelong/moved.py`](lifelong/moved.py)) then works in three stages:
1. It recovers static objects that the clique missed, and re-checks every static match on its points to catch objects shifted or turned in place.
2. It re-groups the leftover Step-1 candidates into cliques and fits one rigid motion per group.
3. It aligns the remaining same-class pairs one by one with ICP from 8 headings.

A motion is kept only if all of the following hold:
- it fits the points, with ICP fitness ≥ 0.6;
- it beats staying in place by at least 0.3;
- it keeps the object upright, with ≤ 15° tilt;
- it moves the object at least 10 cm.

The thresholds were tuned on 40 *train* rooms (78 pairs; `configs/tune_moved.yaml`, `scripts/tune_moved.py`).

| Method | Predicted moved | Precision | Recall | Recall (≥10 cm) | F1 (≥10 cm) | Static objects flagged | Median ADD-S (cm) |
|---|---|---|---|---|---|---|---|
| Nearest centroid (our pose) | 517 | 23.6 | 31.9 | 49.2 | 31.9 | 296 | 7.4 |
| Ours, no static check | 242 | 36.8 | 23.2 | 36.9 | 36.8 | 75 | 3.7 |
| Ours, no groups | 327 | 40.7 | 34.7 | 53.4 | 46.2 | 106 | 3.5 |
| **Ours (Step 4)** | 325 | 40.0 | 33.9 | 52.5 | 45.4 | 105 | 3.6 |
| Ours, ground-truth pose | 425 | 35.8 | 39.7 | 58.9 | 44.5 | 175 | 2.8 |

The split has 383 annotated moves, 236 of them ≥10 cm. A prediction counts only if the object is annotated as moved *and* matched to the right instance. Moves in declined visits count as misses.

What the table shows:
- **The static check matters most.** Without it, recall on moves ≥10 cm falls from 52.5% to 36.9%.
- **Groups do not help yet.** Only 32% of predicted groups are pure.
- **The estimated pose costs little.** With the ground-truth pose, recall goes up but precision goes down, so F1 barely changes.
- **Where the 112 missed moves ≥10 cm go:**
  - 33 moved too little to see;
  - 31 were left unmatched and go to Step 5;
  - 30 got the wrong instance;
  - 11 had an identical object in their place;
  - 7 were in declined visits.
- **Weaker on validation than on tuning.** Precision on the tuning rooms was 58%.

| | |
|---|---|
| ![fates](docs/img/moved_fates.png) | ![recall](docs/img/moved_recall.png) |
| Where the annotated moves of at least 10 cm end up, per method. | Recall by annotated displacement; 38% of the annotated moves are below the 10 cm threshold. |

Raw results: [`results/full_val_pred/`](results/full_val_pred/) for the relocalization results above (all methods timed on one node; `segmentation.md`, `seg_sonata/` and `seg_concerto/` hold each encoder's segmentation quality), and [`results/full_val/`](results/full_val/) for the Phase 1 run and Step 4. Each has one JSON line per pair and method, plus `per_pair*.csv`, `two_visit_table*.md` and the run logs. The first 17-pair subset (4 rooms) is kept in [`results/`](results/); its per-pair outcomes are in [`docs/img/per_pair.png`](docs/img/per_pair.png).

## Baselines

| Method | How it is run here |
|---|---|
| **SG-PGM** (CVPR'24), strongest scene-graph aligner with public 3RScan weights | released checkpoint and the repo's own model, dataset class and collate function ([`baselines/adapters/run_sgpgm.py`](baselines/adapters/run_sgpgm.py)) |
| **SGAligner** (ICCV'23) | released checkpoint with K=2 node matches, GeoTransformer (3DMatch) and GC-RANSAC ([`baselines/adapters/run_sgaligner.py`](baselines/adapters/run_sgaligner.py)) |
| **FPFH + RANSAC** | Open3D: 5 cm voxels, mutual filter, then point-to-plane ICP ([`scripts/run_classical.py`](scripts/run_classical.py)) |
| **FPFH + TEASER++** | TEASER++ (GNC-TLS, max clique) on mutual nearest-neighbour FPFH matches, then ICP |
| SG-Reg (T-RO'25), SGAligner++ (2025) | cited only: SG-Reg releases only a ScanNet-trained model and a C++ back-end; SGAligner++ has no code |

Both learned checkpoints were trained on the 3RScan **train** split, and all evaluation rooms come from **val**.

**Adapter.** [`export_scan3r.py`](baselines/adapters/export_scan3r.py) writes our pairs, including the stored random transforms, into SGAligner's full-scan data layout. SGAligner's own unmodified preprocessing then builds the per-scan pickles (attribute vocabulary 164, relations 41, matching the checkpoints). SG-PGM reads the same files.

**Fairness fixes** (each one helps the baselines):
- **SGAligner's RANSAC.** GC-RANSAC's PROSAC sampler requires correspondences sorted by score. With pip `pygcransac==0.1.1`, unsorted input returns no model even on synthetic data with 50% inliers. [`baselines/patches/sgaligner.patch`](baselines/patches/sgaligner.patch) sorts by GeoTransformer score and retries with the uniform sampler. The same patch replaces the hard-coded dataset path with `$SCAN3R_ORIG_DIR`.
- **Normal orientation for FPFH.** Normals are oriented towards the scan centre. Open3D's default sign depends on the frame, and without the fix FPFH+TEASER++ dropped from 82% to 41% under the random transform.
- **3DSSG `inside` relations** are removed before SGAligner preprocessing, which rejects them.

## Repository layout

```
lifelong/                  the method
  data.py                  3RScan metadata/scans, 3DSSG objects & relationships
  segment.py               segmentation from cached encoder outputs: superpoint grouping, label vote, mapping to GT
  graph.py                 scene-graph construction (pose-invariant extents, floor plane, edges)
  candidates.py            Step 1
  consistency.py           Step 2 (compatibility matrix, maximum clique, further consistent groups)
  pose.py, relocalize.py   Step 3 and the end-to-end call
  moved.py                 Step 4 (static recovery and re-check, moved groups, single moved objects)
  protocol.py, metrics.py, transforms.py, config.py
configs/                   default.yaml (all thresholds, incl. segmentation), dev.yaml (train rooms used for tuning), full_val.yaml,
                           tune_moved.yaml (40 train rooms, 78 pairs: Step 4 and segmentation tuning),
                           seg/{utonia,sonata,concerto}.yaml (frozen segmentation settings per encoder)
scripts/
  download_subset.py       N validation rooms from a 3RScan mirror (labels + semseg + segs only)
  make_pairs.py            pairs + stored random SE(3) (--aligned: pre-aligned sanity setting)
  run_ours.py              ours + centroid-only ablation       -> results/ours*.jsonl
                           (--seg gt | pred | gt_inst_pred_label, --any-class)
  setup_utonia.sh          Utonia venv (torch 2.5.0+cu124, spconv, torch-scatter), code and weights
  setup_encoders.sh        Sonata and Concerto into the same venv (pinned commits), weights
  predict_utonia.py        encoder class probabilities + superpoint features per scan -> data/pred_seg/<variant>/*.npz
                           (--encoder utonia | sonata | concerto)
  encoders.py              the three encoders: checkpoints, heads, transforms; chunked attention for Sonata/Concerto
  tune_segmentation.py     grouping-threshold grid on the 78 train pairs  -> results/tune_seg/grid_*.csv
  eval_segmentation.py     instance/semantic quality vs the annotation    -> results/*/segmentation*.{md,json,csv}
  run_pred_seg.sh          results end to end (Ours, Ours + Utonia, baselines re-timed) -> results/full_val_pred/
  run_encoders.sh          Ours + Sonata / + Concerto: tune (train) and val stages -> results/tune_seg, results/full_val_pred
  compare_pairs.py         Wilson intervals + exact McNemar tests         -> results/*/paired_tests.md
  make_figures_predseg.py  README runtime figure                          -> docs/img/runtime_predseg.png
  final_stats.py           numbers of the final report not in other tables -> results/full_val_pred/final_stats.md
  make_figures_final.py    final-report figures (segmentation example, success curves, moved-object outcomes)
                           -> report/figures/final_*.pdf; runtime: make_figures_predseg.py --paper
  overleaf_push.py         one-shot upload of report/final.tex + its bib and figures to Overleaf (merges edits
                           made there first; never writes other names)
  run_classical.py         FPFH+RANSAC, FPFH+TEASER++          -> results/fpfh_*.jsonl
  evaluate.py              one scorer for all methods          -> results/two_visit_table*.md, per_pair*.csv, runtime_breakdown*.md
  make_figures.py          every figure of the report          -> report/figures/*.pdf
  run_moved.py             Step 4, its ablations, nearest-centroid baseline -> results/*/moved*.jsonl, moved_objects.csv
  evaluate_moved.py        Step 4 scorer                       -> results/*/moved_table.md, moved_summary.json
  tune_moved.py            Step 4 threshold grid on the 40 train rooms (configs/tune_moved.yaml)
  make_figures_moved.py    Step 4 figures                      -> report/figures/moved_*.pdf
  run_all.sh               tests -> pairs -> all methods -> evaluation (17-pair subset)
  run_full_val.sh          Phase 1 on the full validation split, end to end (+ RGB-D sequences, unused since Step 5 was dropped)
  run_full_val_learned.sh  SGAligner / SG-PGM only on the full split; waits until CUDA works
  download_sequences.py    RGB-D sequences (sequence.zip), meant for the dropped Step 5
baselines/
  setup_baselines.sh       fetch pinned upstream commits, apply patch, build extensions, download weights
  patches/                 sgaligner.patch
  adapters/                export_scan3r.py, prepare_baselines.sh, run_sgaligner.py, run_sgpgm.py, configs/
  requirements_sgbase.txt  exact package versions of the baseline environment
tests/test_pipeline.py     synthetic rooms: Kabsch, pose invariance, duplicates, moved group, declining
tests/test_segment.py      grouping (structure, feature threshold), NYU40 -> ScanNet-20 mapping, runtime accounting
report/                    mid-submission report: main.tex (course template, 11pt), references.bib, figures/, main.pdf
docs/                      proposal (PDF + LaTeX template + references.bib), study guide, README images
video/                     the video lecture: lecture.yaml (narration, chapters -> scenes -> beats), build.py,
                           slides.py (1920x1080 slide template), speak.py (pronunciation), tts.py (Kokoro),
                           visuals/ (one module per chapter, drawn from the result files), preview.py
```

## Setup

All experiments ran on one node of IIIT Hyderabad's Ada compute cluster with 2× NVIDIA RTX 2080 Ti (11 GB each). The encoders and the learned aligners each use one GPU; everything else runs on the CPU.

**1. Our method and the classical baselines** (env `mrproj`):

```bash
conda env create -f environment.yml          # python 3.10, open3d 0.18, python-igraph, eigen 3.4, ...
conda activate mrproj
pytest -q tests                              # 14 synthetic tests
```

**2. Data.** Downloading 3RScan requires its [Terms of Use](https://github.com/WaldJohannaU/3RScan); the official route is the ToU form, which gives you a `download.py` script. Put the files in this layout:

```
data/meta/   3RScan.json, train_scans.txt, val_scans.txt         (campar.in.tum.de/public_datasets/3RScan/)
             objects.json, relationships.json                     (campar.in.tum.de/public_datasets/3DSSG/3DSSG/)
data/3RScan/<scan_id>/labels.instances.annotated.v2.ply, semseg.v2.json, mesh.refined.0.010000.segs.v2.json
```

[`scripts/download_subset.py`](scripts/download_subset.py) fetches N validation rooms (reference + rescans) from the Hugging Face dataset mirror [`maartenImjalli143/3RScan`](https://huggingface.co/datasets/maartenImjalli143/3RScan). That is what was used here: `--rooms 47 --min-rescans 1` for the full split (`--rooms 4` for the first subset).

**3. Learned baselines** (env `sgbase`):
- Python 3.11 with torch 2.7.1+cu128 (tested on an RTX 2080 Ti, sm_75).
- Exact versions are in [`baselines/requirements_sgbase.txt`](baselines/requirements_sgbase.txt). In particular pin `torch_geometric==2.5.3`, because newer versions route `knn_graph` to pyg-lib.

```bash
conda create -n sgbase python=3.11 && conda activate sgbase
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
pip install torch_geometric==2.5.3 \
  https://data.pyg.org/whl/torch-2.7.0%2Bcu128/torch_cluster-1.6.3%2Bpt27cu128-cp311-cp311-linux_x86_64.whl \
  open3d==0.18.0 numpy==1.26.4 pygcransac plyfile scipy yacs easydict einops coloredlogs tqdm pyyaml ipdb \
  scikit-learn tensorboard tensorboardX trimesh torchsummary addict pyquaternion opencv-python-headless gdown
CUDA_HOME=/usr/local/cuda bash baselines/setup_baselines.sh   # SGAligner, SG-PGM, TEASER++ + weights
```

**4. Encoders** (venv `~/venvs/utonia`, for the segmentation stage only):
- Python 3.10 with torch 2.5.0+cu124, torch-scatter and spconv-cu124. No FlashAttention, because the RTX 2080 Ti is Turing (sm_75): the model is loaded with `enable_flash=False` and 1024-point attention patches.
- torch is pinned in every pip call. Otherwise `timm` pulls a CUDA 13 build of torch from PyPI, and torch-scatter breaks.

```bash
bash scripts/setup_utonia.sh     # venv, Utonia code (GitHub), weights utonia.pth + ScanNet-20 head (Hugging Face) -> ~/.cache/utonia/ckpt
bash scripts/setup_encoders.sh   # Sonata + Concerto code (pinned commits) into the same venv, weights + heads -> ~/.cache/encoders/ckpt
```

## Reproducing the results and the report

Ours, Ours + Utonia and the baselines (every method timed on one node, about 1 h on an RTX 2080 Ti):

```bash
tmux new -d -s predseg 'bash scripts/run_pred_seg.sh'   # -> results/full_val_pred/ (progress in logs/progress.txt);
                                                        #    SGAligner / SG-PGM rows are linked from results/full_val
python scripts/make_figures_predseg.py --results results/full_val_pred   # docs/img/runtime_predseg.png
```

Ours + Sonata and Ours + Concerto (after `setup_encoders.sh`; the `tune` stage takes about 3 h, mostly the threshold grids, and `val` about 50 min):

```bash
bash scripts/run_encoders.sh tune    # train rooms only -> results/tune_seg/grid_{sonata,concerto}{,_d2}.csv
# freeze each choice in configs/seg/<encoder>.yaml (same rule as for Utonia), then:
tmux new -d -s encoders 'bash scripts/run_encoders.sh val'   # -> results/full_val_pred/ (logs/progress_encoders.txt)
python scripts/make_figures_predseg.py --results results/full_val_pred   # redraw with the new rows
```

Final report (`report/final.tex`; numbers from `results/full_val_pred`, `results/full_val` and `results/tune_seg`):

```bash
python scripts/final_stats.py                 # -> results/full_val_pred/final_stats.md
python scripts/make_figures_final.py          # -> report/figures/final_{segmentation,curves,moved_fates}.pdf
python scripts/make_figures_predseg.py --results results/full_val_pred --out report/figures/final_runtime.pdf \
    --ours-name Ours --gt-label "annotated seg." --paper
cd report && tectonic -X compile final.tex    # -> report/final.pdf
OL_COOKIE=... python scripts/overleaf_push.py --dry-run   # then without --dry-run
```

The encoders' grid sampling keeps a random point per voxel (the authors' default transform), seeded once per process. A scan's prediction therefore depends on which scans the same run processed before it: to reproduce the cache, predict the same `--roots` in the same order. GPU arithmetic adds noise at float16 precision (class probabilities within 0.0005, superpoint cosine similarities within 0.001).

Utonia's grouping thresholds were chosen on train pairs only, before its validation run:

```bash
~/venvs/utonia/bin/python scripts/predict_utonia.py --roots data/3RScan --out data/pred_seg/utonia_d2 --spacing 0.02
python scripts/run_ours.py --config configs/tune_moved.yaml --out-dir results/tune_seg/gt   # annotated-segment reference
python scripts/tune_segmentation.py --pred-dir data/pred_seg/utonia_d2 --out results/tune_seg   # also run on data/pred_seg/utonia (--spacing 0)
```

Phase 1 (annotated segments), Step 4 and the report:

```bash
tmux new -d -s fullval 'bash scripts/run_full_val.sh'   # full split, ~2 h (GPU for SGAligner / SG-PGM)
python scripts/make_figures.py --config configs/full_val.yaml --results results/full_val   # report/figures/*.pdf
python scripts/make_figures_moved.py --config configs/full_val.yaml --results results/full_val   # Step 4 figures
cd report && tectonic -X compile main.tex     # or: latexmk -pdf main.tex
```

The thresholds of Steps 1–3 were tuned on annotated segments of the dev rooms with:

```bash
python scripts/make_pairs.py --config configs/dev.yaml
python scripts/run_ours.py --config configs/dev.yaml --out-dir results/dev
python scripts/evaluate.py --config configs/dev.yaml --results results/dev
```

On dev, ours gets 86.4% with no wrong poses, and both FPFH baselines get 95.5%.

**GPU note.** Only SGAligner, SG-PGM and the three encoders use the GPU. If they fail at start-up with `CUDA unknown error`, check `python -c "import ctypes; print(ctypes.CDLL('libcuda.so.1').cuInit(0))"`. A result of 999 means the node's driver is broken (on gnode090, `/dev/nvidia-uvm` returned an I/O error). Run `scripts/run_full_val_learned.sh` on another node.

### Video lecture

The committed [`docs/video/lecture.mp4`](docs/video/lecture.mp4) is the build output re-encoded to fit GitHub's file limit (`ffmpeg -crf 30 -tune stillimage`, AAC 64 kbit/s); chapters are kept.

The narration is in `video/lecture.yaml`; every figure is drawn from the result files and the project's own code. The voice is Kokoro-82M (`af_heart`), run offline on the GPU in its own environment:

```bash
bash video/setup_tts.sh                                  # once: ~/venvs/tts
python video/build.py --plan                             # synthesise the narration (cached), print the timeline
python video/build.py                                    # -> video/out/clanker_lecture.mp4, .srt, transcript.md
python video/build.py --scenes r1_main,r1_wrong          # preview a few scenes -> video/build/preview/
python video/preview.py --scenes all                     # one PNG per beat + contact sheet -> video/build/preview_png/
```

## Models and artefacts

No models were trained or fine-tuned in this project, so there are no Hugging Face or WandB model artefacts of our own. The Hugging Face resources used are the 3RScan dataset mirror [`maartenImjalli143/3RScan`](https://huggingface.co/datasets/maartenImjalli143/3RScan) and the released Utonia, Sonata and Concerto weights. All checkpoints are the authors' releases:

| Checkpoint | Source |
|---|---|
| SGAligner | [Google Drive](https://drive.google.com/drive/folders/10-JNxWLxPFQ2q6_zY-9HXIO-Qx-vhmmT) |
| SG-PGM | [Google Drive](https://drive.google.com/drive/folders/1E60DFV7uTdvwgIxf6_eTIbayQH7uYZzP) |
| GeoTransformer (3DMatch) | [GitHub release](https://github.com/qinzheng93/GeoTransformer/releases/tag/1.0.0) |
| Utonia encoder + ScanNet-20 linear head (weights CC-BY-NC-4.0) | [Hugging Face `Pointcept/Utonia`](https://huggingface.co/Pointcept/Utonia) |
| Sonata encoder + ScanNet-20 linear head (weights CC-BY-NC-4.0) | [Hugging Face `facebook/sonata`](https://huggingface.co/facebook/sonata) |
| Concerto (large) encoder + ScanNet-20 linear head (weights CC-BY-NC-4.0) | [Hugging Face `Pointcept/Concerto`](https://huggingface.co/Pointcept/Concerto) |

## Upstream code

| Code | Commit | Notes |
|---|---|---|
| [SGAligner](https://github.com/sayands/sgaligner) | `51cd572` | its [GeoTransformer](https://github.com/sayands/GeoTransformer) submodule at `9bba304` |
| [SG-PGM](https://github.com/dfki-av/sg-pgm) | `233d852` | unmodified |
| [TEASER++](https://github.com/MIT-SPARK/TEASER-plusplus) | `52a9c52` | |
| [Utonia](https://github.com/Pointcept/Utonia) | `main` (fetched by `setup_utonia.sh`) | code Apache-2.0; unmodified |
| [Sonata](https://github.com/facebookresearch/sonata) | `18c09ff` | code Apache-2.0; attention run in chunks of patches at inference (same results, less memory; `scripts/encoders.py`) |
| [Concerto](https://github.com/Pointcept/Concerto) | `5b41117` | code Apache-2.0; same chunked attention |

## References

The full bibliography is in [`report/references.bib`](report/references.bib). The key works:

| Work | Venue |
|---|---|
| RIO / 3RScan (Wald et al.) | ICCV 2019 |
| 3DSSG (Wald et al.) | CVPR 2020 |
| SGAligner (Sarkar et al.) | ICCV 2023 |
| SG-PGM (Xie et al.) | CVPR 2024 |
| SG-Reg (Liu et al.) | T-RO 2025 |
| PCM (Mangelson et al.) | ICRA 2018 |
| TEASER (Yang et al.) | T-RO 2021 |
| CLIPPER (Lusk et al.) | ICRA 2021 |
| Objects Can Move (Adam et al.) | ECCV 2022 |
| Living Scenes (Zhu et al.) | CVPR 2024 |
| Khronos (Schmid et al.) | RSS 2024 |
| Utonia (Zhang et al.), segmentation encoder | ICML 2026, [arXiv 2603.03283](https://arxiv.org/abs/2603.03283) |
| Sonata (Wu et al.), segmentation encoder | CVPR 2025 |
| Concerto (Zhang et al.), segmentation encoder | NeurIPS 2025, [arXiv 2510.23607](https://arxiv.org/abs/2510.23607) |
| Point Transformer V3 (Wu et al.), backbone of all three | CVPR 2024 |
