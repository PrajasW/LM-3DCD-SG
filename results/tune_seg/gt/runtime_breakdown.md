# Runtime breakdown, mean seconds per pair (78 pairs)

seg_*: Utonia stage (GPU) + grouping (CPU) per scan; graph_*: scene-graph construction; steps12: Steps 1-2; pose: Step 3 (centroid pose + ICP); prep_*/match/icp: FPFH preprocessing, global registration and ICP of the baselines. Blank = not recorded for that method.

| method        |   seg_time_map_s |   seg_time_new_s |   graph_time_map_s |   graph_time_new_s |   steps12_s |   pose_s |   time_pair_s |   time_online_s |
|:--------------|-----------------:|-----------------:|-------------------:|-------------------:|------------:|---------:|--------------:|----------------:|
| ours          |            0.000 |            0.000 |              0.050 |              0.037 |       0.002 |    0.113 |         0.202 |           0.152 |
| ours_centroid |            0.000 |            0.000 |              0.050 |              0.037 |       0.002 |    0.000 |         0.090 |           0.040 |
