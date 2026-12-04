# Runtime breakdown, mean seconds per pair (110 pairs)

seg_*: encoder stage (GPU) + grouping (CPU) per scan; graph_*: scene-graph construction; steps12: Steps 1-2; pose: Step 3 (centroid pose + ICP); prep_*/match/icp: FPFH preprocessing, global registration and ICP of the baselines. Blank = not recorded for that method.

| method                       |   seg_time_map_s |   seg_time_new_s |   graph_time_map_s |   graph_time_new_s |   prep_map_s |   prep_new_s |   match_s |   icp_s |   steps12_s |   pose_s |   time_pair_s |   time_online_s |
|:-----------------------------|-----------------:|-----------------:|-------------------:|-------------------:|-------------:|-------------:|----------:|--------:|------------:|---------:|--------------:|----------------:|
| fpfh_ransac                  |            -     |            -     |              -     |              -     |        0.173 |        0.141 |     4.385 |   0.077 |       -     |    -     |         4.776 |           4.603 |
| fpfh_teaser                  |            -     |            -     |              -     |              -     |        0.163 |        0.133 |     1.520 |   0.085 |       -     |    -     |         1.901 |           1.738 |
| ours_centroid_gtinst_predlbl |            0.616 |            0.485 |              0.063 |              0.046 |        -     |        -     |     -     |   -     |       0.002 |    0.000 |         1.214 |           0.534 |
| ours_centroid_gtseg          |            0.000 |            0.000 |              0.064 |              0.046 |        -     |        -     |     -     |   -     |       0.002 |    0.000 |         0.114 |           0.049 |
| ours_centroid_pred           |            0.955 |            0.754 |              0.127 |              0.093 |        -     |        -     |     -     |   -     |       0.020 |    0.000 |         1.950 |           0.868 |
| ours_centroid_pred_anyclass  |            0.958 |            0.755 |              0.128 |              0.094 |        -     |        -     |     -     |   -     |       0.050 |    0.000 |         1.985 |           0.900 |
| ours_centroid_pred_concerto  |            0.951 |            0.767 |              0.140 |              0.104 |        -     |        -     |     -     |   -     |       0.035 |    0.000 |         1.997 |           0.906 |
| ours_centroid_pred_sonata    |            0.844 |            0.669 |              0.199 |              0.140 |        -     |        -     |     -     |   -     |       0.061 |    0.000 |         1.913 |           0.870 |
| ours_gtinst_predlbl          |            0.616 |            0.485 |              0.063 |              0.046 |        -     |        -     |     -     |   -     |       0.002 |    0.135 |         1.349 |           0.669 |
| ours_gtseg                   |            0.000 |            0.000 |              0.064 |              0.046 |        -     |        -     |     -     |   -     |       0.002 |    0.131 |         0.244 |           0.180 |
| ours_pred                    |            0.955 |            0.754 |              0.127 |              0.093 |        -     |        -     |     -     |   -     |       0.020 |    0.126 |         2.074 |           0.993 |
| ours_pred_anyclass           |            0.958 |            0.755 |              0.128 |              0.094 |        -     |        -     |     -     |   -     |       0.051 |    0.125 |         2.110 |           1.025 |
| ours_pred_concerto           |            0.951 |            0.767 |              0.140 |              0.104 |        -     |        -     |     -     |   -     |       0.034 |    0.124 |         2.119 |           1.029 |
| ours_pred_sonata             |            0.844 |            0.669 |              0.199 |              0.140 |        -     |        -     |     -     |   -     |       0.060 |    0.126 |         2.038 |           0.995 |
| sgaligner                    |            -     |            -     |              -     |              -     |        -     |        -     |     -     |   -     |       -     |    -     |         3.366 |           -     |
| sgpgm                        |            -     |            -     |              -     |              -     |        -     |        -     |     -     |   -     |       -     |    -     |         4.089 |           -     |
