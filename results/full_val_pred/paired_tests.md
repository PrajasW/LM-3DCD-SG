# Paired comparison at 20 cm / 20 deg (110 pairs)

| method              | success         | Wilson 95% CI   |
|:--------------------|:----------------|:----------------|
| fpfh_ransac         | 104/110 (94.5%) | 88.6-97.5%      |
| fpfh_teaser         | 100/110 (90.9%) | 84.1-95.0%      |
| ours_gtinst_predlbl | 89/110 (80.9%)  | 72.6-87.2%      |
| ours_gtseg          | 98/110 (89.1%)  | 81.9-93.6%      |
| ours_pred           | 103/110 (93.6%) | 87.4-96.9%      |
| ours_pred_anyclass  | 103/110 (93.6%) | 87.4-96.9%      |
| ours_pred_concerto  | 97/110 (88.2%)  | 80.8-93.0%      |
| ours_pred_sonata    | 98/110 (89.1%)  | 81.9-93.6%      |

| A                   | B           |   both |   only A |   only B |   neither |   McNemar p (exact) |
|:--------------------|:------------|-------:|---------:|---------:|----------:|--------------------:|
| ours_pred           | ours_gtseg  |     98 |        5 |        0 |         7 |              0.0625 |
| ours_pred           | fpfh_ransac |    102 |        1 |        2 |         5 |              1      |
| ours_pred           | fpfh_teaser |     99 |        4 |        1 |         6 |              0.375  |
| ours_pred_anyclass  | ours_pred   |    103 |        0 |        0 |         7 |              1      |
| ours_gtinst_predlbl | ours_gtseg  |     89 |        0 |        9 |        12 |              0.0039 |
| ours_gtseg          | fpfh_ransac |     98 |        0 |        6 |         6 |              0.0312 |
| ours_gtseg          | fpfh_teaser |     95 |        3 |        5 |         7 |              0.7266 |
| ours_pred_sonata    | ours_pred   |     97 |        1 |        6 |         6 |              0.125  |
| ours_pred_sonata    | ours_gtseg  |     93 |        5 |        5 |         7 |              1      |
| ours_pred_sonata    | fpfh_ransac |     98 |        0 |        6 |         6 |              0.0312 |
| ours_pred_sonata    | fpfh_teaser |     94 |        4 |        6 |         6 |              0.7539 |
| ours_pred_concerto  | ours_pred   |     96 |        1 |        7 |         6 |              0.0703 |
| ours_pred_concerto  | ours_gtseg  |     92 |        5 |        6 |         7 |              1      |
| ours_pred_concerto  | fpfh_ransac |     96 |        1 |        8 |         5 |              0.0391 |
| ours_pred_concerto  | fpfh_teaser |     94 |        3 |        6 |         7 |              0.5078 |
