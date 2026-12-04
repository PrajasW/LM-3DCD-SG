# Two-visit relocalization (78 pairs)

| method        |   pairs |   returned (%) |   succ@10cm/10° (%) |   succ@20cm/20° (%) |   RR@0.2m (%) |   median RRE (°) |   median RTE (cm) |   wrong (%) |   time/pair (s) |   time online (s) | static P/R (%)   |
|:--------------|--------:|---------------:|--------------------:|--------------------:|--------------:|-----------------:|------------------:|------------:|----------------:|------------------:|:-----------------|
| ours          |      78 |          89.74 |               70.51 |               88.46 |         88.46 |             0.97 |              4.50 |        1.28 |            0.20 |              0.15 | 74.4/72.8        |
| ours_centroid |      78 |          93.59 |               51.28 |               84.62 |         84.62 |             1.56 |              9.27 |        8.97 |            0.09 |              0.04 | 74.4/72.8        |

Published numbers on the baselines' own protocol (SGAligner sub-scan pairs, not comparable 1:1 with the table above):

| Method | Setting | RRE (deg) | RTE (cm) | RR (%) |
|---|---|---|---|---|
| SGAligner (ICCV'23) | GT graphs, identity init | 1.012 | 1.67 | 99.40 |
| SG-PGM (CVPR'24) | GT graphs, random transform | 1.567 | 3.51 | 98.72 |
| SG-Reg (T-RO'25) | 3RScan-GT pairs | - | - | 82.0 (SG-PGM 79.4 on same) |
| SGAligner++ (2025) | no registration numbers, no code | - | - | - |
