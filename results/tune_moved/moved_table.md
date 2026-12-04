# Step 4: objects that moved (78 pairs)

Map objects: 1740 (static 999, absent 434, moved 224, deformed 57, removed 26). Annotated moves: median displacement 14.8 cm (symmetry-aware; 18.8 cm as raw mean point displacement), 42% below 10 cm. Detection threshold 10 cm.

## All pairs (a declined relocalization = no output)

| method                |   GT moved |   GT moved ≥10cm |   pred. moved |   TP |   precision (%) |   recall (%) |   recall ≥10cm (%) |   F1 ≥10cm (%) |   FP: static |   FP: wrong instance |   FP: other |   median ADD (cm) |   median ADD-S (cm) |   ADD-S<10cm (%) |   groups (≥2 obj.) |   group purity (%) |   time/pair (s) |
|:----------------------|-----------:|-----------------:|--------------:|-----:|----------------:|-------------:|-------------------:|---------------:|-------------:|---------------------:|------------:|------------------:|--------------------:|-----------------:|-------------------:|-------------------:|----------------:|
| Ours (Step 4)         |        224 |              130 |           138 |   80 |            58.0 |         35.7 |               56.2 |           57.0 |           29 |                    7 |          22 |               6.9 |                 3.6 |             95.0 |                 12 |               57.7 |             0.1 |
| Ours, GT pose         |        224 |              130 |           247 |   91 |            36.8 |         40.6 |               66.2 |           47.3 |          119 |                    9 |          28 |               4.1 |                 2.6 |             96.7 |                 21 |               28.6 |             0.2 |
| Ours, no groups       |        224 |              130 |           138 |   79 |            57.2 |         35.3 |               55.4 |           56.3 |           29 |                    7 |          23 |               6.3 |                 3.4 |             94.9 |                  0 |              nan   |             0.1 |
| Ours, no static check |        224 |              130 |            95 |   56 |            58.9 |         25.0 |               42.3 |           49.3 |           15 |                    7 |          17 |               7.5 |                 3.5 |             96.4 |                 12 |               57.7 |             0.1 |
| Nearest centroid      |        224 |              130 |           251 |   75 |            29.9 |         33.5 |               54.6 |           38.6 |          145 |                    5 |          26 |              17.7 |                 6.7 |             73.3 |                  0 |              nan   |             0.0 |

## Only pairs relocalized within 20 cm / 20° (69 pairs)

| method                |   GT moved |   GT moved ≥10cm |   pred. moved |   TP |   precision (%) |   recall (%) |   recall ≥10cm (%) |   F1 ≥10cm (%) |   FP: static |   FP: wrong instance |   FP: other |   median ADD (cm) |   median ADD-S (cm) |   ADD-S<10cm (%) |
|:----------------------|-----------:|-----------------:|--------------:|-----:|----------------:|-------------:|-------------------:|---------------:|-------------:|---------------------:|------------:|------------------:|--------------------:|-----------------:|
| Ours (Step 4)         |        199 |              117 |           133 |   78 |            58.6 |         39.2 |               60.7 |           59.6 |           27 |                    7 |          21 |               6.7 |                 3.6 |             94.9 |
| Ours, GT pose         |        224 |              130 |           247 |   91 |            36.8 |         40.6 |               66.2 |           47.3 |          119 |                    9 |          28 |               4.1 |                 2.6 |             96.7 |
| Ours, no groups       |        199 |              117 |           133 |   77 |            57.9 |         38.7 |               59.8 |           58.8 |           27 |                    7 |          22 |               6.2 |                 3.3 |             94.8 |
| Ours, no static check |        199 |              117 |            92 |   55 |            59.8 |         27.6 |               46.2 |           52.1 |           14 |                    7 |          16 |               7.4 |                 3.5 |             96.4 |
| Nearest centroid      |        199 |              117 |           238 |   74 |            31.1 |         37.2 |               59.8 |           40.9 |          133 |                    5 |          26 |              17.7 |                 6.7 |             73.0 |

## Where the annotated moves ≥10 cm go

| method                |   found |   moved, wrong instance |   static (moved too little to see) |   static (identical object in its place) |   unmatched (to Step 5) |   no pose |
|:----------------------|--------:|------------------------:|-----------------------------------:|-----------------------------------------:|------------------------:|----------:|
| Ours (Step 4)         |      73 |                       6 |                                 30 |                                        0 |                      11 |        10 |
| Ours, GT pose         |      86 |                       8 |                                 22 |                                        0 |                      14 |         0 |
| Ours, no groups       |      72 |                       6 |                                 30 |                                        0 |                      12 |        10 |
| Ours, no static check |      55 |                       6 |                                 48 |                                        0 |                      11 |        10 |
| Nearest centroid      |      71 |                       4 |                                 42 |                                        0 |                       3 |        10 |

## Recall by annotated displacement (m)

| GT displacement   |   Ours (Step 4) |   Ours, GT pose |   Ours, no groups |   Ours, no static check |   Nearest centroid |    n |
|:------------------|----------------:|----------------:|------------------:|------------------------:|-------------------:|-----:|
| [0.0, 0.05)       |             3.8 |             0.0 |               3.8 |                     0.0 |                1.9 | 52.0 |
| [0.05, 0.1)       |            11.9 |            11.9 |              11.9 |                     2.4 |                7.1 | 42.0 |
| [0.1, 0.2)        |            35.1 |            51.4 |              35.1 |                     8.1 |               18.9 | 37.0 |
| [0.2, 0.5)        |            70.9 |            76.4 |              69.1 |                    58.2 |               69.1 | 55.0 |
| [0.5, 1.0)        |            52.6 |            73.7 |              52.6 |                    47.4 |               63.2 | 19.0 |
| [1.0, inf)        |            57.9 |            57.9 |              57.9 |                    57.9 |               73.7 | 19.0 |
