# Step 4: objects that moved (110 pairs)

Map objects: 3104 (static 1654, absent 931, moved 383, removed 84, deformed 52). Annotated moves: median displacement 16.5 cm (symmetry-aware; 22.6 cm as raw mean point displacement), 38% below 10 cm. Detection threshold 10 cm.

## All pairs (a declined relocalization = no output)

| method                |   GT moved |   GT moved ≥10cm |   pred. moved |   TP |   precision (%) |   recall (%) |   recall ≥10cm (%) |   F1 ≥10cm (%) |   FP: static |   FP: wrong instance |   FP: other |   median ADD (cm) |   median ADD-S (cm) |   ADD-S<10cm (%) |   groups (≥2 obj.) |   group purity (%) |   time/pair (s) |
|:----------------------|-----------:|-----------------:|--------------:|-----:|----------------:|-------------:|-------------------:|---------------:|-------------:|---------------------:|------------:|------------------:|--------------------:|-----------------:|-------------------:|-------------------:|----------------:|
| Ours (Step 4)         |        383 |              236 |           325 |  130 |            40.0 |         33.9 |               52.5 |           45.4 |          105 |                   32 |          58 |               6.3 |                 3.6 |             93.8 |                 23 |               32.1 |             0.3 |
| Ours, GT pose         |        383 |              236 |           425 |  152 |            35.8 |         39.7 |               58.9 |           44.5 |          175 |                   35 |          63 |               4.8 |                 2.8 |             97.4 |                 31 |               25.3 |             0.4 |
| Ours, no groups       |        383 |              236 |           327 |  133 |            40.7 |         34.7 |               53.4 |           46.2 |          106 |                   31 |          57 |               6.1 |                 3.5 |             94.7 |                  0 |              nan   |             0.3 |
| Ours, no static check |        383 |              236 |           242 |   89 |            36.8 |         23.2 |               36.9 |           36.8 |           75 |                   25 |          53 |               6.6 |                 3.7 |             92.1 |                 23 |               32.1 |             0.1 |
| Nearest centroid      |        383 |              236 |           517 |  122 |            23.6 |         31.9 |               49.2 |           31.9 |          296 |                   29 |          70 |              20.0 |                 7.4 |             68.0 |                  0 |              nan   |             0.0 |

## Only pairs relocalized within 20 cm / 20° (98 pairs)

| method                |   GT moved |   GT moved ≥10cm |   pred. moved |   TP |   precision (%) |   recall (%) |   recall ≥10cm (%) |   F1 ≥10cm (%) |   FP: static |   FP: wrong instance |   FP: other |   median ADD (cm) |   median ADD-S (cm) |   ADD-S<10cm (%) |
|:----------------------|-----------:|-----------------:|--------------:|-----:|----------------:|-------------:|-------------------:|---------------:|-------------:|---------------------:|------------:|------------------:|--------------------:|-----------------:|
| Ours (Step 4)         |        352 |              216 |           300 |  126 |            42.0 |         35.8 |               55.6 |           47.8 |          101 |                   28 |          45 |               6.2 |                 3.5 |             95.2 |
| Ours, GT pose         |        383 |              236 |           425 |  152 |            35.8 |         39.7 |               58.9 |           44.5 |          175 |                   35 |          63 |               4.8 |                 2.8 |             97.4 |
| Ours, no groups       |        352 |              216 |           302 |  129 |            42.7 |         36.6 |               56.5 |           48.6 |          102 |                   26 |          45 |               5.9 |                 3.5 |             96.1 |
| Ours, no static check |        352 |              216 |           222 |   85 |            38.3 |         24.1 |               38.4 |           38.4 |           72 |                   24 |          41 |               6.4 |                 3.6 |             94.1 |
| Nearest centroid      |        352 |              216 |           475 |  117 |            24.6 |         33.2 |               51.4 |           33.3 |          272 |                   28 |          58 |              18.2 |                 7.0 |             69.2 |

## Where the annotated moves ≥10 cm go

| method                |   found |   moved, wrong instance |   static (moved too little to see) |   static (identical object in its place) |   unmatched (to Step 5) |   no pose |
|:----------------------|--------:|------------------------:|-----------------------------------:|-----------------------------------------:|------------------------:|----------:|
| Ours (Step 4)         |     124 |                      30 |                                 33 |                                       11 |                      31 |         7 |
| Ours, GT pose         |     139 |                      34 |                                 27 |                                        8 |                      28 |         0 |
| Ours, no groups       |     126 |                      29 |                                 33 |                                       11 |                      30 |         7 |
| Ours, no static check |      87 |                      23 |                                 70 |                                       18 |                      31 |         7 |
| Nearest centroid      |     116 |                      28 |                                 64 |                                       17 |                       4 |         7 |

## Recall by annotated displacement (m)

| GT displacement   |   Ours (Step 4) |   Ours, GT pose |   Ours, no groups |   Ours, no static check |   Nearest centroid |    n |
|:------------------|----------------:|----------------:|------------------:|------------------------:|-------------------:|-----:|
| [0.0, 0.05)       |             0.0 |             0.0 |               0.0 |                     0.0 |                1.1 | 88.0 |
| [0.05, 0.1)       |            10.2 |            22.0 |              11.9 |                     3.4 |                8.5 | 59.0 |
| [0.1, 0.2)        |            56.1 |            72.7 |              56.1 |                    19.7 |               28.8 | 66.0 |
| [0.2, 0.5)        |            50.0 |            51.1 |              51.1 |                    35.6 |               57.8 | 90.0 |
| [0.5, 1.0)        |            45.2 |            47.6 |              47.6 |                    45.2 |               50.0 | 42.0 |
| [1.0, inf)        |            60.5 |            65.8 |              60.5 |                    60.5 |               63.2 | 38.0 |
