# Predicted segmentation vs 3RScan annotation (157 scans)

Instances: class-agnostic, GT = non-structure objects with >= 50 vertices. Semantics: ScanNet-20 per-vertex IoU (GT from NYU40).

|   scans |   gt_objects |   pred_objects |   AP@25 |   AP@50 |   P@50 |   R@50 |   F1@50 |   mCov |   sem_mIoU |   sem_acc |   seg_stage_time_s |
|--------:|-------------:|---------------:|--------:|--------:|-------:|-------:|--------:|-------:|-----------:|----------:|-------------------:|
|   157.0 |       3523.0 |         9030.0 |    20.5 |     6.8 |   15.0 |   38.3 |    21.5 |   42.4 |       60.5 |      81.8 |                0.5 |

## Per-class semantic IoU

|   wall |   floor |   cabinet |   bed |   chair |   sofa |   table |   door |   window |   bookshelf |   picture |   counter |   desk |   curtain |   refrigerator |   shower curtain |   toilet |   sink |   bathtub |   otherfurniture |
|-------:|--------:|----------:|------:|--------:|-------:|--------:|-------:|---------:|------------:|----------:|----------:|-------:|----------:|---------------:|-----------------:|---------:|-------:|----------:|-----------------:|
|   73.9 |    81.7 |      67.9 |  59.2 |    77.0 |   75.6 |    72.5 |   48.7 |     56.8 |        50.9 |      16.7 |      25.5 |   66.9 |      75.1 |           57.4 |             73.0 |     82.7 |   52.9 |      60.7 |             35.9 |
