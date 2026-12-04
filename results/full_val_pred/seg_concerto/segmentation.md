# Predicted segmentation vs 3RScan annotation (157 scans)

Instances: class-agnostic, GT = non-structure objects with >= 50 vertices. Semantics: ScanNet-20 per-vertex IoU (GT from NYU40).

|   scans |   gt_objects |   pred_objects |   AP@25 |   AP@50 |   P@50 |   R@50 |   F1@50 |   mCov |   sem_mIoU |   sem_acc |   seg_stage_time_s |
|--------:|-------------:|---------------:|--------:|--------:|-------:|-------:|--------:|-------:|-----------:|----------:|-------------------:|
|   157.0 |       3523.0 |         9745.0 |    17.2 |     4.8 |   12.7 |   35.2 |    18.7 |   40.8 |       56.3 |      80.9 |                0.4 |

## Per-class semantic IoU

|   wall |   floor |   cabinet |   bed |   chair |   sofa |   table |   door |   window |   bookshelf |   picture |   counter |   desk |   curtain |   refrigerator |   shower curtain |   toilet |   sink |   bathtub |   otherfurniture |
|-------:|--------:|----------:|------:|--------:|-------:|--------:|-------:|---------:|------------:|----------:|----------:|-------:|----------:|---------------:|-----------------:|---------:|-------:|----------:|-----------------:|
|   74.6 |    80.9 |      65.9 |  31.5 |    75.1 |   70.1 |    68.8 |   48.1 |     57.8 |        51.8 |      15.4 |      23.8 |   60.9 |      72.3 |           37.9 |             54.8 |     83.3 |   51.4 |      68.4 |             33.1 |
