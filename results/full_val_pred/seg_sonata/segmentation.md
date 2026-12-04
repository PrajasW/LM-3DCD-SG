# Predicted segmentation vs 3RScan annotation (157 scans)

Instances: class-agnostic, GT = non-structure objects with >= 50 vertices. Semantics: ScanNet-20 per-vertex IoU (GT from NYU40).

|   scans |   gt_objects |   pred_objects |   AP@25 |   AP@50 |   P@50 |   R@50 |   F1@50 |   mCov |   sem_mIoU |   sem_acc |   seg_stage_time_s |
|--------:|-------------:|---------------:|--------:|--------:|-------:|-------:|--------:|-------:|-----------:|----------:|-------------------:|
|   157.0 |       3523.0 |        12933.0 |    12.8 |     2.2 |    7.4 |   27.3 |    11.7 |   36.9 |       54.0 |      78.0 |                0.5 |

## Per-class semantic IoU

|   wall |   floor |   cabinet |   bed |   chair |   sofa |   table |   door |   window |   bookshelf |   picture |   counter |   desk |   curtain |   refrigerator |   shower curtain |   toilet |   sink |   bathtub |   otherfurniture |
|-------:|--------:|----------:|------:|--------:|-------:|--------:|-------:|---------:|------------:|----------:|----------:|-------:|----------:|---------------:|-----------------:|---------:|-------:|----------:|-----------------:|
|   71.0 |    80.5 |      54.8 |  42.2 |    72.6 |   70.0 |    65.1 |   48.1 |     54.2 |        34.1 |      33.6 |      24.9 |   38.1 |      70.7 |           50.1 |             60.0 |     77.9 |   57.8 |      52.7 |             21.6 |
