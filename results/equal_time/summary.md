# Equal-time CIFAR-100 scaling experiment (simplified models)

Each variant receives 300 seconds of training per seed, batch size 64, seeds 42/43/44.
Values are held-out validation metrics on 5,000 CIFAR-100 training-split images.

| Model | Parameters | Acc@1 mean +/- sample SD | Acc@5 mean +/- sample SD | Mean steps |
|---|---:|---:|---:|---:|
| ViT 2x2 | 90,916 | 35.25 +/- 0.54% | 65.96 +/- 0.51% | 22942 |
| Pixel ViT 1x1 | 139,492 | 27.54 +/- 0.30% | 57.33 +/- 0.27% | 5862 |

**Observed Acc@1 gap:** ViT 2x2 is higher by 7.71 percentage points on average.

**Limitations:** models have unequal parameter counts; equal wall-clock time is not equal FLOPs;
this is a small-model scaling study, not a replication of Table 3 of the paper.
Three seeds do not by themselves establish statistical significance or generality.
This evaluation is NOT on the official CIFAR-100 test split.

Figures: `accuracy_by_seed.png`, `accuracy_mean_sd.png`.
Raw per-run file names are retained in `summary_runs.csv`.
