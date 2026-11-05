# Pilot experiment: equal wall-clock training time

**Experiment ID:** `equal_training_wallclock_pilot`  
**Date:** 2026-11-05 (UTC)  
**Status:** Completed exploratory pilot (not paper replication)

## Question

Under the same five-minute training-time budget on one GPU, how do simplified ViT models with 2×2 patches and individual-pixel tokens compare on CIFAR-100 validation accuracy?

## Fixed conditions

- Dataset: CIFAR-100, 45,000 training samples and 5,000 validation samples.
- Hardware: NVIDIA GeForce RTX 5060 Laptop GPU.
- Software: PyTorch 2.11.0+cu128.
- Random seed: 42.
- Batch size: 64.
- Learning rate: 0.0003.
- Weight decay: 0.05.
- Training budget: 300 seconds per model (training wall-clock time).
- Model implementation: simplified Vision Transformers from `models.py`; models have unequal parameter counts.
- Evaluation: validation Accuracy@1 and Accuracy@5.

## Commands

```powershell
python .\compare_equal_time.py --patch-size 2 --minutes 5
python .\compare_equal_time.py --patch-size 1 --minutes 5
```

## Observed results

| Variable | 2×2 patches | 1×1 pixels |
|---|---:|---:|
| UTC result timestamp | 2026-11-05T08:47:35.031350+00:00 | 2026-11-05T08:54:51.851709+00:00 |
| Parameters | 90,916 | 139,492 |
| Actual train wall time (s) | 300.01 | 300.02 |
| Training steps | 21,772 | 5,917 |
| Images processed with repeats | 1,391,728 | 378,240 |
| Complete training passes | 30 | 8 |
| Mean train loss | 2.43616 | 3.27155 |
| Validation Accuracy@1 (%) | 35.80 | 27.78 |
| Validation Accuracy@5 (%) | 66.32 | 57.62 |
| Peak PyTorch allocated GPU memory (GiB) | 0.097 | 0.320 |

## Descriptive comparisons

- Accuracy@1 gap: **8.02 percentage points** in favor of 2×2 patches.
- Accuracy@5 gap: **8.70 percentage points** in favor of 2×2 patches.
- The 2×2 model completed **about 3.68×** as many training steps in the same time.
- The 1×1 model's reported peak PyTorch allocated memory was **about 3.30×** that of the 2×2 model.

## Cautions

This is a *pilot*, not a reproduction of the paper's original configurations. The simplified models have different parameter counts; the timing budget equalizes GPU wall-clock time, not FLOPs. The memory figures describe peak memory **allocated by PyTorch**, not total device usage. Only one seed was tested. Accuracy is measured on the held-out validation subset, not on the CIFAR-100 official test set. The reported mean training loss is not necessarily directly comparable across runs of unequal numbers of steps.

## Preregistration and provenance

The experiment took place on 2026-11-05. When preparing the first GitHub upload, no prior Git commit was found in the old OneDrive repository or the new working directory. The first GitHub commit must not be described as a preregistration commit preceding the completed experiment. If a hypothesis had been recorded earlier in a separate dated document, cite that record accurately; otherwise treat this comparison as exploratory and preregister follow-up tests before running them.

## Next steps

1. Repeat the pilot with multiple seeds and retain all resulting output files.
2. Distinguish wall-clock-limited comparisons from matched-parameter, matched-FLOPs and matched-epoch experiments.
3. Document deviations from the original paper's setup, and evaluate feasibility of the original reproduction with available hardware.
