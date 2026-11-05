# Pixel Transformer — CIFAR-100 reproduction project

A student research project investigating Vision Transformers with different patch sizes on **CIFAR-100**.

**Status: pilot experiments, not yet a reproduction of the original paper's reported results.** The currently implemented models are simplified, and their parameter counts differ.

## Research question

How does using individual pixels (`patch_size=1`) rather than 2×2 patches (`patch_size=2`) affect classification accuracy and training efficiency, particularly under a fixed wall-clock GPU time budget?

The broader goal is to investigate and attempt to reproduce selected CIFAR-100 results from *An Image is Worth More Than 16×16 Patches: Exploring Transformers on Individual Pixels* (ICLR 2025). The pilot results below **do not** reproduce the paper's original architectures or Table 3.

## Code

- `load_dataset.py` — CIFAR-100 dataset loading.
- `models.py` — simplified Vision Transformer implementation.
- `train.py` — train/validation experiment runner.
- `plot_results.py` — plot training results.
- `compare_equal_time.py` — pilot comparison at a fixed wall-clock training time.

## Environment

The pilot runs were performed on Windows with:

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- PyTorch: `2.11.0+cu128`
- Dataset: CIFAR-100, 45,000 training and 5,000 validation images
- Random seed: `42`

The CIFAR-100 test set (10,000 images) was **not used** to produce the reported pilot accuracy values.

## Reproduce the wall-clock pilot

Create a Python environment with a working CUDA-enabled version of PyTorch and torchvision. The two models can be run separately:

```powershell
python .\compare_equal_time.py --patch-size 2 --minutes 5
python .\compare_equal_time.py --patch-size 1 --minutes 5
```

If CIFAR-100 has not yet been downloaded, obtain it via `torchvision.datasets.CIFAR100(root='./data', train=True, download=True)` and the corresponding test set before running the script. Training outputs may vary between hardware and software versions.

## Preliminary results — 2026-11-05

Both models were trained for **300 seconds each** on the same GPU, with batch size 64, learning rate 0.0003, weight decay 0.05, and random seed 42.

| Metric | ViT, 2×2 patches | Pixel ViT, 1×1 |
|---|---:|---:|
| Parameters | 90,916 | 139,492 |
| Actual training time | 300.01 s | 300.02 s |
| Training steps | 21,772 | 5,917 |
| Training image presentations | 1,391,728 | 378,240 |
| Complete training-data passes | 30 | 8 |
| Mean training loss (reported by script) | 2.43616 | 3.27155 |
| Validation Accuracy@1 | **35.80%** | **27.78%** |
| Validation Accuracy@5 | **66.32%** | **57.62%** |
| Peak PyTorch allocated GPU memory | 0.097 GiB | 0.320 GiB |

The 2×2 patch model achieved **8.02 percentage points** higher validation Accuracy@1 and completed about **3.68×** as many optimization steps under the same training-time budget.

### Interpretation and limitations

These are **single-seed, preliminary results on simplified models**. They are not a controlled comparison of equal model sizes, and equal elapsed training time is not equal floating-point operations (FLOPs). The measurements cannot be used to claim the original paper's findings are incorrect or to establish a general architectural advantage. Multiple seeds and a closer reconstruction of the reported architectures and training protocol are needed.

See [`docs/pilot-experiment.md`](docs/pilot-experiment.md) for experiment details and [`results/equal_time_pilot_2026-11-05.json`](results/equal_time_pilot_2026-11-05.json) for the exact recorded metrics.

## Repository contents and excluded files

Source code and lightweight output files may be committed. Downloaded data (`data/`), virtual environments (`.venv*/`), and large checkpoint files (`*.pt`, `*.pth`, etc.) are intentionally excluded via `.gitignore`.

## Research record

The pilot ran on **2026-11-05**. No earlier Git commit recording the hypotheses was found in either working directory at the time the repository was prepared. Do not present this first commit as proof of preregistration. Any dated, independent preregistration evidence should be documented separately if available.
