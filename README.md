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

## Final reduced-budget experiment (2026-12-19)

The main completed experiment is a **partial scaling / equal-wall-clock study**, **not** a full reproduction of Table 3(a) of Nguyen et al. (ICLR 2025).

We compared the existing simplified `VisionTransformer` with `patch_size=2` (90,916 parameters) and `patch_size=1` (139,492 parameters) on CIFAR-100. Each model was trained for **300 seconds** on an NVIDIA RTX 5060 Laptop GPU with **three seeds: 42, 43, 44**.

- Data: CIFAR-100, fixed 45,000/5,000 train/held-out validation split with split seed 42; **not the official test split**.
- Batch size: 64; optimizer: AdamW; LR: `3e-4`; weight decay: `0.05`.
- Environment used: Windows, Python 3.12, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`.
- Each row below reports the mean and **sample standard deviation** over 3 runs.

| Metric | ViT 2x2 | Pixel ViT 1x1 |
|---|---:|---:|
| Validation Top-1 accuracy | **35.25% ± 0.54%** | 27.54% ± 0.30% |
| Validation Top-5 accuracy | **65.96% ± 0.51%** | 57.33% ± 0.27% |
| Mean training steps in 300 seconds | 22,942 | 5,862 |
| PyTorch peak allocated GPU memory | 0.097 GiB | 0.320 GiB |

The mean Top-1 gap was **+7.71 percentage points in favor of the 2x2-patch model**. This result characterizes the selected **fixed-time, reduced-capacity** setting only. It cannot confirm or refute the ICLR paper's full-scale result: model sizes are not matched, 300 seconds is not equal FLOPs, the original training recipe was not reproduced, and evaluation used a held-out subset rather than the official CIFAR-100 test set.

### Reproduction (Windows PowerShell)

Install the project's dependencies and make the CIFAR-100 training dataset available in `data/`. From the repository root, run these commands separately for each `seed` in `42`, `43`, `44`:

```powershell
.\.venv_clean\Scripts\python.exe .\compare_equal_time.py --patch-size 2 --minutes 5 --seed 42
.\.venv_clean\Scripts\python.exe .\compare_equal_time.py --patch-size 1 --minutes 5 --seed 42
```

Change `--seed` to `43` and `44` for the remaining four runs. Then aggregate the results:

```powershell
.\.venv_clean\Scripts\python.exe .\summarize_equal_time.py
```

The reproducibility bundle is in [`results/equal_time/`](results/equal_time/): six raw run JSON files, `summary_runs.csv`, `summary.md`, [`accuracy_by_seed.png`](results/equal_time/accuracy_by_seed.png), and [`accuracy_mean_sd.png`](results/equal_time/accuracy_mean_sd.png). The summarizer does not retrain the models.

### Additional feasibility checks

A separate reconstructed `TinyViT` architecture (12 layers, width 192, 12 heads, about 5.4–5.6M parameters) was benchmarked and trained for initial epochs using `benchmark_tiny.py` and `train_tiny.py`. The 2x2 model reached 29.90% Top-1 after five epochs (seed 42), whereas the 1x1 model was trained for only one epoch. **These unequal-epoch results are not a balanced accuracy comparison.** They are included as a hardware feasibility demonstration, not as the primary three-seed result.

Protocol changes, including the decision to shorten training after the original seed-42 pilot, are documented in [`DECISIONS.md`](DECISIONS.md). The earlier 5-epoch × 3-seed TinyViT plan was superseded by the fixed-time study.

### AI disclosure

ChatGPT was used as a support tool during code development, result analysis and report drafting. The numeric results were obtained from actual local scripts and archived JSON logs. Verify and adapt this disclosure to the contributors' actual work before submitting.

