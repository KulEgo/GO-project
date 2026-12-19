r"""Summarize the six 300-second CIFAR-100 simplified ViT experiments.

Run from the project root:
    .\.venv_clean\Scripts\python.exe .\summarize_equal_time.py

Requires matplotlib. Reads JSON created by compare_equal_time.py. Does NOT
train models and does NOT modify the original experiment JSON files.
"""

import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "equal_time"
SEEDS = (42, 43, 44)
PATCHES = (2, 1)


def load_results():
    results = {}
    for patch in PATCHES:
        for seed in SEEDS:
            matches = sorted(RESULTS.glob(f"patch{patch}_seed{seed}_*.json"))
            if not matches:
                raise SystemExit(
                    f"MISSING: patch={patch}, seed={seed}. Expected JSON in {RESULTS}"
                )
            if len(matches) > 1:
                print(f"NOTE: {len(matches)} files for patch={patch}, seed={seed}; using {matches[-1].name}")
            source = matches[-1]
            data = json.loads(source.read_text(encoding="utf-8"))
            if data.get("patch_size") != patch or data.get("seed") != seed:
                raise SystemExit(f"Mismatch in {source.name}: patch/seed differs from filename")
            expected = {
                "experiment": "equal_training_wallclock_pilot",
                "train_size": 45000,
                "validation_size": 5000,
                "batch_size": 64,
                "budget_seconds": 300.0,
                "lr": 0.0003,
                "weight_decay": 0.05,
            }
            for field, value in expected.items():
                if data.get(field) != value:
                    raise SystemExit(f"Unexpected {field} in {source.name}: {data.get(field)!r}")
            for field in ("validation_acc1_percent", "validation_acc5_percent", "training_steps"):
                if not isinstance(data.get(field), (float, int)):
                    raise SystemExit(f"Missing or invalid {field} in {source.name}")
            results[(patch, seed)] = (data, source.name)
    return results


def main():
    if not RESULTS.is_dir():
        raise SystemExit(f"Directory not found: {RESULTS}")
    runs = load_results()
    fields = [
        "model", "patch_size", "seed", "parameters", "acc1_percent",
        "acc5_percent", "training_steps", "train_seconds", "gpu_gib", "source_json",
    ]
    with (RESULTS / "summary_runs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for patch in PATCHES:
            for seed in SEEDS:
                data, filename = runs[patch, seed]
                writer.writerow({
                    "model": "ViT 2x2" if patch == 2 else "Pixel ViT 1x1",
                    "patch_size": patch,
                    "seed": seed,
                    "parameters": data["parameters"],
                    "acc1_percent": data["validation_acc1_percent"],
                    "acc5_percent": data["validation_acc5_percent"],
                    "training_steps": data["training_steps"],
                    "train_seconds": data["train_wall_seconds"],
                    "gpu_gib": data["peak_pytorch_allocated_gpu_gib"],
                    "source_json": filename,
                })

    summaries = {}
    for patch in PATCHES:
        stats = {}
        for key in ("validation_acc1_percent", "validation_acc5_percent", "training_steps"):
            series = [runs[patch, seed][0][key] for seed in SEEDS]
            stats[key] = {"mean": statistics.mean(series), "sample_sd": statistics.stdev(series)}
        summaries[patch] = stats

    # Plot A: all independent seeds, with the exact values, not just averages.
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for patch, label in ((2, "ViT 2x2"), (1, "Pixel ViT 1x1")):
        accuracies = [runs[patch, seed][0]["validation_acc1_percent"] for seed in SEEDS]
        ax.plot(SEEDS, accuracies, marker="o", label=label)
    ax.set_xticks(SEEDS)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Validation top-1 accuracy (%)")
    ax.set_title("CIFAR-100: equal 300-second training budget")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_by_seed.png", dpi=180)
    plt.close(fig)

    # Plot B: aggregated top-1 and sample standard deviations.
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    labels = ["ViT 2x2", "Pixel ViT 1x1"]
    means = [summaries[p]["validation_acc1_percent"]["mean"] for p in PATCHES]
    sds = [summaries[p]["validation_acc1_percent"]["sample_sd"] for p in PATCHES]
    ax.bar(labels, means, yerr=sds, capsize=7, width=0.55)
    ax.set_ylim(0, max(means) + 8)
    ax.set_ylabel("Validation top-1 accuracy (%)")
    ax.set_title("Mean +/- sample SD across 3 seeds")
    for index, (mean, sd) in enumerate(zip(means, sds)):
        ax.text(index, mean + sd + 0.7, f"{mean:.2f}% +/- {sd:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(RESULTS / "accuracy_mean_sd.png", dpi=180)
    plt.close(fig)

    gap = summaries[2]["validation_acc1_percent"]["mean"] - summaries[1]["validation_acc1_percent"]["mean"]
    lines = [
        "# Equal-time CIFAR-100 scaling experiment (simplified models)",
        "",
        "Each variant receives 300 seconds of training per seed, batch size 64, seeds 42/43/44.",
        "Values are held-out validation metrics on 5,000 CIFAR-100 training-split images.",
        "",
        "| Model | Parameters | Acc@1 mean +/- sample SD | Acc@5 mean +/- sample SD | Mean steps |",
        "|---|---:|---:|---:|---:|",
    ]
    for patch, label in ((2, "ViT 2x2"), (1, "Pixel ViT 1x1")):
        stats = summaries[patch]
        a1, a5, steps = (stats[k] for k in ("validation_acc1_percent", "validation_acc5_percent", "training_steps"))
        params = runs[patch, 42][0]["parameters"]
        lines.append(f"| {label} | {params:,} | {a1['mean']:.2f} +/- {a1['sample_sd']:.2f}% | {a5['mean']:.2f} +/- {a5['sample_sd']:.2f}% | {steps['mean']:.0f} |")
    lines += [
        "",
        f"**Observed Acc@1 gap:** ViT 2x2 is higher by {gap:.2f} percentage points on average.",
        "",
        "**Limitations:** models have unequal parameter counts; equal wall-clock time is not equal FLOPs;",
        "this is a small-model scaling study, not a replication of Table 3 of the paper.",
        "Three seeds do not by themselves establish statistical significance or generality.",
        "This evaluation is NOT on the official CIFAR-100 test split.",
        "",
        "Figures: `accuracy_by_seed.png`, `accuracy_mean_sd.png`.",
        "Raw per-run file names are retained in `summary_runs.csv`.",
    ]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nCreated in", RESULTS)
    for fn in ("summary_runs.csv", "summary.md", "accuracy_by_seed.png", "accuracy_mean_sd.png"):
        print(" -", fn)


if __name__ == "__main__":
    main()
