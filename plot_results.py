
import csv
from pathlib import Path
import matplotlib.pyplot as plt

experiments = {
    "ViT 2x2": Path("results/vit_3epochs/vit_patch2.csv"),
    "Pixel ViT 1x1": Path("results/vit_patch1.csv"),
}

for metric, title, filename in [
    ("val_accuracy", "Validation Accuracy (%)", "accuracy.png"),
    ("loss", "Train Loss", "loss.png"),
]:
    plt.figure(figsize=(8, 5))

    for name, path in experiments.items():
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))[-3:]

        values = [float(row[metric]) for row in rows]

        plt.plot(
            range(1, len(values) + 1),
            values,
            marker="o",
            label=name
        )

    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.title(title)
    plt.xticks([1, 2, 3])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(filename, dpi=150)
    plt.close()

    print("Saved:", filename)
