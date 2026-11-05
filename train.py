
import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from models import VisionTransformer


BASE_DIR = Path(__file__).resolve().parent


def evaluate(model, loader, device, max_batches):
    model.eval()
    correct = 0
    total = 0

    with torch.inference_mode():
        for i, (images, labels) in enumerate(loader):
            if max_batches and i >= max_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            with torch.autocast("cuda", enabled=device.type == "cuda"):
                predictions = model(images)

            correct += (predictions.argmax(1) == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch-size", type=int, choices=[1, 2, 4], default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--max-val-batches", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device, flush=True)

    # Используем уже скачанный CIFAR-100
    dataset = datasets.CIFAR100(
        root=BASE_DIR / "data",
        train=True,
        download=False,
        transform=transforms.ToTensor()
    )

    # 45000 изображений для обучения
    # 5000 изображений для валидации
    train_data, val_data = random_split(
        dataset,
        [45000, 5000],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda"
    )

    model = VisionTransformer(
        patch_size=args.patch_size
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.05
    )

    criterion = nn.CrossEntropyLoss()

    # Ускорение обучения на NVIDIA GPU
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    output_dir = BASE_DIR / "results"
    output_dir.mkdir(exist_ok=True)

    print("Patch size:", args.patch_size)
    print("Train images:", len(train_data))
    print("Validation images:", len(val_data))

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0
        total_images = 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        start = time.perf_counter()

        for i, (images, labels) in enumerate(train_loader):
            if args.max_train_batches and i >= args.max_train_batches:
                break

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", enabled=device.type == "cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * labels.size(0)
            total_images += labels.size(0)

            if (i + 1) % 10 == 0:
                print(
                    f"Epoch {epoch} | Batch {i + 1} | "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

        val_acc = evaluate(
            model, val_loader, device, args.max_val_batches
        )

        if device.type == "cuda":
            torch.cuda.synchronize()
            peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        else:
            peak_memory = 0.0

        elapsed = time.perf_counter() - start
        avg_loss = total_loss / total_images

        print(f"\nEpoch: {epoch}")
        print(f"Train loss: {avg_loss:.4f}")
        print(f"Validation accuracy: {val_acc:.2f}%")
        print(f"Time: {elapsed:.1f} seconds")
        print(f"Peak GPU memory: {peak_memory:.2f} GB\n")

        name = f"vit_patch{args.patch_size}"

        # Записываем результаты эксперимента
        csv_path = output_dir / f"{name}.csv"
        write_header = not csv_path.exists()

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow([
                    "epoch", "loss", "val_accuracy",
                    "time_sec", "gpu_memory_gb",
                    "train_images"
                ])
            writer.writerow([
                epoch, avg_loss, val_acc,
                elapsed, peak_memory, total_images
            ])

        # Сохраняем модель после каждой эпохи
        torch.save(
            {
                "epoch": epoch,
                "patch_size": args.patch_size,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            },
            output_dir / f"{name}.pt"
        )

    print("TRAINING FINISHED")


if __name__ == "__main__":
    main()
