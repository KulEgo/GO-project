r"""Pilot comparison of two existing VisionTransformer configurations.

Measures validation accuracy after an equal TRAINING wall-clock budget.
This is NOT a reproduction of the paper and NOT an equal-FLOPs experiment.
Run only after committing the pre-registered expectations.

Examples (PowerShell, from the project root):
    .\.venv_clean\Scripts\python.exe .\compare_equal_time.py --patch-size 2 --minutes 5
    .\.venv_clean\Scripts\python.exe .\compare_equal_time.py --patch-size 1 --minutes 5
"""

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from models import VisionTransformer

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def validate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    model.eval()
    total = top1 = top5 = 0
    for images, labels in loader:
        images = images.to("cuda", non_blocking=True)
        labels = labels.to("cuda", non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(images)
        best5 = logits.topk(5, dim=1).indices
        top1 += (best5[:, 0] == labels).sum().item()
        top5 += (best5 == labels[:, None]).any(dim=1).sum().item()
        total += labels.size(0)
    return 100.0 * top1 / total, 100.0 * top5 / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Time-budget pilot for the existing simplified ViTs")
    parser.add_argument("--patch-size", type=int, choices=(1, 2), required=True)
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.minutes <= 0 or args.batch_size <= 0:
        parser.error("--minutes and --batch-size must both be greater than zero")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: this experiment is designed for an NVIDIA GPU")

    set_seed(args.seed)
    dataset = datasets.CIFAR100(
        root=ROOT / "data", train=True, download=False,
        transform=transforms.ToTensor(),
    )
    train_data, val_data = random_split(
        dataset, [45000, 5000], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_data, batch_size=256, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    model = VisionTransformer(patch_size=args.patch_size).to("cuda")
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    # Warm-up WITHOUT updating model weights; keep it outside the timed training.
    model.train()
    warm_images, warm_labels = next(iter(train_loader))
    warm_images = warm_images.to("cuda")
    warm_labels = warm_labels.to("cuda")
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            warm_loss = loss_fn(model(warm_images), warm_labels)
        scaler.scale(warm_loss).backward()
        torch.cuda.synchronize()
    optimizer.zero_grad(set_to_none=True)
    del warm_images, warm_labels, warm_loss

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Patch: {args.patch_size}x{args.patch_size} | Params: {param_count:,}", flush=True)
    print(f"Training budget: {args.minutes:g} min | Batch: {args.batch_size} | Seed: {args.seed}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    budget_sec = args.minutes * 60.0
    steps = 0
    seen = 0
    epoch_passes = 0
    loss_weighted = 0.0
    torch.cuda.synchronize()
    started = time.perf_counter()

    while True:
        for images, labels in train_loader:
            torch.cuda.synchronize()
            if time.perf_counter() - started >= budget_sec:
                break

            model.train()
            images = images.to("cuda", non_blocking=True)
            labels = labels.to("cuda", non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = loss_fn(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()

            n = labels.size(0)
            loss_weighted += loss.item() * n
            seen += n
            steps += 1
            if steps % 100 == 0:
                print(f"Steps: {steps} | Images: {seen} | {time.perf_counter()-started:.1f}s", flush=True)
        else:
            epoch_passes += 1
            continue
        break

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    # Validation is separate from training budget by design.
    acc1, acc5 = validate(model, val_loader)

    result = {
        "experiment": "equal_training_wallclock_pilot",
        "warning": "Simplified models; unequal parameter counts; wall time is NOT equal FLOPs",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "dataset": "CIFAR-100",
        "train_size": len(train_data),
        "validation_size": len(val_data),
        "patch_size": args.patch_size,
        "parameters": param_count,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": 3e-4,
        "weight_decay": 0.05,
        "budget_seconds": budget_sec,
        "train_wall_seconds": round(elapsed, 2),
        "training_steps": steps,
        "training_images_processed": seen,
        "complete_train_passes": epoch_passes,
        "mean_training_loss": round(loss_weighted / seen, 5) if seen else None,
        "validation_acc1_percent": round(acc1, 3),
        "validation_acc5_percent": round(acc5, 3),
        "peak_pytorch_allocated_gpu_gib": round(peak_gb, 3),
    }
    outdir = ROOT / "results" / "equal_time"
    outdir.mkdir(parents=True, exist_ok=True)
    filename = f"patch{args.patch_size}_seed{args.seed}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    path = outdir / filename
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRESULT")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
