"""Short CIFAR-100 smoke training for the TinyViT in benchmark_tiny.py.

This is NOT a reproduction of Table 3(a): only a few optimization steps are
performed, validation is on a subset of the original 45k/5k training split,
and the full paper training recipe is not reproduced.
"""

import argparse
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from benchmark_tiny import TinyViT

ROOT = Path(__file__).resolve().parent


def run(args: argparse.Namespace) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found. This test requires an NVIDIA GPU.")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")

    dataset = datasets.CIFAR100(
        root=ROOT / "data",
        train=True,
        download=False,
        transform=transforms.ToTensor(),
    )
    train_set, val_set = random_split(
        dataset,
        [45000, 5000],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = TinyViT(args.patch_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.reset_peak_memory_stats()

    print(
        f"START TinyViT patch={args.patch_size}, batch={args.batch_size}, "
        f"train_steps={args.train_steps}, val_batches={args.val_batches}, seed={args.seed}",
        flush=True,
    )
    model.train()
    steps_done = 0
    images_seen = 0
    weighted_loss = 0.0
    torch.cuda.synchronize()
    start = time.perf_counter()
    for images, labels in train_loader:
        if steps_done >= args.train_steps:
            break
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        images_seen += labels.size(0)
        weighted_loss += loss.item() * labels.size(0)
        steps_done += 1
        if steps_done % 10 == 0:
            print(f"Training steps: {steps_done}/{args.train_steps}", flush=True)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start

    model.eval()
    val_count = 0
    correct1 = 0
    correct5 = 0
    torch.cuda.synchronize()
    start_val = time.perf_counter()
    with torch.inference_mode():
        for idx, (images, labels) in enumerate(val_loader):
            if idx >= args.val_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
            pred_top5 = logits.topk(5, dim=1).indices
            correct1 += (pred_top5[:, 0] == labels).sum().item()
            correct5 += (pred_top5 == labels[:, None]).any(dim=1).sum().item()
            val_count += labels.size(0)
    torch.cuda.synchronize()
    val_seconds = time.perf_counter() - start_val

    result = {
        "experiment": "tiny_cifar100_smoke_NOT_full_reproduction",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "dataset": "CIFAR-100",
        "train_size": len(train_set),
        "validation_size": len(val_set),
        "validation_images_evaluated": val_count,
        "split_seed": 42,
        "seed": args.seed,
        "patch_size": args.patch_size,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": args.batch_size,
        "lr": 3e-4,
        "weight_decay": 0.05,
        "training_steps": steps_done,
        "training_images_seen": images_seen,
        "train_seconds": round(train_seconds, 3),
        "validation_seconds": round(val_seconds, 3),
        "mean_training_loss": round(weighted_loss / images_seen, 5),
        "validation_acc1_percent": round(correct1 / val_count * 100, 3),
        "validation_acc5_percent": round(correct5 / val_count * 100, 3),
        "peak_pytorch_allocated_gpu_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        "peak_pytorch_reserved_gpu_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
        "warning": "Short smoke test, not full training. Accuracy on a validation subset, not official CIFAR-100 test set.",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyViT short CIFAR-100 training smoke test")
    parser.add_argument("--patch-size", type=int, choices=(1, 2), required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-steps", type=int, default=20)
    parser.add_argument("--val-batches", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.batch_size, args.train_steps, args.val_batches) < 1:
        parser.error("batch-size, train-steps and val-batches must be positive")
    result = run(args)
    output = ROOT / "results" / "tiny_smoke"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"tiny_patch{args.patch_size}_seed{args.seed}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("RESULT", json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    print("Saved:", path, flush=True)


if __name__ == "__main__":
    main()
