r"""Train reconstructed TinyViT on CIFAR-100, logging full-validation metrics.

A controlled scaling/feasibility experiment, NOT the original paper recipe:
12-layer/192-wide architecture, but batch=32, LR=3e-4, WD=0.05,
no paper augmentation or 2400-epoch schedule. No official test-set evaluation.

Usage (PowerShell):
  .\.venv_clean\Scripts\python.exe .\train_tiny.py --patch-size 2 --epochs 1 --batch-size 32
  .\.venv_clean\Scripts\python.exe .\train_tiny.py --patch-size 1 --epochs 1 --batch-size 32
  .\.venv_clean\Scripts\python.exe .\train_tiny.py --patch-size 2 --epochs 5 --batch-size 32 --resume
"""
import argparse
import csv
import json
import os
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
FIELDS = ["epoch", "train_loss", "val_acc1_percent", "val_acc5_percent", "train_seconds", "val_seconds", "peak_allocated_gib", "peak_reserved_gib"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, int]:
    model.eval()
    count = top1 = top5 = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
            preds = logits.topk(5, dim=1).indices
            top1 += (preds[:, 0] == labels).sum().item()
            top5 += (preds == labels.unsqueeze(1)).any(dim=1).sum().item()
            count += labels.size(0)
    return 100 * top1 / count, 100 * top5 / count, count


def write_outputs(directory: Path, history: list[dict], metadata: dict) -> None:
    with (directory / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in history:
            writer.writerow({field: row[field] for field in FIELDS})
    (directory / "run.json").write_text(
        json.dumps({**metadata, "history": history}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CIFAR-100 TinyViT full-epoch experiment (not original paper recipe)")
    parser.add_argument("--patch-size", type=int, required=True, choices=[1, 2])
    parser.add_argument("--epochs", type=int, default=1, help="Total target epochs, including already completed ones on resume")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=200)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.log_every < 1:
        parser.error("epochs, batch-size, log-every must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU is required")

    set_seed(args.seed)
    device = torch.device("cuda")
    output = ROOT / "results" / "tiny_train" / f"patch{args.patch_size}_seed{args.seed}"
    checkpoint_path = output / "checkpoint_last.pt"
    if checkpoint_path.exists() and not args.resume:
        parser.error(f"Previous run exists at {checkpoint_path}; pass --resume or choose another seed")
    if args.resume and not checkpoint_path.exists():
        parser.error(f"Cannot resume: checkpoint not found: {checkpoint_path}")
    output.mkdir(parents=True, exist_ok=True)

    dataset = datasets.CIFAR100(root=ROOT / "data", train=True, download=False, transform=transforms.ToTensor())
    train_set, val_set = random_split(dataset, [45000, 5000], generator=torch.Generator().manual_seed(42))
    train_gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=train_gen, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)

    model = TinyViT(args.patch_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda")
    first_epoch, history = 1, []
    if args.resume:
        # Only load checkpoints produced by this local script; untrusted .pt files are unsafe with weights_only=False.
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        for key, expected in [("patch_size", args.patch_size), ("batch_size", args.batch_size), ("seed", args.seed), ("lr", args.lr), ("weight_decay", args.weight_decay)]:
            if saved["config"][key] != expected:
                parser.error(f"Resume mismatch in {key}: checkpoint={saved['config'][key]}, CLI={expected}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        train_gen.set_state(saved["train_generator_state"])
        torch.set_rng_state(saved["torch_rng_state"])
        torch.cuda.set_rng_state_all(saved["cuda_rng_states"])
        random.setstate(saved["python_rng_state"])
        first_epoch = saved["epoch"] + 1
        history = saved["history"]

    metadata = {
        "experiment": "tiny_cifar100_scaling_partial_reproduction_NOT_paper_recipe",
        "gpu": torch.cuda.get_device_name(0), "torch_version": torch.__version__,
        "patch_size": args.patch_size, "parameters": sum(p.numel() for p in model.parameters()),
        "seed": args.seed, "split_seed": 42, "train_size": 45000, "validation_size": 5000,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "optimizer": "AdamW", "schedule": "constant LR", "augmentation": "ToTensor only",
        "evaluated_on": "5000-image held-out split from CIFAR-100 training set; NOT official 10000-image test set",
        "notes": "Not the 2400-epoch paper training recipe; metrics are for scaling pilot only.",
    }
    print("GPU:", metadata["gpu"], "| parameters:", metadata["parameters"], flush=True)
    print(f"Train: 45000 | full validation: 5000 | epochs {first_epoch}..{args.epochs}", flush=True)
    if first_epoch > args.epochs:
        print("Already completed target epoch count. Nothing to do.", flush=True)
        return

    for epoch in range(first_epoch, args.epochs + 1):
        model.train()
        torch.cuda.reset_peak_memory_stats()
        sum_loss, n_images = 0.0, 0
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            sum_loss += loss.detach().item() * labels.numel()
            n_images += labels.numel()
            if step % args.log_every == 0:
                torch.cuda.synchronize()
                print(f"Epoch {epoch}/{args.epochs}, step {step}/{len(train_loader)}, elapsed {time.perf_counter()-start:.1f}s", flush=True)
        torch.cuda.synchronize()
        train_secs = time.perf_counter() - start
        torch.cuda.synchronize()
        start = time.perf_counter()
        acc1, acc5, val_count = evaluate(model, val_loader, device)
        torch.cuda.synchronize()
        val_secs = time.perf_counter() - start
        row = {
            "epoch": epoch, "train_loss": round(sum_loss / n_images, 6),
            "val_acc1_percent": round(acc1, 3), "val_acc5_percent": round(acc5, 3),
            "train_seconds": round(train_secs, 3), "val_seconds": round(val_secs, 3),
            "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
            "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        }
        history.append(row)
        metadata["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        metadata["validation_images_evaluated"] = val_count
        write_outputs(output, history, metadata)
        temp_path = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "train_generator_state": train_gen.get_state(),
            "torch_rng_state": torch.get_rng_state(), "cuda_rng_states": torch.cuda.get_rng_state_all(),
            "python_rng_state": random.getstate(), "history": history,
            "config": {"patch_size": args.patch_size, "batch_size": args.batch_size, "seed": args.seed,
                       "lr": args.lr, "weight_decay": args.weight_decay},
        }, temp_path)
        os.replace(temp_path, checkpoint_path)
        print("EPOCH RESULT:", json.dumps(row, ensure_ascii=False), flush=True)
        print("Saved:", output / "run.json", flush=True)
    print("FINISHED. This is a scaling experiment, NOT a full replication of Table 3.", flush=True)


if __name__ == "__main__":
    main()
