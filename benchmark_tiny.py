"""GPU feasibility benchmark for a Tiny ViT with CIFAR-100-sized inputs.

This is a SYNTHETIC benchmark, not the paper's training run:
- random images/labels, no dataset read and no checkpoint saved;
- 12 Transformer layers, hidden size 192, 12 attention heads, MLP size 768;
- patch sizes 2 and 1 are benchmarked sequentially with a tiny batch;
- estimates activation memory and elapsed step time on the local GPU.
"""

import argparse
import gc
import json
import time

import torch
from torch import nn


class TinyViT(nn.Module):
    def __init__(self, patch_size: int):
        super().__init__()
        if patch_size not in (1, 2):
            raise ValueError("patch_size must be 1 or 2")
        hidden = 192
        num_tokens = (32 // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, hidden, patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden))
        self.pos_embed = nn.Parameter(torch.randn(1, num_tokens + 1, hidden) * 0.02)
        block = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=12,
            dim_feedforward=768,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            block, num_layers=12, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, 100)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1) + self.pos_embed
        return self.head(self.norm(self.transformer(tokens)[:, 0]))


def benchmark(patch_size: int, batch_size: int, steps: int) -> dict:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = TinyViT(patch_size).to("cuda").train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scaler = torch.amp.GradScaler("cuda")
    images = torch.randn(batch_size, 3, 32, 32, device="cuda")
    labels = torch.randint(0, 100, (batch_size,), device="cuda")
    criterion = nn.CrossEntropyLoss()

    start = time.perf_counter()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    result = {
        "patch_size": patch_size,
        "tokens_including_cls": (32 // patch_size) ** 2 + 1,
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": batch_size,
        "steps": steps,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
    }
    del model, optimizer, scaler, images, labels, criterion, logits, loss
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny ViT GPU feasibility check")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--patch-size", type=int, choices=(1, 2), default=None,
                        help="Run just one patch size; default benchmarks 2 then 1")
    args = parser.parse_args()
    if args.batch_size < 1 or args.steps < 1:
        parser.error("batch-size and steps must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is not available")

    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("Torch:", torch.__version__, flush=True)
    print("GPU capacity (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), flush=True)
    print("Synthetic tensors only; this is NOT a reproduction result.\n", flush=True)
    for patch in ([args.patch_size] if args.patch_size is not None else [2, 1]):
        print(f"START patch_size={patch}, batch_size={args.batch_size}, steps={args.steps}", flush=True)
        try:
            result = benchmark(patch, args.batch_size, args.steps)
        except torch.cuda.OutOfMemoryError as error:
            print(json.dumps({"patch_size": patch, "status": "CUDA_OUT_OF_MEMORY", "error": str(error)[:350]}, indent=2), flush=True)
            torch.cuda.empty_cache()
            continue
        print("RESULT", json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
