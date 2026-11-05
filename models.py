
import torch
import torch.nn as nn
from torchvision import datasets, transforms


class VisionTransformer(nn.Module):
    def __init__(self, patch_size=2):
        super().__init__()

        self.patch_size = patch_size
        self.num_patches = (32 // patch_size) ** 2
        embed_dim = 64

        # Разделение изображения на патчи
        self.patch_embed = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Специальный токен для классификации
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # Позиционная информация о патчах
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim) * 0.02
        )

        # Основная часть Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=128,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            enable_nested_tensor=False
        )

        self.norm = nn.LayerNorm(embed_dim)

        # Предсказание одной из 100 категорий
        self.head = nn.Linear(embed_dim, 100)

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).transpose(1, 2)

        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)

        x = x + self.pos_embed
        x = self.transformer(x)

        return self.head(self.norm(x[:, 0]))


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    dataset = datasets.CIFAR100(
        root="./data",
        train=False,
        download=False,
        transform=transforms.ToTensor()
    )

    # Берём 2 изображения для проверки
    images = torch.stack(
        [dataset[i][0] for i in range(2)]
    ).to(device)

    for patch_size in [2, 1]:
        model = VisionTransformer(
            patch_size=patch_size
        ).to(device)

        model.eval()

        with torch.inference_mode():
            output = model(images)

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"\nPatch size: {patch_size}x{patch_size}")
        print(f"Tokens: {model.num_patches}")
        print(f"Parameters: {parameters:,}")
        print(f"Output shape: {output.shape}")

        del model, output

    print("\nSUCCESS: Both models work!")
