import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.ToTensor()

# Загружаем CIFAR-100
train_dataset = datasets.CIFAR100(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.CIFAR100(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

# Подготавливаем загрузчик данных
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

print("Train:", len(train_dataset))
print("Test:", len(test_dataset))
print("Classes:", len(train_dataset.classes))
print("CUDA:", torch.cuda.is_available())

images, labels = next(iter(train_loader))
print("Batch shape:", images.shape)

# Показываем картинку
plt.imshow(images[0].permute(1, 2, 0).numpy())
plt.title(train_dataset.classes[labels[0].item()])
plt.axis("off")
plt.show()
