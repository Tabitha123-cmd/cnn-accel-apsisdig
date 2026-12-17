"""Module 1: Train TinyCNN (FP32) on MNIST with hardware-friendly layers."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class TinyCNN(nn.Module):
    """Lightweight MNIST CNN matching the INT8 RTL accelerator topology.

    Topology (2,346 parameters total):
        Input (1x28x28)
        -> Conv2d(1, 4, 3, valid) + ReLU + MaxPool2d(2) -> (4x13x13)
        -> Conv2d(4, 8, 3, valid) + ReLU + MaxPool2d(2) -> (8x5x5)
        -> Flatten (channel-major, 200)
        -> Linear(200, 10)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 4, kernel_size=3, padding=0, bias=True)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(4, 8, kernel_size=3, padding=0, bias=True)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc = nn.Linear(8 * 5 * 5, 10, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))
        x = self.pool2(self.relu2(self.conv2(x)))
        x = x.reshape(x.size(0), -1)  # Channel-major: [N, C, H, W] -> [N, C*H*W]
        return self.fc(x)


def set_seed(seed: int) -> None:
    """Fix all RNG seeds for reproducible CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def get_mnist_loaders(
    data_dir: Path, batch_size: int
) -> tuple[DataLoader, DataLoader]:
    """Load MNIST using pure 1/255 scaling (no mean/std normalization)."""
    # transforms.ToTensor() scales uint8 [0..255] -> float32 [0.0..1.0] via / 255.0
    transform = transforms.ToTensor()
    train_ds = datasets.MNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_ds = datasets.MNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0
    )
    return train_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Compute top-1 accuracy percentage on a dataset loader."""
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += int((preds == labels).sum().item())
        total += labels.size(0)
    return 100.0 * correct / total


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Train TinyCNN FP32 on MNIST")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument(
        "--out-model", type=Path, default=script_dir / "model_fp32.pt"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")

    train_loader, test_loader = get_mnist_loaders(args.data_dir, args.batch_size)

    model = TinyCNN().to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"TinyCNN initialized on CPU | Total parameters: {param_count}")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * images.size(0)

        avg_loss = running_loss / len(train_loader.dataset)
        test_acc = evaluate(model, test_loader, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {avg_loss:.4f} | Test Acc: {test_acc:.2f}%"
        )

    final_acc = evaluate(model, test_loader, device)
    args.out_model.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "fp32_accuracy": final_acc,
            "seed": args.seed,
            "epochs": args.epochs,
        },
        args.out_model,
    )
    print(f"\nSaved FP32 model to {args.out_model} (Test Acc: {final_acc:.2f}%)")
    if final_acc < 96.0:
        print("WARNING: Accuracy is below the 96% minimum threshold.")
    elif final_acc < 97.0:
        print("NOTE: Accuracy >= 96% minimum, but below the 97% target.")


if __name__ == "__main__":
    main()
