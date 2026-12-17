"""Module 1: Post-Training Quantization (PTQ) to pure INT8/UINT8/INT32."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torchvision import datasets, transforms

from golden import infer_image_fast
from train import TinyCNN


def quantize_weights_sym(weight: np.ndarray) -> tuple[np.ndarray, float]:
    """Symmetric per-tensor int8 weight quantization: s_w = max(|W|) / 127."""
    max_abs = float(np.max(np.abs(weight)))
    s_w = max_abs / 127.0 if max_abs > 0.0 else 1.0 / 127.0
    w_q = np.clip(np.rint(weight / s_w), -128, 127).astype(np.int8)
    return w_q, s_w


def quantize_bias_int32(
    bias: np.ndarray, s_in: float, s_w: float
) -> np.ndarray:
    """Quantize bias to int32: b_q = round(b / (s_in * s_w))."""
    return np.rint(bias / (s_in * s_w)).astype(np.int32)


def quantize_multiplier(real_multiplier: float) -> tuple[int, int]:
    """Approximate M = (s_in * s_w) / s_out as M0 (uint16) and shift (1..31)."""
    if real_multiplier <= 0.0:
        return 0, 1
    for shift in range(31, 0, -1):
        m0 = int(np.rint(real_multiplier * (1 << shift)))
        if 0 <= m0 <= 65535:
            return m0, shift
    return 65535, 1


@torch.no_grad()
def calibrate_activations(
    model: TinyCNN, data_dir: Path, num_samples: int, seed: int
) -> tuple[float, float]:
    """Estimate post-ReLU uint8 activation scales using 99.9th percentile."""
    train_ds = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(train_ds), size=num_samples, replace=False)

    batch = torch.stack([train_ds[int(i)][0] for i in indices], dim=0)
    model.eval()
    a1 = model.relu1(model.conv1(batch)).numpy()
    a2 = model.relu2(model.conv2(model.pool1(torch.from_numpy(a1)))).numpy()

    s_a1 = float(np.percentile(a1, 99.9)) / 255.0
    s_a2 = float(np.percentile(a2, 99.9)) / 255.0
    if s_a1 <= 0.0:
        s_a1 = 1.0 / 255.0
    if s_a2 <= 0.0:
        s_a2 = 1.0 / 255.0
    return s_a1, s_a2


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(description="Quantize TinyCNN FP32 -> INT8")
    parser.add_argument(
        "--model", type=Path, default=script_dir / "model_fp32.pt"
    )
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--calib-samples", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-params", type=Path, default=script_dir / "quant_params.json"
    )
    parser.add_argument(
        "--out-weights", type=Path, default=script_dir / "weights_int8.npz"
    )
    args = parser.parse_args()

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    model = TinyCNN()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    fp32_acc = float(ckpt.get("fp32_accuracy", 0.0))

    # Input scale: raw pixels 0..255 -> float [0..1] via / 255.0 (zero-point 0)
    s_in = 1.0 / 255.0
    s_a1, s_a2 = calibrate_activations(
        model, args.data_dir, args.calib_samples, args.seed
    )

    # Extract FP32 parameters
    w1_f = model.conv1.weight.detach().numpy()
    b1_f = model.conv1.bias.detach().numpy()
    w2_f = model.conv2.weight.detach().numpy()
    b2_f = model.conv2.bias.detach().numpy()
    wfc_f = model.fc.weight.detach().numpy()
    bfc_f = model.fc.bias.detach().numpy()

    # Quantize weights (int8 symmetric) and biases (int32)
    w_conv1, s_w1 = quantize_weights_sym(w1_f)
    b_conv1 = quantize_bias_int32(b1_f, s_in, s_w1)
    m0_1, shift_1 = quantize_multiplier((s_in * s_w1) / s_a1)

    w_conv2, s_w2 = quantize_weights_sym(w2_f)
    b_conv2 = quantize_bias_int32(b2_f, s_a1, s_w2)
    m0_2, shift_2 = quantize_multiplier((s_a1 * s_w2) / s_a2)

    w_fc, s_wfc = quantize_weights_sym(wfc_f)
    b_fc = quantize_bias_int32(bfc_f, s_a2, s_wfc)

    weights = {
        "w_conv1": w_conv1,
        "b_conv1": b_conv1,
        "w_conv2": w_conv2,
        "b_conv2": b_conv2,
        "w_fc": w_fc,
        "b_fc": b_fc,
    }

    quant_params = {
        "seed": args.seed,
        "calib_samples": args.calib_samples,
        "s_in": s_in,
        "conv1": {
            "s_w": s_w1,
            "s_out": s_a1,
            "M": (s_in * s_w1) / s_a1,
            "M0": m0_1,
            "shift": shift_1,
        },
        "conv2": {
            "s_w": s_w2,
            "s_out": s_a2,
            "M": (s_a1 * s_w2) / s_a2,
            "M0": m0_2,
            "shift": shift_2,
        },
        "fc": {
            "s_w": s_wfc,
            "s_in": s_a2,
        },
        "fp32_accuracy": fp32_acc,
    }

    # Evaluate pure-integer INT8 accuracy on all 10,000 MNIST test images
    test_ds = datasets.MNIST(root=str(args.data_dir), train=False, download=True)
    images_u8 = test_ds.data.numpy().astype(np.uint8)
    labels = test_ds.targets.numpy().astype(np.int64)

    correct = 0
    for idx in range(len(images_u8)):
        _, _, _, pred = infer_image_fast(images_u8[idx], weights, quant_params)
        if pred == int(labels[idx]):
            correct += 1

    int8_acc = 100.0 * correct / len(images_u8)
    acc_drop = fp32_acc - int8_acc
    quant_params["int8_accuracy"] = int8_acc
    quant_params["accuracy_drop_pts"] = acc_drop

    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_weights, **weights)
    with open(args.out_params, "w", encoding="utf-8") as f:
        json.dump(quant_params, f, indent=2)

    print(f"Conv1: M0={m0_1}, shift={shift_1}, s_w={s_w1:.6f}, s_out={s_a1:.6f}")
    print(f"Conv2: M0={m0_2}, shift={shift_2}, s_w={s_w2:.6f}, s_out={s_a2:.6f}")
    print(f"FP32 Accuracy: {fp32_acc:.2f}%")
    print(f"INT8 Accuracy: {int8_acc:.2f}% (Drop: {acc_drop:+.2f} pts)")
    if acc_drop >= 0.5:
        print(
            "WARNING: INT8 drop >= 0.5 pts. Try increasing --calib-samples or adding QAT."
        )
    print(f"Saved {args.out_params} and {args.out_weights}")


if __name__ == "__main__":
    main()
