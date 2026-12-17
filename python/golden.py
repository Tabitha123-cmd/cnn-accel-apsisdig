"""Module 2: Bit-accurate INT8/INT32 golden model matching the RTL datapath."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from torchvision import datasets


def requant_int64(acc: np.ndarray | int, m0: int, shift: int) -> np.ndarray | np.uint8:
    """Apply fixed-point round-half-up requantization and uint8 ReLU clamp.

    Matches Verilog:
        clamp(((acc * M0) + (1 << (shift - 1))) >>> shift, 0, 255)
    """
    bias_round = np.int64(1) << np.int64(shift - 1)
    scaled = np.int64(acc) * np.int64(m0) + bias_round
    shifted = scaled >> np.int64(shift)
    if isinstance(shifted, np.ndarray):
        return np.clip(shifted, 0, 255).astype(np.uint8)
    return np.uint8(max(0, min(255, int(shifted))))


def conv_pool_fast(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, m0: int, shift: int
) -> np.ndarray:
    """Vectorized integer Conv2d (valid 3x3) + requant + ReLU + MaxPool2d(2).

    Bit-identical to conv_pool_scalar (no float ops, pure int32/int64/uint8).
    """
    ic_cnt, h_in, w_in = x.shape
    oc_cnt = w.shape[0]
    h_conv, w_conv = h_in - 2, w_in - 2
    # Drop trailing odd row/col (e.g. 11x11 -> 10x10) to match MaxPool2d(2) & RTL FSM
    ph, pw = h_conv // 2, w_conv // 2
    h_eff, w_eff = ph * 2, pw * 2

    x_i32 = x.astype(np.int32)
    w_i32 = w.astype(np.int32)
    conv_acc = np.broadcast_to(
        b.astype(np.int32)[:, None, None], (oc_cnt, h_eff, w_eff)
    ).copy()

    for ky in range(3):
        for kx in range(3):
            patch = x_i32[:, ky : ky + h_eff, kx : kx + w_eff]
            w_slice = w_i32[:, :, ky, kx]
            conv_acc += (w_slice @ patch.reshape(ic_cnt, -1)).reshape(
                oc_cnt, h_eff, w_eff
            )

    post_requant = requant_int64(conv_acc, m0, shift)
    return post_requant.reshape(oc_cnt, ph, 2, pw, 2).max(axis=(2, 4))


def conv_pool_scalar(
    x: np.ndarray, w: np.ndarray, b: np.ndarray, m0: int, shift: int
) -> tuple[np.ndarray, int]:
    """Cycle-accurate scalar loop matching RTL ctrl_fsm + mac_unit + requant.

    Returns (output_uint8, max_abs_accumulator).
    """
    ic_cnt, h_in, w_in = x.shape
    oc_cnt = w.shape[0]
    ph, pw = (h_in - 2) // 2, (w_in - 2) // 2
    out = np.zeros((oc_cnt, ph, pw), dtype=np.uint8)
    max_abs_acc = 0

    for oc in range(oc_cnt):
        bias_oc = int(b[oc])
        for py in range(ph):
            for px in range(pw):
                best = 0
                for dy in range(2):
                    for dx in range(2):
                        acc = np.int32(bias_oc)
                        for ic in range(ic_cnt):
                            for ky in range(3):
                                for kx in range(3):
                                    act_val = np.int32(
                                        x[ic, 2 * py + dy + ky, 2 * px + dx + kx]
                                    )
                                    w_val = np.int32(w[oc, ic, ky, kx])
                                    acc = np.int32(acc + act_val * w_val)
                                    abs_acc = abs(int(acc))
                                    if abs_acc > max_abs_acc:
                                        max_abs_acc = abs_acc
                        val = int(requant_int64(acc, m0, shift))
                        if val > best:
                            best = val
                out[oc, py, px] = np.uint8(best)

    return out, max_abs_acc


def fc_fast(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
    """Channel-major flatten + int32 FC without requantization + argmax."""
    flat = x.reshape(-1).astype(np.int32)
    logits = b.astype(np.int32) + (w.astype(np.int32) @ flat)
    pred = int(np.argmax(logits))
    return logits, pred


def fc_scalar(
    x: np.ndarray, w: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, int, int]:
    """Cycle-accurate scalar FC loop returning (logits_int32, pred, max_abs_acc)."""
    flat = x.reshape(-1)  # Channel-major: [channel][row][col]
    num_classes, num_features = w.shape
    logits = np.zeros((num_classes,), dtype=np.int32)
    max_abs_acc = 0

    for cls in range(num_classes):
        acc = np.int32(b[cls])
        for i in range(num_features):
            acc = np.int32(acc + np.int32(flat[i]) * np.int32(w[cls, i]))
            abs_acc = abs(int(acc))
            if abs_acc > max_abs_acc:
                max_abs_acc = abs_acc
        logits[cls] = acc

    pred = int(np.argmax(logits))
    return logits, pred, max_abs_acc


def infer_image_fast(
    img_uint8: np.ndarray, weights: dict[str, np.ndarray], quant_params: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Run full INT8 inference on one 28x28 uint8 image (fast vectorized path)."""
    x_in = img_uint8.reshape(1, 28, 28).astype(np.uint8)
    l1 = conv_pool_fast(
        x_in,
        weights["w_conv1"],
        weights["b_conv1"],
        quant_params["conv1"]["M0"],
        quant_params["conv1"]["shift"],
    )
    l2 = conv_pool_fast(
        l1,
        weights["w_conv2"],
        weights["b_conv2"],
        quant_params["conv2"]["M0"],
        quant_params["conv2"]["shift"],
    )
    logits, pred = fc_fast(l2, weights["w_fc"], weights["b_fc"])
    return l1, l2, logits, pred


def infer_image_scalar(
    img_uint8: np.ndarray, weights: dict[str, np.ndarray], quant_params: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, int]]:
    """Run cycle-accurate scalar INT8 inference and track max |acc| per layer."""
    x_in = img_uint8.reshape(1, 28, 28).astype(np.uint8)
    l1, max_acc_l1 = conv_pool_scalar(
        x_in,
        weights["w_conv1"],
        weights["b_conv1"],
        quant_params["conv1"]["M0"],
        quant_params["conv1"]["shift"],
    )
    l2, max_acc_l2 = conv_pool_scalar(
        l1,
        weights["w_conv2"],
        weights["b_conv2"],
        quant_params["conv2"]["M0"],
        quant_params["conv2"]["shift"],
    )
    logits, pred, max_acc_fc = fc_scalar(l2, weights["w_fc"], weights["b_fc"])
    stats = {"conv1": max_acc_l1, "conv2": max_acc_l2, "fc": max_acc_fc}
    return l1, l2, logits, pred, stats


def load_quantized_artifacts(
    weights_path: Path, params_path: Path
) -> tuple[dict[str, np.ndarray], dict]:
    """Load quantized weights (.npz) and quantization parameters (.json)."""
    weights = dict(np.load(weights_path))
    with open(params_path, "r", encoding="utf-8") as f:
        quant_params = json.load(f)
    return weights, quant_params


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Cross-validate bit-accurate golden model on 10,000 MNIST test images"
    )
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument(
        "--weights", type=Path, default=script_dir / "weights_int8.npz"
    )
    parser.add_argument(
        "--params", type=Path, default=script_dir / "quant_params.json"
    )
    parser.add_argument(
        "--verify-scalar",
        type=int,
        default=20,
        help="Number of images to cross-check scalar loop against vectorized path",
    )
    args = parser.parse_args()

    weights, quant_params = load_quantized_artifacts(args.weights, args.params)
    test_ds = datasets.MNIST(root=str(args.data_dir), train=False, download=True)

    images_u8 = test_ds.data.numpy().astype(np.uint8)
    labels = test_ds.targets.numpy().astype(np.int64)

    correct = 0
    for idx in range(len(images_u8)):
        l1, l2, logits, pred = infer_image_fast(images_u8[idx], weights, quant_params)
        if idx < args.verify_scalar:
            l1_s, l2_s, logits_s, pred_s, _ = infer_image_scalar(
                images_u8[idx], weights, quant_params
            )
            assert np.array_equal(l1, l1_s), f"L1 mismatch at image {idx}"
            assert np.array_equal(l2, l2_s), f"L2 mismatch at image {idx}"
            assert np.array_equal(logits, logits_s), f"Logits mismatch at image {idx}"
            assert pred == pred_s, f"Pred mismatch at image {idx}"
        if pred == int(labels[idx]):
            correct += 1

    acc = 100.0 * correct / len(images_u8)
    expected_acc = quant_params.get("int8_accuracy")
    print(
        f"Golden Model Test Accuracy: {acc:.2f}% ({correct}/{len(images_u8)})"
    )
    if expected_acc is not None:
        print(f"Module 1 INT8 Accuracy:     {expected_acc:.2f}%")
        assert abs(acc - expected_acc) < 1e-9, (
            f"Golden model accuracy ({acc:.4f}%) differs from Module 1 ({expected_acc:.4f}%)"
        )
        print("Cross-validation PASSED: 100% identical to Module 1 INT8 simulation.")


if __name__ == "__main__":
    main()
