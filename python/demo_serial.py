"""Module 5: Live FPGA UART classification demo (115200 baud 8N1)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import serial
from torchvision import datasets

from golden import infer_image_fast, load_quantized_artifacts


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent

    parser = argparse.ArgumentParser(
        description="Send MNIST test images over UART (0xA5 + 784 bytes) to Cyclone V FPGA"
    )
    parser.add_argument("--port", type=str, required=True, help="Serial port (e.g. COM3 or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=project_root / "data")
    parser.add_argument("--weights", type=Path, default=script_dir / "weights_int8.npz")
    parser.add_argument("--params", type=Path, default=script_dir / "quant_params.json")
    args = parser.parse_args()

    weights, quant_params = load_quantized_artifacts(args.weights, args.params)
    test_ds = datasets.MNIST(root=str(args.data_dir), train=False, download=True)
    images_u8 = test_ds.data.numpy().astype(np.uint8)
    labels = test_ds.targets.numpy().astype(np.int64)

    rng = np.random.default_rng(args.seed)
    indices = rng.choice(len(images_u8), size=args.num_images, replace=False)

    matches = 0
    correct_fpga = 0

    with serial.Serial(args.port, baudrate=args.baud, timeout=2.0) as ser:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        time.sleep(0.1)

        for count, idx in enumerate(indices, start=1):
            img = images_u8[int(idx)]
            label = int(labels[int(idx)])
            _, _, _, golden_pred = infer_image_fast(img, weights, quant_params)

            packet = bytes([0xA5]) + img.reshape(-1).tobytes()
            ser.write(packet)
            ser.flush()

            reply = ser.read(1)
            if len(reply) != 1:
                raise TimeoutError(f"Timed out waiting for FPGA reply on image {count}")

            fpga_pred = reply[0]
            if fpga_pred == golden_pred:
                matches += 1
            if fpga_pred == label:
                correct_fpga += 1

            print(
                f"[{count:03d}/{args.num_images:03d}] "
                f"Label={label} | Golden={golden_pred} | FPGA={fpga_pred}"
            )

    print(
        f"\nFPGA vs Golden Match: {matches}/{args.num_images} "
        f"({100.0 * matches / args.num_images:.2f}%)"
    )
    print(
        f"FPGA MNIST Accuracy:  {correct_fpga}/{args.num_images} "
        f"({100.0 * correct_fpga / args.num_images:.2f}%)"
    )


if __name__ == "__main__":
    main()
