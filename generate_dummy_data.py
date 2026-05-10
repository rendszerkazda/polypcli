#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _ensure_clean_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for file_path in path.glob("*.png"):
        file_path.unlink()


def _make_cropped_like_image(rng: np.random.Generator, label: int, size: int) -> Image.Image:
    # White background to mimic segmented/cropped lesion images.
    image = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(image)

    cx = int(rng.integers(size // 4, 3 * size // 4))
    cy = int(rng.integers(size // 4, 3 * size // 4))
    rx = int(rng.integers(size // 8, size // 4))
    ry = int(rng.integers(size // 8, size // 4))

    if label == 1:
        lesion_color = (
            int(rng.integers(130, 220)),
            int(rng.integers(40, 120)),
            int(rng.integers(40, 120)),
        )
    else:
        lesion_color = (
            int(rng.integers(80, 170)),
            int(rng.integers(80, 170)),
            int(rng.integers(120, 210)),
        )

    draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=lesion_color)

    for _ in range(int(rng.integers(4, 9))):
        x1 = int(rng.integers(0, size))
        y1 = int(rng.integers(0, size))
        x2 = int(np.clip(x1 + rng.integers(-30, 30), 0, size - 1))
        y2 = int(np.clip(y1 + rng.integers(-30, 30), 0, size - 1))
        draw.line((x1, y1, x2, y2), fill=(245, 245, 245), width=int(rng.integers(1, 3)))

    return image


def _make_full_frame_like_image(rng: np.random.Generator, label: int, size: int) -> Image.Image:
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    base = np.array(
        [
            int(rng.integers(35, 90)),
            int(rng.integers(45, 100)),
            int(rng.integers(35, 90)),
        ],
        dtype=np.uint8,
    )
    arr[:] = base

    for _ in range(10):
        x0 = int(rng.integers(0, size - 20))
        y0 = int(rng.integers(0, size - 20))
        w = int(rng.integers(12, size // 3))
        h = int(rng.integers(12, size // 3))
        color = np.array(
            [
                int(rng.integers(60, 200)),
                int(rng.integers(60, 200)),
                int(rng.integers(60, 200)),
            ],
            dtype=np.uint8,
        )
        arr[y0 : y0 + h, x0 : x0 + w] = color

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    cx = int(rng.integers(size // 4, 3 * size // 4))
    cy = int(rng.integers(size // 4, 3 * size // 4))
    r = int(rng.integers(size // 10, size // 4))
    lesion = (220, 120, 90) if label == 1 else (140, 170, 190)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), outline=lesion, width=4)

    return img


def _write_split(
    root: Path,
    split_name: str,
    per_class_count: int,
    img_size: int,
    full_frame: bool,
    rng: np.random.Generator,
) -> None:
    for label in (0, 1):
        class_dir = root / split_name / str(label)
        _ensure_clean_dir(class_dir)
        for i in range(per_class_count):
            patient_group = i // 2
            patient_id = f"DUMMY_{split_name.upper()}_{label}_{patient_group:03d}"
            filename = f"{patient_id}_{i:03d}.png"
            if full_frame:
                image = _make_full_frame_like_image(rng, label, img_size)
            else:
                image = _make_cropped_like_image(rng, label, img_size)
            image.save(class_dir / filename)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate non-confidential dummy data for Polypcli.")
    parser.add_argument("--output_root", type=str, default=".", help="Root directory where data folders are created.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible data.")
    parser.add_argument("--train_per_class", type=int, default=20, help="Images per class in train split.")
    parser.add_argument("--val_per_class", type=int, default=5, help="Images per class in val split.")
    parser.add_argument("--test_per_class", type=int, default=5, help="Images per class in test split.")
    parser.add_argument("--cropped_size", type=int, default=512, help="Image size for data/ (CNN-style).")
    parser.add_argument("--full_size", type=int, default=224, help="Image size for data_full/ (ViT-style).")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output_root = Path(args.output_root).resolve()
    data_root = output_root / "data"
    data_full_root = output_root / "data_full"

    for root, img_size, full_frame in (
        (data_root, args.cropped_size, False),
        (data_full_root, args.full_size, True),
    ):
        _write_split(root, "train", args.train_per_class, img_size, full_frame, rng)
        _write_split(root, "val", args.val_per_class, img_size, full_frame, rng)
        _write_split(root, "test", args.test_per_class, img_size, full_frame, rng)

    total_per_dataset = 2 * (args.train_per_class + args.val_per_class + args.test_per_class)
    print(f"Generated dummy datasets under: {output_root}")
    print(f"  data/: {total_per_dataset} images")
    print(f"  data_full/: {total_per_dataset} images")


if __name__ == "__main__":
    main()
