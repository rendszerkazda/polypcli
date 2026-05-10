import os
import sys
import shutil
import argparse

import numpy as np
import pandas as pd
import cv2
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.imagereader import read_images, read_cut, read_cut_with_zoom

# Binary task: JNET_1 (benign) vs everything else (JNET_2A/2B/3, malignant).
BINARY_LABEL_MAP = {
    "JNET_1": 0,
}

def split_dataframe_by_id_stratified(
    df,
    target_column,
    train_size=0.7,
    val_size=0.15,
    test_size=0.15,
    random_state=42,
    n_splits=100,
):
    """
    Stratified group k-fold split: class distribution is preserved,
    and all images from the same patient (ID) go into the same split.
    """
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must sum to 1.0")

    df_copy = df.copy()
    df_copy["split"] = -1

    train_fold_end = int(n_splits * train_size)
    val_fold_end = train_fold_end + int(n_splits * val_size)

    sgkf = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )

    y = df_copy[target_column].values
    groups = df_copy["ID"].values

    for fold_idx, (_, test_indices) in enumerate(sgkf.split(df_copy, y, groups)):
        if fold_idx < train_fold_end:
            df_copy.loc[test_indices, "split"] = 0  # Train
        elif fold_idx < val_fold_end:
            df_copy.loc[test_indices, "split"] = 1  # Val
        else:
            df_copy.loc[test_indices, "split"] = 2  # Test

    train_df = (
        df_copy[df_copy["split"] == 0].drop("split", axis=1).reset_index(drop=True)
    )
    val_df = (
        df_copy[df_copy["split"] == 1].drop("split", axis=1).reset_index(drop=True)
    )
    test_df = (
        df_copy[df_copy["split"] == 2].drop("split", axis=1).reset_index(drop=True)
    )

    return train_df, val_df, test_df


def save_split_to_folders(
    df,
    subset_name,
    output_dir,
    label_column="BINARY_CLASS",
    img_column="IMAGE",
    id_column="ID",
):
    """
    Save images from a DataFrame into a folder structure.
    """
    for label in sorted(df[label_column].unique()):
        label_dir = os.path.join(output_dir, subset_name, str(int(label)))
        os.makedirs(label_dir, exist_ok=True)

    saved_count = 0
    for idx, row in df.iterrows():
        label = int(row[label_column])
        image_id = row[id_column]
        img_array = row[img_column]

        filename = f"{image_id}_{idx}.png"
        filepath = os.path.join(output_dir, subset_name, str(label), filename)

        if isinstance(img_array, np.ndarray):
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(filepath, img_bgr)
            saved_count += 1

    return saved_count


def run_split(
    csv_path,
    image_subdir="manual",
    output_dir="data",
    img_size=512,
    train_size=0.7,
    val_size=0.15,
    test_size=0.15,
    random_state=42,
    n_splits=100,
    reader="cut_zoom",
):
    """
    Full pipeline: read images -> binary labels -> stratified split
    -> folder structure.

    Args:
        csv_path: Path to labels.csv
        image_subdir: Image subdirectory (e.g. 'manual', 'segmented', 'full')
        output_dir: Output directory (e.g. 'data/')
        img_size: Image size (for read_cut_with_zoom)
        train_size: Train ratio
        val_size: Validation ratio
        test_size: Test ratio
        random_state: Random seed
        n_splits: StratifiedGroupKFold n_splits parameter
        reader: Which reader function to use ('cut_zoom', 'cut', 'full')
    """
    print(f"Reading images: {csv_path} (reader={reader}, subdir={image_subdir})")

    if reader == "cut_zoom":
        df = read_cut_with_zoom(csv_path, SIZE=img_size, debug=False, subdir=image_subdir)
    elif reader == "cut":
        df = read_cut(csv_path, subdir=image_subdir)
    elif reader == "full":
        image_dir = os.path.join(os.path.dirname(csv_path), image_subdir)
        df = read_images(csv_path, image_dir=image_dir)

    if df.empty:
        print("Error: No data after reading images!")
        return

    print(f"Total images read: {len(df)}")
    print(f"Unique patient IDs: {len(df['ID'].unique())}")

    # ------------------------------------------------------------------
    # Label creation
    # ------------------------------------------------------------------
    # Binary class: JNET_1 -> 0 (benign), everything else -> 1 (neoplastic)
    df["BINARY_CLASS"] = df["CLASS"].apply(
        lambda x: BINARY_LABEL_MAP.get(x, 1)
    )
    label_col = "BINARY_CLASS"
    print(f"\nTask: binary (JNET_1 vs JNET_2A/2B/3)")

    print(f"\nClass distribution (column={label_col}):")
    for label in sorted(df[label_col].unique()):
        count = (df[label_col] == label).sum()
        print(f"  Class {int(label)}: {count}")

    print(f"\nRunning stratified split ({train_size}/{val_size}/{test_size})...")
    train_df, val_df, test_df = split_dataframe_by_id_stratified(
        df,
        target_column=label_col,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
        n_splits=n_splits,
    )

    print(f"\nSplit results:")
    print(f"  Train: {len(train_df)} images ({len(train_df['ID'].unique())} patients)")
    print(f"  Val:   {len(val_df)} images ({len(val_df['ID'].unique())} patients)")
    print(f"  Test:  {len(test_df)} images ({len(test_df['ID'].unique())} patients)")
    for name, subset in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"    {name} class counts:")
        for label in sorted(subset[label_col].unique()):
            count = (subset[label_col] == label).sum()
            print(f"      Class {int(label)}: {count}")

    # Check for patient overlap between splits
    ids_train = set(train_df["ID"].unique())
    ids_val = set(val_df["ID"].unique())
    ids_test = set(test_df["ID"].unique())

    overlap_tv = ids_train & ids_val
    overlap_tt = ids_train & ids_test
    overlap_vt = ids_val & ids_test

    if overlap_tv or overlap_tt or overlap_vt:
        print(f"\n  WARNING: Patient overlap detected!")
        if overlap_tv:
            print(f"    Train-Val: {len(overlap_tv)} patients")
        if overlap_tt:
            print(f"    Train-Test: {len(overlap_tt)} patients")
        if overlap_vt:
            print(f"    Val-Test: {len(overlap_vt)} patients")
    else:
        print(f"\n  No patient overlap between splits")

    # Remove existing output directories, then create new ones
    if os.path.exists(output_dir):
        print(f"\nRemoving existing {output_dir}/ directories...")
        for subset in ["train", "val", "test"]:
            subset_dir = os.path.join(output_dir, subset)
            if os.path.exists(subset_dir):
                shutil.rmtree(subset_dir)

    print(f"\nSaving images to {output_dir}/...")

    n_train = save_split_to_folders(train_df, "train", output_dir, label_column=label_col)
    n_val = save_split_to_folders(val_df, "val", output_dir, label_column=label_col)
    n_test = save_split_to_folders(test_df, "test", output_dir, label_column=label_col)

    print(f"\nDone! Saved images:")
    print(f"  {output_dir}/train/* : {n_train} images total")
    print(f"  {output_dir}/val/*   : {n_val} images total")
    print(f"  {output_dir}/test/*  : {n_test} images total")

    print(f"\nFolder structure:")
    for subset in ["train", "val", "test"]:
        subset_dir = os.path.join(output_dir, subset)
        if not os.path.isdir(subset_dir):
            continue
        for label in sorted(os.listdir(subset_dir)):
            label_dir = os.path.join(subset_dir, label)
            if os.path.isdir(label_dir):
                count = len(os.listdir(label_dir))
                print(f"  {label_dir}: {count} files")

    return train_df, val_df, test_df


def verify_split(data_dir):
    """
    Verify that patient IDs don't overlap between train/val/test splits.

    Parses patient IDs from filenames (expected format: ``<ID>_<idx>.png``)
    and checks every pair of splits for overlap.

    Returns:
        List of warning strings.  Empty list means the split is clean.
    """
    split_ids = {}
    for subset in ["train", "val", "test"]:
        subset_dir = os.path.join(data_dir, subset)
        if not os.path.isdir(subset_dir):
            continue
        ids = set()
        for class_label in os.listdir(subset_dir):
            class_dir = os.path.join(subset_dir, class_label)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    patient_id = fname.rsplit("_", 1)[0]
                    ids.add(patient_id)
        split_ids[subset] = ids

    warnings = []
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        if s1 in split_ids and s2 in split_ids:
            overlap = split_ids[s1] & split_ids[s2]
            if overlap:
                sample = ", ".join(sorted(overlap)[:5])
                suffix = "..." if len(overlap) > 5 else ""
                warnings.append(
                    f"Patient ID overlap between {s1} and {s2}: "
                    f"{len(overlap)} patients ({sample}{suffix})"
                )

    return warnings


def main():
    parser = argparse.ArgumentParser(
        description="Stratified train/val/test split for the polyp dataset"
    )
    parser.add_argument(
        "--csv_path",
        type=str,
        required=True,
        help="Path to labels.csv",
    )
    parser.add_argument(
        "--image_subdir",
        type=str,
        default="manual",
        help="Image subdirectory (e.g. 'manual', 'segmented', 'full')",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data",
        help="Output directory (default: data/)",
    )
    parser.add_argument("--img_size", type=int, default=512, help="Image size")
    parser.add_argument("--train_size", type=float, default=0.7)
    parser.add_argument("--val_size", type=float, default=0.15)
    parser.add_argument("--test_size", type=float, default=0.15)
    parser.add_argument("--random_state", type=int, default=42, help="Random seed")
    parser.add_argument("--n_splits", type=int, default=100, help="StratifiedGroupKFold n_splits")
    parser.add_argument(
        "--reader",
        type=str,
        default="cut_zoom",
        choices=["cut_zoom", "cut", "full"],
        help="Which reader function to use",
    )
    args = parser.parse_args()

    run_split(
        csv_path=args.csv_path,
        image_subdir=args.image_subdir,
        output_dir=args.output_dir,
        img_size=args.img_size,
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        random_state=args.random_state,
        n_splits=args.n_splits,
        reader=args.reader,
    )


if __name__ == "__main__":
    main()
