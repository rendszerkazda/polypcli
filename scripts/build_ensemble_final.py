#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def plot_cm(cm: np.ndarray, save_path: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Neg (0)", "Pos (1)"])
    ax.set_yticklabels(["Neg (0)", "Pos (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


def main() -> None:
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser = argparse.ArgumentParser(description="OOF ensemble (fixed weights + threshold) for thesis final")
    parser.add_argument("--cnn_csv", type=str, required=True, help="CNN cv_image_predictions.csv")
    parser.add_argument("--vit_csv", type=str, required=True, help="ViT cv_image_predictions.csv")
    parser.add_argument("--out_dir", type=str, required=True, help="Kimeneti könyvtár")
    parser.add_argument("--cnn_weight", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    cnn_w = float(args.cnn_weight)
    vit_w = 1.0 - cnn_w
    thr = float(args.threshold)

    cnn_path = args.cnn_csv if os.path.isabs(args.cnn_csv) else os.path.join(project_root, args.cnn_csv)
    vit_path = args.vit_csv if os.path.isabs(args.vit_csv) else os.path.join(project_root, args.vit_csv)
    out_dir = args.out_dir if os.path.isabs(args.out_dir) else os.path.join(project_root, args.out_dir)

    if not os.path.isfile(cnn_path) or not os.path.isfile(vit_path):
        raise SystemExit(f"Hiányzó CSV: cnn={cnn_path!r} vit={vit_path!r}")

    df_c = pd.read_csv(cnn_path)
    df_v = pd.read_csv(vit_path)
    df_c = df_c.sort_values("filename").reset_index(drop=True)
    df_v = df_v.sort_values("filename").reset_index(drop=True)
    if not df_c["filename"].equals(df_v["filename"]):
        raise SystemExit("A filename oszlopok nem egyeznek a két CSV-ben.")
    if not (df_c["true_label"].values == df_v["true_label"].values).all():
        raise SystemExit("A true_label nem egyezik soronként.")

    labels = df_c["true_label"].values
    cnn_p = df_c["prob_1"].values.astype(np.float64)
    vit_p = df_v["prob_1"].values.astype(np.float64)
    ens_p = cnn_w * cnn_p + vit_w * vit_p
    preds = (ens_p >= thr).astype(int)

    bacc = balanced_accuracy_score(labels, preds) * 100.0
    f1m = f1_score(labels, preds, average="macro", zero_division=0)
    f1w = f1_score(labels, preds, average="weighted", zero_division=0)
    cm = confusion_matrix(labels, preds)

    os.makedirs(out_dir, exist_ok=True)

    out_csv = os.path.join(out_dir, "cv_image_predictions.csv")
    out_df = pd.DataFrame(
        {
            "fold": df_c["fold"].values,
            "cnn_image_path": df_c["image_path"].values,
            "vit_image_path": df_v["image_path"].values,
            "filename": df_c["filename"].values,
            "true_label": labels,
            "cnn_prob_1": cnn_p,
            "vit_prob_1": vit_p,
            "ensemble_prob": ens_p,
            "pred_label": preds,
        }
    )
    out_df.to_csv(out_csv, index=False)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cnn_csv": os.path.relpath(cnn_path, project_root),
        "vit_csv": os.path.relpath(vit_path, project_root),
        "cnn_weight": cnn_w,
        "vit_weight": vit_w,
        "decision_threshold": thr,
        "n_images": int(len(labels)),
        "balanced_accuracy_pct": round(float(bacc), 4),
        "f1_macro": round(float(f1m), 6),
        "f1_weighted": round(float(f1w), 6),
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(out_dir, "ensemble_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    report_path = os.path.join(out_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(classification_report(labels, preds, digits=4))

    plot_cm(
        cm,
        os.path.join(out_dir, "ensemble_oof_cm.png"),
        title=f"Ensemble OOF (w_cnn={cnn_w}, t={thr})\nBAcc: {bacc:.2f}%",
    )

    print("ensemble_final →", out_dir)
    print(f"  Balanced accuracy: {bacc:.2f}%")
    print(f"  F1 macro: {f1m:.4f}")
    print(f"  Confusion matrix:\n{cm}")
    print(f"  CSV: {out_csv}")


if __name__ == "__main__":
    main()
