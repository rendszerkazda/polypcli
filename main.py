#!/usr/bin/env python3
# PYTHON_ARGCOMPLETE_OK
import argparse
import json
import os
import random
import statistics
import time
from typing import List, Optional, Tuple
try:
    import argcomplete
except ImportError:
    argcomplete = None
import numpy as np


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
SAVED_MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")

MODEL_DEFAULT_IMG_SIZE = {
    "cnn": 512,
    "vit": 224,
}


def _resolve_img_size(args) -> int:
    """Return the effective image size: explicit --img_size wins, otherwise model-type default."""
    if args.img_size is not None:
        return args.img_size
    return MODEL_DEFAULT_IMG_SIZE[args.model_type]


def _collect_image_paths(image_path: str) -> List[str]:
    """Return one image path or all supported images under a directory."""
    supported_exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

    if os.path.isfile(image_path):
        return [image_path]

    if os.path.isdir(image_path):
        collected = []
        for root, _dirs, files in os.walk(image_path):
            for fname in sorted(files):
                if fname.lower().endswith(supported_exts):
                    collected.append(os.path.join(root, fname))
        if not collected:
            raise FileNotFoundError(f"No image files found in directory: {image_path}")
        return collected

    raise FileNotFoundError(f"Image path not found: {image_path}")


def _repeat_to_batch(items: List[str], batch_size: int) -> List[str]:
    """Repeat or trim items so the benchmark batch has the requested size."""
    if batch_size <= 0:
        raise ValueError("--benchmark_batch_size must be greater than zero.")

    if not items:
        raise ValueError("At least one image is required for benchmarking.")

    repeated = []
    idx = 0
    while len(repeated) < batch_size:
        repeated.append(items[idx % len(items)])
        idx += 1
    return repeated


def _tf_peak_gpu_memory_mb() -> Optional[float]:
    """Best-effort peak GPU memory for TensorFlow in MB."""
    import tensorflow as tf

    for gpu_index, _gpu in enumerate(tf.config.list_physical_devices("GPU")):
        try:
            info = tf.config.experimental.get_memory_info(f"GPU:{gpu_index}")
        except Exception:
            continue
        peak_bytes = int(info.get("peak", 0))
        if peak_bytes > 0:
            return peak_bytes / (1024.0 * 1024.0)
    return None


def _torch_peak_gpu_memory_mb(device) -> Optional[float]:
    """Best-effort peak GPU memory for PyTorch in MB."""
    import torch

    if device.type != "cuda":
        return None
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _latency_summary(latencies_ms: List[float]) -> dict:
    """Summarize timing samples."""
    return {
        "mean_ms": float(statistics.mean(latencies_ms)),
        "median_ms": float(statistics.median(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "min_ms": float(min(latencies_ms)),
        "max_ms": float(max(latencies_ms)),
    }


def _tf_benchmark_payload(model, batch):
    """Return a Keras-compatible benchmark payload for single-input models."""
    input_names = getattr(model, "input_names", None)
    if input_names and len(input_names) == 1:
        return {input_names[0]: batch}

    inputs = getattr(model, "inputs", None)
    if inputs and len(inputs) == 1:
        input_name = inputs[0].name.split(":", 1)[0]
        return {input_name: batch}

    return batch


def _benchmark_tf_forward(model, batch, warmup_runs: int, timed_runs: int) -> dict:
    """Benchmark a TensorFlow model on a preloaded batch."""
    import tensorflow as tf

    payload = _tf_benchmark_payload(model, batch)
    _ = model(payload, training=False).numpy()
    for _ in range(warmup_runs):
        _ = model(payload, training=False).numpy()

    latencies_ms = []
    for _ in range(timed_runs):
        start = time.perf_counter()
        _ = model(payload, training=False).numpy()
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    summary = _latency_summary(latencies_ms)
    summary.update(
        {
            "batch_size": int(batch.shape[0]),
            "batch_shape": [int(dim) for dim in batch.shape],
            "samples_per_second": float(batch.shape[0]) / (statistics.mean(latencies_ms) / 1000.0),
            "peak_gpu_memory_mb": _tf_peak_gpu_memory_mb(),
            "framework": "tensorflow-keras",
        }
    )
    if hasattr(model, "count_params"):
        summary["parameter_count"] = int(model.count_params())
    return summary


def _benchmark_torch_forward(model, batch, device, warmup_runs: int, timed_runs: int) -> dict:
    """Benchmark a PyTorch model on a preloaded batch."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    with torch.inference_mode():
        _ = model(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        for _ in range(warmup_runs):
            _ = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        latencies_ms = []
        for _ in range(timed_runs):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            _ = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

    summary = _latency_summary(latencies_ms)
    summary.update(
        {
            "batch_size": int(batch.shape[0]),
            "batch_shape": [int(dim) for dim in batch.shape],
            "samples_per_second": float(batch.shape[0]) / (statistics.mean(latencies_ms) / 1000.0),
            "peak_gpu_memory_mb": _torch_peak_gpu_memory_mb(device),
            "framework": "pytorch",
            "device": str(device),
        }
    )
    summary["parameter_count"] = int(sum(param.numel() for param in model.parameters()))
    return summary


def _load_cnn_benchmark_batch(image_paths: List[str], img_size: int, batch_size: int):
    import tensorflow as tf

    batch_paths = _repeat_to_batch(image_paths, batch_size)
    batch_images = []
    for img_path in batch_paths:
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=(img_size, img_size))
        arr = tf.keras.preprocessing.image.img_to_array(img)
        batch_images.append(arr)
    return np.stack(batch_images, axis=0)


def _load_vit_benchmark_batch(image_paths: List[str], img_size: int, batch_size: int):
    import torch
    from PIL import Image
    from torchvision import transforms
    from models.vit import get_vit_normalization

    batch_paths = _repeat_to_batch(image_paths, batch_size)
    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            get_vit_normalization(),
        ]
    )

    batch_tensors = []
    for img_path in batch_paths:
        image = Image.open(img_path).convert("RGB")
        batch_tensors.append(transform(image))
    return torch.stack(batch_tensors, dim=0)


def _verify_data_split(data_dir: str) -> None:
    """Run patient-ID overlap check on the data directory and print warnings."""
    from utils.split_data import verify_split

    warnings = verify_split(data_dir)
    if warnings:
        print("WARNING  Data-split integrity issues detected:")
        for w in warnings:
            print(f"  - {w}")
        print(
            "  Run `python main.py split ...` to regenerate a clean split "
            "(StratifiedGroupKFold by patient ID).\n"
        )
    else:
        print("Split OK – no patient-ID overlap between train/val/test.\n")


def _create_image_dataset(
    data_dir: str,
    subset: str,
    img_size: Tuple[int, int] = (512, 512),
    batch_size: int = 16,
    oversample: bool = False,
):
    """
    Simple image-only loader.
    Expects standard Keras directory structure, e.g.:

    data/
      train/
        class0/
        class1/
      val/
        class0/
        class1/
      test/
        class0/
        class1/
    """
    import tensorflow as tf

    subset_dir = os.path.join(data_dir, subset)
    if not os.path.isdir(subset_dir):
        raise FileNotFoundError(f"Data directory not found: {subset_dir}")

    if not oversample:
        ds = tf.keras.preprocessing.image_dataset_from_directory(
            subset_dir,
            image_size=img_size,
            batch_size=batch_size,
            label_mode="binary",
        ).prefetch(tf.data.AUTOTUNE)
        return ds

    # Random oversampling by duplicating minority class image paths to the
    # majority count, then building a tf.data pipeline from explicit tensors.
    class_to_paths = {}
    for class_name in sorted(os.listdir(subset_dir)):
        class_dir = os.path.join(subset_dir, class_name)
        if not (os.path.isdir(class_dir) and class_name.isdigit()):
            continue
        label = int(class_name)
        paths = []
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                paths.append(os.path.join(class_dir, fname))
        if paths:
            class_to_paths[label] = paths

    if not class_to_paths:
        raise FileNotFoundError(f"No class image files found under: {subset_dir}")

    counts = {k: len(v) for k, v in class_to_paths.items()}
    target_count = max(counts.values())
    rng = np.random.default_rng(42)

    all_paths = []
    all_labels = []
    for label, paths in class_to_paths.items():
        n = len(paths)
        if n < target_count:
            extra_idx = rng.choice(n, size=(target_count - n), replace=True)
            sampled = paths + [paths[i] for i in extra_idx]
        else:
            sampled = list(paths)
        all_paths.extend(sampled)
        all_labels.extend([label] * len(sampled))

    perm = rng.permutation(len(all_paths))
    all_paths = [all_paths[i] for i in perm]
    all_labels = [all_labels[i] for i in perm]

    def _decode(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, img_size)
        return img, tf.cast(label, tf.float32)

    ds = tf.data.Dataset.from_tensor_slices((all_paths, all_labels))
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    print(f"Oversampling enabled for '{subset}': original={counts}, target_per_class={target_count}")
    return ds


def _save_confusion_matrix_plot(cm, output_path, title="Confusion Matrix"):
    """Save a confusion-matrix heatmap to *output_path*."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=16)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Negative (0)", "Positive (1)"])
    ax.set_yticklabels(["Negative (0)", "Positive (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def _find_optimal_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    thresholds: np.ndarray = None,
    output_path: str = None,
) -> dict:
    """Sweep thresholds and return the one that maximises the F1-score.

    Returns a dict with:
      - ``best_threshold``
      - ``best_f1``
      - ``best_precision``, ``best_recall``
      - ``thresholds``, ``f1_scores``, ``precisions``, ``recalls`` (full curves)
    """
    from sklearn.metrics import f1_score, precision_score, recall_score

    if thresholds is None:
        thresholds = np.arange(0.01, 1.0, 0.01)

    f1_scores = []
    precisions = []
    recalls = []

    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1_scores.append(f1_score(labels, preds, average="macro", zero_division=0))
        precisions.append(precision_score(labels, preds, average="macro", zero_division=0))
        recalls.append(recall_score(labels, preds, average="macro", zero_division=0))

    f1_arr = np.array(f1_scores)
    best_idx = int(np.argmax(f1_arr))

    result = {
        "best_threshold": float(thresholds[best_idx]),
        "best_f1": float(f1_arr[best_idx]),
        "best_precision": float(precisions[best_idx]),
        "best_recall": float(recalls[best_idx]),
        "thresholds": thresholds,
        "f1_scores": f1_arr,
        "precisions": np.array(precisions),
        "recalls": np.array(recalls),
    }

    if output_path:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(thresholds, f1_arr, label="F1-score", linewidth=2)
        ax.plot(thresholds, precisions, label="Precision", linewidth=1, alpha=0.7)
        ax.plot(thresholds, recalls, label="Recall", linewidth=1, alpha=0.7)

        ax.axvline(
            thresholds[best_idx], color="red", linestyle="--", linewidth=1,
            label=f"Best threshold = {thresholds[best_idx]:.2f}  (F1 = {f1_arr[best_idx]:.4f})",
        )

        ax.set_xlabel("Threshold")
        ax.set_ylabel("Score")
        ax.set_title("F1 / Precision / Recall vs. Threshold")
        ax.legend(loc="best")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    return result


def _collect_sample_images(
    data_dir: str,
    subset: str = "test",
    num_samples: int = 5,
) -> List[Tuple[str, int]]:
    """
    Collect sample image paths from a split directory.

    Returns a list of ``(image_path, true_label)`` tuples, balanced across
    classes when possible.
    """
    subset_dir = os.path.join(data_dir, subset)
    per_class: dict = {}

    for class_label in sorted(os.listdir(subset_dir)):
        class_dir = os.path.join(subset_dir, class_label)
        if not os.path.isdir(class_dir):
            continue
        images = []
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                images.append(os.path.join(class_dir, fname))
        if images:
            per_class[int(class_label)] = images

    samples: List[Tuple[str, int]] = []
    per_class_n = max(1, num_samples // len(per_class)) if per_class else 0
    rng = random.Random(42)

    for label, paths in sorted(per_class.items()):
        chosen = rng.sample(paths, min(per_class_n, len(paths)))
        samples.extend((p, label) for p in chosen)

    rng.shuffle(samples)
    return samples[:num_samples]


# ── training benchmarks ──────────────────────────────────────────────────────

def _reset_tf_gpu_peak_memory() -> None:
    """Best-effort reset of TensorFlow GPU peak memory tracking."""
    import tensorflow as tf

    for gpu_index, _gpu in enumerate(tf.config.list_physical_devices("GPU")):
        try:
            tf.config.experimental.reset_memory_stats(f"GPU:{gpu_index}")
        except Exception:
            pass


def _build_training_benchmark(
    model_type: str,
    elapsed_s: float,
    peak_gpu_mb: Optional[float],
    epochs_completed: int,
    extra: Optional[dict] = None,
) -> dict:
    """Assemble a training benchmark dict."""
    from datetime import datetime

    benchmark = {
        "model_type": model_type,
        "total_training_time_s": round(elapsed_s, 2),
        "total_training_time_min": round(elapsed_s / 60.0, 2),
        "avg_epoch_time_s": round(elapsed_s / max(epochs_completed, 1), 2),
        "epochs_completed": epochs_completed,
        "peak_gpu_memory_mb": round(peak_gpu_mb, 2) if peak_gpu_mb is not None else None,
        "timestamp": datetime.now().isoformat(),
    }
    if extra:
        benchmark.update(extra)
    return benchmark


def _save_training_benchmark(benchmark: dict, out_dir: str) -> None:
    """Write training_benchmark.json into *out_dir* and print a summary."""
    path = os.path.join(out_dir, "training_benchmark.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2)

    print(f"\n{'=' * 60}")
    print("  Training Resource Benchmark")
    print(f"{'=' * 60}")
    print(f"  Total time       : {benchmark['total_training_time_s']:.1f}s "
          f"({benchmark['total_training_time_min']:.1f} min)")
    print(f"  Epochs completed : {benchmark['epochs_completed']}")
    print(f"  Avg epoch time   : {benchmark['avg_epoch_time_s']:.1f}s")
    if benchmark["peak_gpu_memory_mb"] is not None:
        print(f"  Peak GPU memory  : {benchmark['peak_gpu_memory_mb']:.1f} MB")
    else:
        print("  Peak GPU memory  : N/A (no GPU detected)")
    print(f"  Saved to         : {path}")
    print(f"{'=' * 60}\n")


# ── train ────────────────────────────────────────────────────────────────────

def _resolve_data_dir(args) -> str:
    """Return the effective data directory: explicit --data_dir wins, otherwise DATA_DIR."""
    if getattr(args, "data_dir", None):
        path = os.path.abspath(args.data_dir)
        if not os.path.isdir(path):
            raise FileNotFoundError(f"Data directory not found: {path}")
        return path
    return DATA_DIR


def train(args):
    img_size = _resolve_img_size(args)
    data_dir = _resolve_data_dir(args)
    print(f"Image size: {img_size}x{img_size} (model: {args.model_type})")
    print(f"Data directory: {data_dir}")

    _verify_data_split(data_dir)

    if args.model_type == "cnn":
        import tensorflow as tf
        from models import cnn as cnn_models

        for _gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(_gpu, True)
            except RuntimeError:
                pass

        img_size_tuple = (img_size, img_size)

        use_oversample = getattr(args, "oversample", False)

        train_ds = _create_image_dataset(
            data_dir,
            "train",
            img_size=img_size_tuple,
            batch_size=args.batch_size,
            oversample=use_oversample,
        )
        val_ds = _create_image_dataset(
            data_dir, "val", img_size=img_size_tuple, batch_size=args.batch_size
        )

        model = cnn_models.build_resnet50v2(
            input_shape=(img_size, img_size, 3),
            train_base=args.train_base,
            dropout_rate=getattr(args, "dropout_rate", 0.5),
        )
        cnn_models.compile_resnet(model, learning_rate=args.learning_rate)

        _reset_tf_gpu_peak_memory()
        train_start = time.perf_counter()

        history = cnn_models.train_resnet(
            model,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            patience=getattr(args, "patience", 8),
        )

        train_elapsed_s = time.perf_counter() - train_start
        peak_gpu_mb = _tf_peak_gpu_memory_mb()

        out_dir = cnn_models.save_resnet_model(
            model,
            history,
            base_dir=SAVED_MODELS_DIR,
            model_name=args.model_name,
        )

        benchmark = _build_training_benchmark(
            model_type="cnn",
            elapsed_s=train_elapsed_s,
            peak_gpu_mb=peak_gpu_mb,
            epochs_completed=len(history.history["loss"]),
            extra={
                "img_size": img_size,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "train_base": args.train_base,
                "oversample": use_oversample,
                "framework": "tensorflow-keras",
                "parameter_count": int(model.count_params()),
            },
        )
        _save_training_benchmark(benchmark, out_dir)
        print(f"Model saved to: {out_dir}")

    elif args.model_type == "vit":
        import torch
        from models import vit as vit_models

        vit_models.set_seed(42)

        num_classes = 2

        print(f"Backbone weights: {vit_models.VIT_WEIGHTS_LABEL}")

        train_loader, val_loader, _ = vit_models.create_dataloaders(
            data_dir,
            batch_size=args.batch_size,
            img_size=img_size,
            augment_train=True,
            oversample_train=getattr(args, "oversample", False),
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")

        model = vit_models.build_vit(
            num_classes=num_classes,
            pretrained=True,
            img_size=img_size,
            head_dropout=getattr(args, "head_dropout", 0.0),
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        train_start = time.perf_counter()

        result = vit_models.train_vit(
            model,
            train_loader,
            val_loader,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=getattr(args, "weight_decay", 0.01),
            device=device,
            patience=getattr(args, "patience", 7),
            min_lr=1e-6,
        )

        train_elapsed_s = time.perf_counter() - train_start
        peak_gpu_mb = _torch_peak_gpu_memory_mb(device)

        out_dir = vit_models.save_vit_model(
            model,
            result["history"],
            base_dir=SAVED_MODELS_DIR,
            model_name=args.model_name,
            head_dropout=getattr(args, "head_dropout", 0.0),
            img_size=img_size,
        )

        benchmark = _build_training_benchmark(
            model_type="vit",
            elapsed_s=train_elapsed_s,
            peak_gpu_mb=peak_gpu_mb,
            epochs_completed=len(result["history"]["train_loss"]),
            extra={
                "img_size": img_size,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": getattr(args, "weight_decay", 0.01),
                "pretrained_source": vit_models.VIT_WEIGHTS_LABEL,
                "head_dropout": getattr(args, "head_dropout", 0.0),
                "oversample": getattr(args, "oversample", False),
                "framework": "pytorch",
                "device": str(device),
                "parameter_count": int(sum(p.numel() for p in model.parameters())),
            },
        )
        _save_training_benchmark(benchmark, out_dir)
        print(f"Model saved to: {out_dir}")


# ── predict ──────────────────────────────────────────────────────────────────

def predict(args):
    img_size = _resolve_img_size(args)

    if not args.model_path:
        raise ValueError("--model_path is required for prediction.")
    if not args.image_path:
        raise ValueError("--image_path is required for prediction.")

    if getattr(args, "benchmark", False) and args.output_path:
        print("WARNING  --output_path is ignored while benchmarking; use --benchmark_output for JSON results.")

    if args.model_type == "cnn":
        import numpy as np
        import tensorflow as tf
        from models import cnn as cnn_models

        for _gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(_gpu, True)
            except RuntimeError:
                pass

        model = cnn_models.load_resnet_model(args.model_path)

        benchmark_mode = getattr(args, "benchmark", False)
        if not benchmark_mode and os.path.isdir(args.image_path):
            raise ValueError("--image_path must point to a single image unless --benchmark is enabled.")
        image_paths = _collect_image_paths(args.image_path)

        # GradCAM is produced whenever an output_path is given or --gradcam is set
        use_gradcam = args.gradcam or bool(args.output_path)
        if benchmark_mode:
            use_gradcam = False

        if benchmark_mode:
            benchmark_batch_size = getattr(args, "benchmark_batch_size", 1)
            benchmark_warmup = getattr(args, "benchmark_warmup", 10)
            benchmark_runs = getattr(args, "benchmark_runs", 30)

            batch = _load_cnn_benchmark_batch(image_paths, img_size, benchmark_batch_size)
            benchmark_payload = _tf_benchmark_payload(model, batch)
            prediction_probs = model(benchmark_payload, training=False).numpy().reshape(-1)
            prediction_prob = float(prediction_probs[0])
            prediction_label = int(prediction_prob >= args.threshold)

            print(f"Probability (positive class): {prediction_prob:.4f}")
            print(f"Binary label (threshold={args.threshold}): {prediction_label}")
            print(
                f"Benchmarking CNN with batch_size={benchmark_batch_size}, "
                f"warmup_runs={benchmark_warmup}, timed_runs={benchmark_runs}"
            )

            summary = _benchmark_tf_forward(model, batch, benchmark_warmup, benchmark_runs)
            summary.update(
                {
                    "model_type": "cnn",
                    "model_path": args.model_path,
                    "image_path": args.image_path,
                    "img_size": img_size,
                    "threshold": args.threshold,
                    "image_count": len(image_paths),
                    "benchmark_batch_size": benchmark_batch_size,
                    "benchmark_warmup": benchmark_warmup,
                    "benchmark_runs": benchmark_runs,
                    "prediction_prob": prediction_prob,
                    "prediction_label": prediction_label,
                }
            )

            if getattr(args, "benchmark_output", None):
                os.makedirs(os.path.dirname(args.benchmark_output) or ".", exist_ok=True)
                with open(args.benchmark_output, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                print(f"Benchmark summary saved to: {args.benchmark_output}")
            else:
                print(json.dumps(summary, indent=2))
            return

        elif use_gradcam:
            result = cnn_models.visualize_gradcam(
                model=model,
                img_path=args.image_path,
                output_path=args.output_path,
                img_size=(img_size, img_size),
                threshold=args.threshold,
            )
            print(f"Probability (positive class): {result['prediction_prob']:.4f}")
            print(f"Binary label (threshold={args.threshold}): {result['prediction_label']}")
            if args.output_path:
                print(f"Grad-CAM visualization saved to: {args.output_path}")
        else:
            img = tf.keras.preprocessing.image.load_img(image_paths[0], target_size=(img_size, img_size))
            arr = tf.keras.preprocessing.image.img_to_array(img)
            arr = np.expand_dims(arr, axis=0)

            preds = model.predict(arr)
            prob = float(preds.reshape(-1)[0])
            label = int(prob >= args.threshold)

            print(f"Probability (positive class): {prob:.4f}")
            print(f"Binary label (threshold={args.threshold}): {label}")

    elif args.model_type == "vit":
        import torch
        from models import vit as vit_models

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        num_classes = 2
        model = vit_models.load_vit_model(
            args.model_path, num_classes=num_classes, device=device
        )
        model_img_size = vit_models.get_model_img_size(model)
        if args.img_size is None and model_img_size != img_size:
            print(
                f"No --img_size provided. Using model image size inferred from weights: {model_img_size}"
            )
            img_size = model_img_size
        print(f"Backbone weights: {vit_models.VIT_WEIGHTS_LABEL}")

        benchmark_mode = getattr(args, "benchmark", False)
        if not benchmark_mode and os.path.isdir(args.image_path):
            raise ValueError("--image_path must point to a single image unless --benchmark is enabled.")
        image_paths = _collect_image_paths(args.image_path)

        use_attention = args.attention or bool(args.output_path)
        if benchmark_mode:
            use_attention = False

        if benchmark_mode:
            benchmark_batch_size = getattr(args, "benchmark_batch_size", 1)
            benchmark_warmup = getattr(args, "benchmark_warmup", 10)
            benchmark_runs = getattr(args, "benchmark_runs", 30)

            batch = _load_vit_benchmark_batch(image_paths, img_size, benchmark_batch_size).to(device)
            with torch.inference_mode():
                first_logits = model(batch[:1])
                first_probs = torch.softmax(first_logits, dim=1).cpu().numpy()[0]

            prediction_prob = float(first_probs[1])
            prediction_label = int(prediction_prob >= args.threshold)
            print(f"Probabilities: {first_probs}")
            print(f"Positive class probability: {prediction_prob:.4f}")
            print(f"Binary label (threshold={args.threshold}): {prediction_label}")

            print(
                f"Benchmarking ViT with batch_size={benchmark_batch_size}, "
                f"warmup_runs={benchmark_warmup}, timed_runs={benchmark_runs}"
            )

            summary = _benchmark_torch_forward(model, batch, device, benchmark_warmup, benchmark_runs)
            summary.update(
                {
                    "model_type": "vit",
                    "model_path": args.model_path,
                    "image_path": args.image_path,
                    "img_size": img_size,
                    "threshold": args.threshold,
                    "image_count": len(image_paths),
                    "benchmark_batch_size": benchmark_batch_size,
                    "benchmark_warmup": benchmark_warmup,
                    "benchmark_runs": benchmark_runs,
                    "prediction_label": prediction_label,
                    "prediction_prob": prediction_prob,
                    "pretrained_source": vit_models.VIT_WEIGHTS_LABEL,
                }
            )

            if getattr(args, "benchmark_output", None):
                os.makedirs(os.path.dirname(args.benchmark_output) or ".", exist_ok=True)
                with open(args.benchmark_output, "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                print(f"Benchmark summary saved to: {args.benchmark_output}")
            else:
                print(json.dumps(summary, indent=2))
            return

        if use_attention:
            result = vit_models.visualize_vit_attention(
                model=model,
                image_path=args.image_path,
                img_size=img_size,
                device=device,
                output_path=args.output_path,
                threshold=args.threshold,
            )
            print(f"Probabilities: {result['probs']}")
            print(f"Positive class probability: {result['pos_prob']:.4f}")
            print(
                f"Binary label (threshold={args.threshold}): "
                f"{result['prediction_label']}"
            )

            if args.output_path:
                print(f"Attention visualization saved to: {args.output_path}")
        else:
            result = vit_models.predict_with_vit(
                model,
                image_paths[0],
                img_size=img_size,
                device=device,
                threshold=args.threshold,
            )

            print(f"Probabilities: {result['probs']}")
            print(f"Positive class probability: {result['pos_prob']:.4f}")
            print(
                f"Binary label (threshold={args.threshold}): "
                f"{result['label']}"
            )


# ── evaluate ─────────────────────────────────────────────────────────────────

def evaluate(args):
    img_size = _resolve_img_size(args)
    data_dir = _resolve_data_dir(args)
    print(f"Image size: {img_size}x{img_size} (model: {args.model_type})")
    print(f"Data directory: {data_dir}")

    _verify_data_split(data_dir)

    is_multiclass = False
    effective_threshold = args.threshold
    threshold_source_split = None

    if args.model_type == "cnn":
        import tensorflow as tf
        from models import cnn as cnn_models

        for _gpu in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(_gpu, True)
            except RuntimeError:
                pass

        if not args.model_path:
            raise ValueError("--model_path is required for evaluation.")

        model = cnn_models.load_resnet_model(args.model_path)

        if args.find_threshold and not is_multiclass:
            val_ds = _create_image_dataset(
                data_dir, "val", img_size=(img_size, img_size), batch_size=args.batch_size
            )
            curve_path = None
            if args.output_path:
                ob, oe = os.path.splitext(args.output_path)
                curve_path = f"{ob}_threshold_curve{oe or '.png'}"

            val_result = cnn_models.evaluate_cnn(model, val_ds, threshold=args.threshold)
            opt = _find_optimal_threshold(
                val_result["all_labels"], val_result["all_probs"], output_path=curve_path,
            )
            effective_threshold = opt["best_threshold"]
            threshold_source_split = "validation"

            print(f"\n{'=' * 60}")
            print("  Optimal Threshold Search")
            print(f"{'=' * 60}")
            print("  Source split   : validation")
            print(f"  Best threshold : {opt['best_threshold']:.2f}")
            print(f"  F1-score       : {opt['best_f1']:.4f}")
            print(f"  Precision      : {opt['best_precision']:.4f}")
            print(f"  Recall         : {opt['best_recall']:.4f}")
            if curve_path:
                print(f"\n  Curve saved to : {curve_path}")
            print(f"{'=' * 60}")

        test_ds = _create_image_dataset(
            data_dir, "test", img_size=(img_size, img_size), batch_size=args.batch_size
        )
        result = cnn_models.evaluate_cnn(model, test_ds, threshold=effective_threshold)

    elif args.model_type == "vit":
        import torch
        from models import vit as vit_models

        if not args.model_path:
            raise ValueError("--model_path is required for evaluation.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}")

        num_classes = 2

        model = vit_models.load_vit_model(
            args.model_path, num_classes=num_classes, device=device
        )
        model_img_size = vit_models.get_model_img_size(model)
        if args.img_size is None and model_img_size != img_size:
            print(
                f"No --img_size provided. Using model image size inferred from weights: {model_img_size}"
            )
            img_size = model_img_size
        print(f"Backbone weights: {vit_models.VIT_WEIGHTS_LABEL}")

        _, val_loader, test_loader = vit_models.create_dataloaders(
            data_dir,
            batch_size=args.batch_size,
            img_size=img_size,
        )

        if test_loader is None:
            raise FileNotFoundError(
                f"No test data found at {os.path.join(data_dir, 'test')}. "
                "Run `python main.py split ...` first."
            )

        eval_fn = vit_models.evaluate_vit

        if args.find_threshold and not is_multiclass:
            curve_path = None
            if args.output_path:
                ob, oe = os.path.splitext(args.output_path)
                curve_path = f"{ob}_threshold_curve{oe or '.png'}"

            val_result = eval_fn(model, val_loader, device=device, threshold=args.threshold)
            opt = _find_optimal_threshold(
                val_result["all_labels"], val_result["all_probs"], output_path=curve_path,
            )
            effective_threshold = opt["best_threshold"]
            threshold_source_split = "validation"

            print(f"\n{'=' * 60}")
            print("  Optimal Threshold Search")
            print(f"{'=' * 60}")
            print("  Source split   : validation")
            print(f"  Best threshold : {opt['best_threshold']:.2f}")
            print(f"  F1-score       : {opt['best_f1']:.4f}")
            print(f"  Precision      : {opt['best_precision']:.4f}")
            print(f"  Recall         : {opt['best_recall']:.4f}")
            if curve_path:
                print(f"\n  Curve saved to : {curve_path}")
            print(f"{'=' * 60}")

        result = eval_fn(
            model, test_loader, device=device, threshold=effective_threshold
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # ── print results ────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(
        f"  Evaluation Results  ({args.model_type.upper()}, "
        f"threshold={effective_threshold:.2f}, balanced)"
    )
    if args.find_threshold and threshold_source_split:
        print(f"  Threshold source : {threshold_source_split}")
    print(f"{'=' * 60}")
    print(f"  Balanced Acc: {result['accuracy']:.2f}%")
    print(f"\n  Confusion Matrix:")
    cm = result["confusion_matrix"]
    print(f"                 Pred 0    Pred 1")
    print(f"    Actual 0     {cm[0, 0]:>5d}     {cm[0, 1]:>5d}")
    print(f"    Actual 1     {cm[1, 0]:>5d}     {cm[1, 1]:>5d}")
    print(f"\n  Classification Report:")
    for line in result["classification_report_str"].splitlines():
        print(f"    {line}")
    print(f"{'=' * 60}\n")

    # ── save classification report text (always) ───────────────────────────
    if args.output_path:
        out_base, _ = os.path.splitext(args.output_path)
        report_txt_path = f"{out_base}_classification_report.txt"
    else:
        mp = os.path.abspath(args.model_path)
        if os.path.isdir(mp):
            report_txt_path = os.path.join(
                mp, f"{args.model_type}_classification_report.txt"
            )
        else:
            report_txt_path = os.path.join(
                os.path.dirname(mp),
                f"{args.model_type}_classification_report.txt",
            )

    report_dir = os.path.dirname(report_txt_path) or "."
    os.makedirs(report_dir, exist_ok=True)
    with open(report_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Model type: {args.model_type}\n")
        f.write(f"Image size: {img_size}\n")
        f.write(f"Data directory: {data_dir}\n")
        f.write(f"Threshold: {effective_threshold:.4f}\n")
        f.write(f"Balanced accuracy: {result['accuracy']:.2f}%\n\n")
        f.write("Confusion matrix:\n")
        f.write(np.array2string(cm))
        f.write("\n\nClassification report:\n")
        f.write(result["classification_report_str"])
        f.write("\n")
    print(f"Classification report saved to: {report_txt_path}")

    # ── save outputs ─────────────────────────────────────────────────────
    if args.output_path:
        out_base, out_ext = os.path.splitext(args.output_path)
        if not out_ext:
            out_ext = ".png"

        out_dir = os.path.dirname(args.output_path) or "."
        os.makedirs(out_dir, exist_ok=True)

        # 1) Confusion matrix
        cm_path = f"{out_base}_confusion_matrix{out_ext}"
        _save_confusion_matrix_plot(
            cm,
            cm_path,
            title=f"{args.model_type.upper()} – Confusion Matrix (threshold={effective_threshold:.2f})",
        )
        print(f"Confusion matrix saved to: {cm_path}")

        # 2) Sample visualizations (GradCAM / Attention)
        num_samples = args.num_viz_samples
        if num_samples > 0:
            samples = _collect_sample_images(data_dir, "test", num_samples)
            if not samples:
                print("No test images found for sample visualizations.")
            else:
                print(f"Generating {len(samples)} sample visualizations ...")
                for i, (img_path, true_label) in enumerate(samples):
                    viz_path = f"{out_base}_sample_{i}{out_ext}"

                    if args.model_type == "cnn":
                        viz_result = cnn_models.visualize_gradcam(
                            model=model,
                            img_path=img_path,
                            output_path=viz_path,
                            img_size=(img_size, img_size),
                            threshold=effective_threshold,
                            true_label=true_label,
                        )
                        pred_label = viz_result["prediction_label"]
                        pred_prob = viz_result["prediction_prob"]
                    elif args.model_type == "vit":
                        viz_result = vit_models.visualize_vit_attention(
                            model=model,
                            image_path=img_path,
                            img_size=img_size,
                            device=device,
                            output_path=viz_path,
                            threshold=effective_threshold,
                            true_label=true_label,
                        )
                        pred_label = viz_result["prediction_label"]
                        pred_prob = viz_result["pos_prob"]

                    fname = os.path.basename(img_path)
                    print(
                        f"  [{i}] {fname}  "
                        f"true={true_label}  pred={pred_label}  prob={pred_prob:.4f}"
                        f"  → {viz_path}"
                    )


# ── cross-validate ───────────────────────────────────────────────────────────

def crossval(args):
    img_size = _resolve_img_size(args)
    data_dir = _resolve_data_dir(args)
    print(f"Image size: {img_size}x{img_size}")
    print(f"Data directory: {data_dir}")

    if args.model_type == "vit":
        import torch
        from models import vit as vit_models

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        import os as _os
        _cpu = _os.cpu_count() or 4
        _nw = max(1, min(_cpu - 1, 16))  # leave one core for main process, cap 16
        vit_models.cross_validate_vit(
            data_dir=data_dir,
            n_folds=args.n_folds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=img_size,
            learning_rate=args.learning_rate,
            weight_decay=getattr(args, "weight_decay", 0.01),
            patience=args.patience,
            num_workers=_nw,
            device=device,
            output_dir=args.output_path,
            head_dropout=getattr(args, "head_dropout", 0.0),
            min_lr=1e-6,
            oversample_train=getattr(args, "oversample", False),
        )
    elif args.model_type == "cnn":
        from models import cnn as cnn_models
        
        cnn_models.cross_validate_cnn(
            data_dir=data_dir,
            n_folds=args.n_folds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            img_size=img_size,
            learning_rate=args.learning_rate,
            train_base=getattr(args, "train_base", False),
            patience=getattr(args, "patience", 8),
            output_dir=args.output_path,
            oversample_train=getattr(args, "oversample", False),
            dropout_rate=getattr(args, "dropout_rate", 0.5),
        )
    else:
        raise ValueError(f"Unknown model_type: {args.model_type}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        prog="PolpyCLI",
        description="Unified place to train and test the models for my thesis",
    )
    subparsers = parser.add_subparsers(dest="mode", help="Select operation mode")

    # ── Train ────────────────────────────────────────────────────────────
    train_mode = subparsers.add_parser("train", help="Train a new model")
    train_mode.add_argument(
        "--model_type", type=str, choices=["cnn", "vit"], required=True
    )
    train_mode.add_argument("--epochs", type=int, default=50)
    train_mode.add_argument("--batch_size", type=int, default=16)
    train_mode.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Input image size (default: 512 for CNN, 224 for ViT)",
    )
    train_mode.add_argument("--learning_rate", type=float, default=1e-4)
    train_mode.add_argument(
        "--train_base",
        action="store_true",
        help="If set, the ResNet50V2 backbone will also be trained.",
    )
    train_mode.add_argument(
        "--model_name",
        type=str,
        default=None,
        help="Name for the saved model (optional).",
    )
    train_mode.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help=(
            "Path to the split data directory containing train/val/test subfolders. "
            "Default: data/ (cropped images). Use e.g. data_full/ for full images."
        ),
    )
    train_mode.add_argument("--weight_decay", type=float, default=0.01)
    train_mode.add_argument("--patience", type=int, default=7)
    train_mode.add_argument(
        "--head_dropout",
        type=float,
        default=0.0,
        help="Dropout before ViT classification head (e.g. 0.2 to reduce overfitting).",
    )
    train_mode.add_argument(
        "--dropout_rate",
        type=float,
        default=0.5,
        help="Dropout rate before CNN dense head (default: 0.5). CNN only.",
    )
    train_mode.add_argument(
        "--oversample",
        action="store_true",
        help="Enable random oversampling on the training subset (minority classes).",
    )

    # ── Predict ──────────────────────────────────────────────────────────
    predict_mode = subparsers.add_parser(
        "predict", help="Use a trained model for prediction"
    )
    predict_mode.add_argument(
        "--model_type", type=str, choices=["cnn", "vit"], required=True
    )
    predict_mode.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to saved model directory or .keras/.pth file.",
    )
    predict_mode.add_argument(
        "--image_path",
        type=str,
        required=True,
        help="Path to a single image for prediction, or a directory when benchmarking.",
    )
    predict_mode.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Input image size (default: 512 for CNN, 224 for ViT)",
    )
    predict_mode.add_argument("--threshold", type=float, default=0.5)
    predict_mode.add_argument(
        "--gradcam",
        action="store_true",
        help="Force Grad-CAM visualization even without --output_path (CNN).",
    )
    predict_mode.add_argument(
        "--attention",
        action="store_true",
        help="Force attention-map visualization even without --output_path (ViT).",
    )
    predict_mode.add_argument(
        "--output_path",
        type=str,
        default=None,
        help=(
            "Output path for the visualization image.  "
            "Automatically enables Grad-CAM (CNN) or attention map (ViT)."
        ),
    )
    predict_mode.add_argument(
        "--benchmark",
        action="store_true",
        help="Run an inference benchmark instead of a one-off prediction.",
    )
    predict_mode.add_argument(
        "--benchmark_runs",
        type=int,
        default=30,
        help="Timed forward passes for benchmark mode.",
    )
    predict_mode.add_argument(
        "--benchmark_warmup",
        type=int,
        default=10,
        help="Warmup forward passes excluded from benchmark timing.",
    )
    predict_mode.add_argument(
        "--benchmark_batch_size",
        type=int,
        default=1,
        help="Batch size for benchmark mode. Single images are repeated to fill the batch.",
    )
    predict_mode.add_argument(
        "--benchmark_output",
        type=str,
        default=None,
        help="Optional JSON file for benchmark results.",
    )

    # ── Evaluate ─────────────────────────────────────────────────────────
    evaluate_mode = subparsers.add_parser(
        "evaluate",
        help="Evaluate a trained model on the test set (confusion matrix, classification report, sample visualizations)",
    )
    evaluate_mode.add_argument(
        "--model_type", type=str, choices=["cnn", "vit"], required=True
    )
    evaluate_mode.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to saved model directory or .keras/.pth file.",
    )
    evaluate_mode.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Input image size (default: 512 for CNN, 224 for ViT)",
    )
    evaluate_mode.add_argument("--batch_size", type=int, default=16)
    evaluate_mode.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help=(
            "Path to the split data directory containing train/val/test subfolders. "
            "Default: data/ (cropped images). Use e.g. data_full/ for full images."
        ),
    )
    evaluate_mode.add_argument("--threshold", type=float, default=0.5)
    evaluate_mode.add_argument(
        "--find_threshold",
        action="store_true",
        help=(
            "Automatically search for the threshold that maximises the F1-score. "
            "When set, --threshold is used only as a fallback for the initial report."
        ),
    )
    evaluate_mode.add_argument(
        "--output_path",
        type=str,
        default=None,
        help=(
            "Base path for saved outputs.  "
            "Generates <base>_confusion_matrix.png and <base>_sample_N.png files."
        ),
    )
    evaluate_mode.add_argument(
        "--num_viz_samples",
        type=int,
        default=5,
        help="Number of sample Grad-CAM / attention visualizations to save (default: 5, 0 to disable).",
    )

    # ── Cross-validate ──────────────────────────────────────────────────
    crossval_mode = subparsers.add_parser(
        "crossval",
        help="Run K-fold cross-validation for a ViT model (stratified by patient ID)",
    )
    crossval_mode.add_argument(
        "--model_type",
        type=str,
        choices=["cnn", "vit"],
        default="vit",
        help="Model type (CNN or ViT).",
    )
    crossval_mode.add_argument(
        "--n_folds", type=int, default=5, help="Number of CV folds (default: 5)"
    )
    crossval_mode.add_argument("--epochs", type=int, default=50)
    crossval_mode.add_argument("--batch_size", type=int, default=16)
    crossval_mode.add_argument(
        "--img_size",
        type=int,
        default=None,
        help="Input image size (default: 224 for ViT)",
    )
    crossval_mode.add_argument("--learning_rate", type=float, default=1e-4)
    crossval_mode.add_argument(
        "--train_base",
        action="store_true",
        help="If set, the ResNet50V2 backbone will also be trained (only for CNN).",
    )
    crossval_mode.add_argument("--weight_decay", type=float, default=0.01)
    crossval_mode.add_argument(
        "--patience", type=int, default=7, help="Early-stopping patience (default: 7)"
    )
    crossval_mode.add_argument("--head_dropout", type=float, default=0.0)
    crossval_mode.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help=(
            "Path to the split data directory containing train/val/test subfolders. "
            "All images are pooled together for cross-validation."
        ),
    )
    crossval_mode.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Output directory for per-fold confusion matrices, summary plot, and JSON.",
    )
    crossval_mode.add_argument(
        "--oversample",
        action="store_true",
        help="Enable random oversampling on each training fold (minority classes).",
    )

    # Split
    split_mode = subparsers.add_parser(
        "split", help="Create stratified train/val/test split into folder structure"
    )
    split_mode.add_argument(
        "--csv_path", type=str, required=True, help="Path to labels.csv"
    )
    split_mode.add_argument(
        "--image_subdir",
        type=str,
        default="manual",
        help="Image subdirectory (e.g. 'manual', 'segmented', 'full')",
    )
    split_mode.add_argument(
        "--output_dir", type=str, default=None, help="Output directory (default: data/)"
    )
    split_mode.add_argument(
        "--img_size",
        type=int,
        default=512,
        help="Storage resolution for saved images (default: 512, models resize on-the-fly)",
    )
    split_mode.add_argument("--train_size", type=float, default=0.7)
    split_mode.add_argument("--val_size", type=float, default=0.15)
    split_mode.add_argument("--test_size", type=float, default=0.15)
    split_mode.add_argument("--random_state", type=int, default=42)
    split_mode.add_argument("--n_splits", type=int, default=100)
    split_mode.add_argument(
        "--reader",
        type=str,
        default="cut_zoom",
        choices=["cut_zoom", "cut", "full"],
        help="Which reader function to use",
    )

    if argcomplete is not None:
        argcomplete.autocomplete(parser)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    elif args.mode == "predict":
        predict(args)
    elif args.mode == "evaluate":
        evaluate(args)
    elif args.mode == "crossval":
        crossval(args)
    elif args.mode == "split":
        from utils.split_data import run_split

        run_split(
            csv_path=args.csv_path,
            image_subdir=args.image_subdir,
            output_dir=args.output_dir if args.output_dir else DATA_DIR,
            img_size=args.img_size,
            train_size=args.train_size,
            val_size=args.val_size,
            test_size=args.test_size,
            random_state=args.random_state,
            n_splits=args.n_splits,
            reader=args.reader,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
