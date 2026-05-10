import json
import os
from datetime import datetime
from typing import Dict, Tuple, Optional, List

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, losses, metrics
from tensorflow.keras.applications import ResNet50V2
from tensorflow.keras.applications.resnet_v2 import preprocess_input
import cv2


DEFAULT_INPUT_SHAPE: Tuple[int, int, int] = (512, 512, 3)


try:
    _register = tf.keras.saving.register_keras_serializable
except AttributeError:
    import keras.saving
    _register = keras.saving.register_keras_serializable


@_register(package="PolpyCLI")
class ResNetPreprocessLayer(layers.Layer):
    """Wraps ``resnet_v2.preprocess_input`` as a proper Keras layer so it
    serializes / deserializes without issues (unlike a raw ``Lambda``)."""

    def call(self, inputs):
        return preprocess_input(inputs)


def build_resnet50v2(
    input_shape: Tuple[int, int, int] = DEFAULT_INPUT_SHAPE,
    train_base: bool = False,
    augment: bool = True,
    dropout_rate: float = 0.5,
) -> tf.keras.Model:
    """
    Build ResNet50V2 binary classifier.

    - On-the-fly Data Augmentation layers (active only during training)
    - ImageNet pre-trained ResNet50V2 backbone
    - Global average pooling
    - Dense layer + sigmoid binary output
    """

    inputs = layers.Input(shape=input_shape, name="image")
    
    x = inputs
    if augment:
        # Data Augmentation Block (Runs on GPU, active only during training)
        x = layers.RandomFlip("horizontal_and_vertical", name="aug_flip")(x)
        # factor=0.5 covers the full 360 degrees rotation range (-180 to 180)
        x = layers.RandomRotation(factor=0.5, fill_mode="constant", fill_value=255.0, name="aug_rot")(x)
        x = layers.RandomTranslation(height_factor=0.02, width_factor=0.02, fill_mode="constant", fill_value=255.0, name="aug_trans")(x)
        x = layers.RandomBrightness(factor=0.2, value_range=(0.0, 255.0), name="aug_bright")(x)
        x = layers.RandomContrast(factor=0.2, name="aug_contrast")(x)

    x = ResNetPreprocessLayer(name="preprocess_input")(x)

    base = ResNet50V2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling="avg",
    )
    base.trainable = train_base

    features = base(x)
    x = layers.Dense(256, activation="relu", name="dense_256")(features)
    x = layers.Dropout(dropout_rate, name="dropout")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="resnet50v2_polyp_classifier")
    return model


def compile_resnet(
    model: tf.keras.Model,
    learning_rate: float = 1e-4,
) -> None:
    """
    Compile the model for binary classification.
    """
    loss = losses.BinaryCrossentropy()
    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=[
            metrics.BinaryAccuracy(name="accuracy"),
            metrics.AUC(name="auc"),
            metrics.Precision(name="precision"),
            metrics.Recall(name="recall"),
        ],
    )


def train_resnet(
    model: tf.keras.Model,
    train_ds,
    val_ds=None,
    epochs: int = 50,
    patience: int = 7,
) -> tf.keras.callbacks.History:
    """
    Simple Keras fit loop with early stopping and LR reduction on plateau.
    """
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            patience=patience,
            mode="max",
            restore_best_weights=True,
        ),
    ]
    callbacks.append(
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        )
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )
    return history


def save_resnet_model(
    model: tf.keras.Model,
    history: tf.keras.callbacks.History,
    base_dir: str,
    model_name: Optional[str] = None,
) -> str:
    """
    Save model and history to `saved_models/`.

    Returns the absolute path of the created model directory.
    """
    os.makedirs(base_dir, exist_ok=True)

    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"resnet50v2_polyp_{timestamp}"

    out_dir = os.path.join(base_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)

    # Full model (Keras native format)
    model_path = os.path.join(out_dir, f"{model_name}.keras")
    model.save(model_path)

    # History saved as JSON
    history_path = os.path.join(out_dir, f"{model_name}_history.json")
    history_data = {k: [float(x) for x in v] for k, v in history.history.items()}
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_data, f, indent=2)

    # Metadata
    meta = {
        "model_name": model_name,
        "framework": "tensorflow-keras",
        "backbone": "ResNet50V2",
        "created_at": datetime.now().isoformat(),
        "input_shape": model.input_shape[1:],
        "output_shape": model.output_shape[1:],
    }
    meta_path = os.path.join(out_dir, f"{model_name}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir


def load_resnet_model(model_dir: str) -> tf.keras.Model:
    """
    Load a ResNet50V2 model from a saved ``.keras`` file.
    """
    custom = {"ResNetPreprocessLayer": ResNetPreprocessLayer}

    if model_dir.endswith(".keras") and os.path.isfile(model_dir):
        return tf.keras.models.load_model(model_dir, custom_objects=custom)

    candidates = [f for f in os.listdir(model_dir) if f.endswith(".keras")]
    if not candidates:
        raise FileNotFoundError(f"No .keras model file found in directory: {model_dir}")

    model_path = os.path.join(model_dir, candidates[0])
    return tf.keras.models.load_model(model_path, custom_objects=custom)


def predict_with_resnet(
    model: tf.keras.Model,
    images: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, np.ndarray]:
    """
    Simple prediction wrapper:
    - `probs`: raw probabilities
    - `labels`: binary labels based on the threshold
    """
    probs = model.predict(images)
    if probs.ndim > 1 and probs.shape[-1] == 1:
        probs = probs.reshape(-1)
    labels = (probs >= threshold).astype(int)
    return {"probs": probs, "labels": labels}


def evaluate_cnn(
    model: tf.keras.Model,
    test_ds,
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate a CNN model on a full dataset and return detailed metrics.

    Args:
        model: Trained Keras model (sigmoid output for binary classification)
        test_ds: ``tf.data.Dataset`` yielding ``(images, labels)`` batches
        threshold: Classification threshold

    Returns:
        Dict with 'accuracy' (balanced), 'confusion_matrix',
        'classification_report_str', 'all_labels', 'all_preds', 'all_probs'.
    """
    from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

    all_labels = []
    all_probs = []

    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        all_probs.extend(probs.reshape(-1).tolist())
        all_labels.extend(labels.numpy().reshape(-1).astype(int).tolist())

    labels_arr = np.array(all_labels)
    probs_arr = np.array(all_probs)
    preds_arr = (probs_arr >= threshold).astype(int)

    accuracy = 100.0 * balanced_accuracy_score(labels_arr, preds_arr)
    cm = confusion_matrix(labels_arr, preds_arr)
    report_str = classification_report(labels_arr, preds_arr, digits=4)

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report_str": report_str,
        "all_labels": labels_arr,
        "all_preds": preds_arr,
        "all_probs": probs_arr,
    }

# Grad-CAM
def _find_target_conv_layer(base_model, layer_name: Optional[str] = None):
    """Find the target convolutional layer inside *base_model* for Grad-CAM."""
    if layer_name is None:
        for layer in reversed(base_model.layers):
            if "conv" in layer.name.lower() and (
                "out" in layer.name.lower() or "add" in layer.name.lower()
            ):
                layer_name = layer.name
                break

        if layer_name is None:
            for layer in reversed(base_model.layers):
                if "conv" in layer.name.lower():
                    layer_name = layer.name
                    break

        if layer_name is None:
            layer_name = base_model.layers[-1].name

    target_layer = None
    for layer in base_model.layers:
        if layer.name == layer_name:
            target_layer = layer
            break

    if target_layer is None:
        raise ValueError(f"Layer '{layer_name}' not found in the base model.")

    return target_layer


def build_gradcam_feature_model(
    model: tf.keras.Model,
    layer_name: Optional[str] = None,
) -> tuple:
    """Build the feature model and collect head layers needed for Grad-CAM.

    Call this once per trained model (e.g. once per fold) and reuse the
    returned objects for all GradCAM samples to avoid repeated GPU allocations.

    Returns:
        (feature_model, preprocess_layer, head_layers)
    """
    base_model = model.get_layer("resnet50v2")
    target_layer = _find_target_conv_layer(base_model, layer_name)

    feature_model = models.Model(
        inputs=base_model.input,
        outputs=[target_layer.output, base_model.output],
    )

    preprocess_layer = model.get_layer("preprocess_input")

    head_layers = []
    found_base = False
    for layer in model.layers:
        if layer.name == "resnet50v2":
            found_base = True
            continue
        if found_base:
            head_layers.append(layer)

    return feature_model, preprocess_layer, head_layers


def generate_gradcam(
    model: tf.keras.Model,
    img_array: np.ndarray,
    layer_name: Optional[str] = None,
    class_idx: Optional[int] = None,
    _feature_model=None,
    _preprocess_layer=None,
    _head_layers=None,
) -> np.ndarray:
    """Generate a Grad-CAM heatmap for an image.

    Works with Keras 3 nested-model architectures by stepping through the
    model manually instead of building a cross-boundary sub-model.

    Args:
        model: The trained ResNet50V2 model (with built-in preprocessing layer).
        img_array: Raw image array in ``[0, 255]``, shape ``(1, H, W, 3)``.
                   The model's ``preprocess_input`` layer normalises internally.
        layer_name: Name of a convolutional layer inside the ``resnet50v2``
                    sub-model.  ``None`` → auto-detect last conv layer.
        class_idx: Which class to visualise (``None`` → positive class for
                   binary).
        _feature_model, _preprocess_layer, _head_layers: Pre-built objects from
            ``build_gradcam_feature_model`` – pass these to avoid re-building the
            sub-model on every call (important when generating multiple heatmaps).

    Returns:
        Normalised heatmap array, shape ``(H, W)``, values in ``[0, 1]``.
    """
    if _feature_model is None:
        _feature_model, _preprocess_layer, _head_layers = build_gradcam_feature_model(
            model, layer_name
        )

    img_tensor = tf.cast(tf.constant(img_array), tf.float32)

    with tf.GradientTape() as tape:
        preprocessed = _preprocess_layer(img_tensor)
        conv_outputs, pooled_features = _feature_model(preprocessed, training=False)
        tape.watch(conv_outputs)

        x = pooled_features
        for layer in _head_layers:
            x = layer(x, training=False)
        predictions = x

        if class_idx is None:
            class_output = predictions[0, 0]
        else:
            class_output = predictions[0, class_idx]

    grads = tape.gradient(class_output, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()


def overlay_heatmap_on_image(
    img: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Overlay a Grad-CAM heatmap on the original image.

    Args:
        img: Original image array (shape: (H, W, 3), values 0-255)
        heatmap: Normalized heatmap array (shape: (H, W), values 0-1)
        alpha: Overlay transparency (0-1)
        colormap: OpenCV colormap (e.g. cv2.COLORMAP_JET, cv2.COLORMAP_VIRIDIS)

    Returns:
        Overlayed image array (shape: (H, W, 3))
    """
    if heatmap.shape != img.shape[:2]:
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, colormap)

    if img.shape[2] == 3:
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    overlayed = cv2.addWeighted(img, 1 - alpha, heatmap_colored, alpha, 0)

    return overlayed


def visualize_gradcam(
    model: tf.keras.Model,
    img_path: str,
    output_path: Optional[str] = None,
    img_size: Tuple[int, int] = (512, 512),
    layer_name: Optional[str] = None,
    threshold: float = 0.5,
    true_label: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Full Grad-CAM pipeline: load image, predict, compute Grad-CAM, visualize.

    Args:
        model: Trained ResNet50V2 model
        img_path: Path to the input image
        output_path: Optional output file path (if None, does not save)
        img_size: Image resize dimensions
        layer_name: Convolutional layer name (optional)
        threshold: Prediction threshold
        true_label: Ground-truth label (shown on the plot when provided)

    Returns:
        Dict containing: 'original_image', 'heatmap', 'overlayed', 'prediction_prob'
    """
    img = tf.keras.preprocessing.image.load_img(img_path, target_size=img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array_original = img_array.copy()

    img_array_batch = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array_batch, verbose=0)
    prob = float(prediction.reshape(-1)[0])
    label = int(prob >= threshold)

    heatmap = generate_gradcam(model, img_array_batch, layer_name=layer_name)

    overlayed = overlay_heatmap_on_image(img_array_original.astype(np.uint8), heatmap)

    result = {
        "original_image": img_array_original.astype(np.uint8),
        "heatmap": heatmap,
        "overlayed": overlayed,
        "prediction_prob": prob,
        "prediction_label": label,
    }

    if output_path:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        title_lines = [f"Pred: {prob:.4f} (label={label})"]
        if true_label is not None:
            match = "OK" if label == true_label else "WRONG"
            title_lines.insert(0, f"True: {true_label}  |  {match}")
        else:
            title_lines.insert(0, "Original image")

        axes[0].imshow(result["original_image"].astype(np.uint8))
        axes[0].set_title("\n".join(title_lines))
        axes[0].axis("off")

        axes[1].imshow(heatmap, cmap="jet", interpolation="bilinear")
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")

        axes[2].imshow(overlayed.astype(np.uint8))
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Grad-CAM visualization saved to: {output_path}")

    return result


def _collect_all_images(data_dir: str) -> tuple:
    import os
    samples = []
    patient_ids = []
    for subset in ("train", "val", "test"):
        subset_dir = os.path.join(data_dir, subset)
        if not os.path.isdir(subset_dir):
            continue
        for class_name in sorted(os.listdir(subset_dir)):
            class_dir = os.path.join(subset_dir, class_name)
            if not (os.path.isdir(class_dir) and class_name.isdigit()):
                continue
            label = int(class_name)
            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    samples.append((os.path.join(class_dir, fname), label))
                    patient_ids.append(fname.rsplit("_", 1)[0])
    return samples, patient_ids


def _sweep_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    thresholds = np.linspace(0.0, 1.0, 101)
    best_t, best_f1 = 0.5, -1.0
    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def _plot_history_curves(history_dict: Dict, save_path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history_dict["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history_dict["loss"], label="Train", color="C0")
    if "val_loss" in history_dict:
        ax1.plot(epochs, history_dict["val_loss"], label="Val", color="C1")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    acc_key = "accuracy" if "accuracy" in history_dict else "auc"
    val_acc_key = f"val_{acc_key}"
    if acc_key in history_dict:
        ax2.plot(epochs, history_dict[acc_key], label="Train", color="C0")
    if val_acc_key in history_dict:
        ax2.plot(epochs, history_dict[val_acc_key], label="Val", color="C1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(acc_key.capitalize())
    ax2.set_title(acc_key.capitalize())
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _enable_tf_memory_growth() -> None:
    """Prevent TensorFlow from pre-allocating all GPU memory."""
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


def _set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _oversample_paths_labels(
    in_paths: List[str], in_labels: List[int], seed: int
) -> Tuple[List[str], List[int]]:
    labels_arr = np.array(in_labels, dtype=int)
    uniq, counts = np.unique(labels_arr, return_counts=True)
    target = int(np.max(counts))
    rng = np.random.default_rng(seed)

    out_paths: List[str] = []
    out_labels: List[int] = []
    for cls in uniq:
        idx = np.where(labels_arr == cls)[0]
        if len(idx) < target:
            extra = rng.choice(idx, size=(target - len(idx)), replace=True)
            idx_all = np.concatenate([idx, extra])
        else:
            idx_all = idx
        for i in idx_all:
            out_paths.append(in_paths[int(i)])
            out_labels.append(int(in_labels[int(i)]))

    perm = rng.permutation(len(out_paths))
    out_paths = [out_paths[int(i)] for i in perm]
    out_labels = [out_labels[int(i)] for i in perm]
    return out_paths, out_labels


def _build_tf_fold_dataset(
    img_paths: List[str],
    labels: List[int],
    img_size: int,
    batch_size: int,
    shuffle: bool,
):
    def _decode(img_path, label):
        img = tf.io.read_file(img_path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, [img_size, img_size])
        return img, label

    ds = tf.data.Dataset.from_tensor_slices((img_paths, labels))
    if shuffle:
        ds = ds.shuffle(len(img_paths), reshuffle_each_iteration=True)
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _train_single_cnn_fold(
    train_ds,
    val_ds,
    img_size: int,
    learning_rate: float,
    train_base: bool,
    dropout_rate: float,
    patience: int,
    epochs: int,
):
    model = build_resnet50v2(
        input_shape=(img_size, img_size, 3),
        train_base=train_base,
        augment=True,
        dropout_rate=dropout_rate,
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    monitor_metric = "val_auc"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor_metric,
            patience=patience,
            mode="max",
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    hist_dict = {k: [float(x) for x in v] for k, v in history.history.items()}
    return model, hist_dict, monitor_metric


def _evaluate_fold_predictions_and_gradcam(model, test_ds, output_dir: Optional[str], fold_idx: int):
    import gc

    all_labels = []
    all_probs = []
    gradcam_samples = []
    gradcam_count = 0

    for x_batch, y_batch in test_ds:
        probs = model.predict(x_batch, verbose=0).reshape(-1)
        all_probs.extend(probs.tolist())
        all_labels.extend(y_batch.numpy().tolist())

        if output_dir and gradcam_count < 3:
            for b_idx in range(len(x_batch)):
                if gradcam_count >= 3:
                    break
                gradcam_samples.append(
                    {
                        "img": x_batch[b_idx].numpy(),
                        "label": y_batch[b_idx].numpy(),
                        "prob": probs[b_idx],
                        "idx": gradcam_count,
                    }
                )
                gradcam_count += 1

    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    if output_dir and gradcam_samples:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gc_feature_model = None
        gc_preprocess = None
        gc_head_layers = None
        try:
            gc_feature_model, gc_preprocess, gc_head_layers = build_gradcam_feature_model(model)
        except Exception as e:
            print(f"Warning: Could not build GradCAM feature model for fold {fold_idx+1}: {e}")

        if gc_feature_model is not None:
            for s in gradcam_samples:
                img_batch = np.expand_dims(s["img"], axis=0)
                try:
                    heatmap = generate_gradcam(
                        model=model,
                        img_array=img_batch,
                        class_idx=None,
                        _feature_model=gc_feature_model,
                        _preprocess_layer=gc_preprocess,
                        _head_layers=gc_head_layers,
                    )

                    img_vis = s["img"].astype(np.uint8)
                    overlayed = overlay_heatmap_on_image(img_vis, heatmap)
                    prob_val = float(s["prob"])
                    pred_lbl = int(prob_val >= 0.5)
                    true_lbl = int(s["label"])
                    match_str = "OK" if pred_lbl == true_lbl else "WRONG"
                    gc_out_path = os.path.join(output_dir, f"fold_{fold_idx+1}_gradcam_{s['idx']}.png")

                    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
                    axes[0].imshow(img_vis)
                    axes[0].set_title(f"True: {true_lbl}  |  {match_str}\nPred: {pred_lbl}  P={prob_val:.4f}")
                    axes[0].axis("off")
                    axes[1].imshow(heatmap, cmap="jet", interpolation="bilinear")
                    axes[1].set_title("Grad-CAM")
                    axes[1].axis("off")
                    axes[2].imshow(overlayed)
                    axes[2].set_title("Overlay")
                    axes[2].axis("off")
                    plt.tight_layout()
                    plt.savefig(gc_out_path, dpi=120, bbox_inches="tight")
                    plt.close()
                except Exception as e:
                    print(f"Warning: GradCAM sample {s['idx']} fold {fold_idx+1}: {e}")

            del gc_feature_model, gc_preprocess, gc_head_layers
            gc.collect()

    return all_labels, all_probs


def cross_validate_cnn(
    data_dir: str,
    n_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 16,
    img_size: int = 512,
    learning_rate: float = 1e-4,
    train_base: bool = False,
    patience: int = 8,
    output_dir: Optional[str] = None,
    oversample_train: bool = False,
    dropout_rate: float = 0.5,
):
    import json
    import gc
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import confusion_matrix, f1_score, classification_report, balanced_accuracy_score

    _enable_tf_memory_growth()
    _set_global_seed(42)

    print(f"Collecting images from: {data_dir} ...")
    samples, patient_ids = _collect_all_images(data_dir)
    if not samples:
        print(f"Error: No images found in {data_dir}")
        return

    paths = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    unique_classes, counts = np.unique(labels, return_counts=True)
    print(f"Total images: {len(samples)}")
    print(f"Class distribution: {dict(zip(unique_classes, counts))}")

    # Group IDs mapping
    unique_patients = sorted(list(set(patient_ids)))
    patient_to_id = {p: i for i, p in enumerate(unique_patients)}
    groups = [patient_to_id[p] for p in patient_ids]

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=42)

    fold_metrics = []

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for fold_idx, (train_val_idx, test_idx) in enumerate(sgkf.split(paths, labels, groups)):
        print(f"\n{'='*60}")
        print(f"  FOLD {fold_idx + 1}/{n_folds}")
        print(f"{'='*60}")

        _set_global_seed(42 + fold_idx)

        # Nested split:
        # - outer test fold: held out for final fold evaluation only
        # - inner train/val: used for fitting + early stopping
        tv_paths = [paths[i] for i in train_val_idx]
        tv_labels = [labels[i] for i in train_val_idx]
        tv_groups = [groups[i] for i in train_val_idx]

        inner_sgkf = StratifiedGroupKFold(
            n_splits=8, shuffle=True, random_state=42 + fold_idx
        )
        inner_train_rel, inner_val_rel = next(
            inner_sgkf.split(tv_paths, tv_labels, tv_groups)
        )

        train_paths = [tv_paths[i] for i in inner_train_rel]
        train_labels = [tv_labels[i] for i in inner_train_rel]
        val_paths = [tv_paths[i] for i in inner_val_rel]
        val_labels = [tv_labels[i] for i in inner_val_rel]
        test_paths = [paths[i] for i in test_idx]
        test_labels = [labels[i] for i in test_idx]

        train_pids = set(patient_ids[i] for i in [train_val_idx[j] for j in inner_train_rel])
        val_pids = set(patient_ids[i] for i in [train_val_idx[j] for j in inner_val_rel])
        test_pids = set(patient_ids[i] for i in test_idx)
        assert not (train_pids & val_pids), "Patient leak: train ∩ val"
        assert not (train_pids & test_pids), "Patient leak: train ∩ test"
        assert not (val_pids & test_pids), "Patient leak: val ∩ test"
        print(f"  Train: {len(train_paths)} imgs, {len(train_pids)} patients")
        print(f"  Val  : {len(val_paths)} imgs, {len(val_pids)} patients")
        print(f"  Test : {len(test_paths)} imgs, {len(test_pids)} patients")

        if oversample_train:
            orig_dist = dict(zip(*np.unique(train_labels, return_counts=True)))
            train_paths, train_labels = _oversample_paths_labels(
                train_paths, train_labels, seed=42 + fold_idx
            )
            new_dist = dict(zip(*np.unique(train_labels, return_counts=True)))
            print(f"  Oversampling train fold: before={orig_dist}, after={new_dist}")

        train_ds = _build_tf_fold_dataset(
            train_paths, train_labels, img_size=img_size, batch_size=batch_size, shuffle=True
        )
        val_ds = _build_tf_fold_dataset(
            val_paths, val_labels, img_size=img_size, batch_size=batch_size, shuffle=False
        )
        test_ds = _build_tf_fold_dataset(
            test_paths, test_labels, img_size=img_size, batch_size=batch_size, shuffle=False
        )
        model, hist_dict, monitor_metric = _train_single_cnn_fold(
            train_ds=train_ds,
            val_ds=val_ds,
            img_size=img_size,
            learning_rate=learning_rate,
            train_base=train_base,
            dropout_rate=dropout_rate,
            patience=patience,
            epochs=epochs,
        )

        if output_dir:
            fold_prefix = os.path.join(output_dir, f"fold_{fold_idx+1}")
            with open(f"{fold_prefix}_history.json", "w") as f:
                json.dump(hist_dict, f, indent=2)
            _plot_history_curves(hist_dict, f"{fold_prefix}_curves.png")

        all_labels, all_probs = _evaluate_fold_predictions_and_gradcam(
            model=model,
            test_ds=test_ds,
            output_dir=output_dir,
            fold_idx=fold_idx,
        )

        eval_preds = (all_probs >= 0.5).astype(int)
        eval_accuracy = 100.0 * balanced_accuracy_score(all_labels, eval_preds)
        all_preds = eval_preds

        f1m = f1_score(all_labels, all_preds, average="macro", zero_division=0)
        f1w = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        cm = confusion_matrix(all_labels, all_preds)
        rep = classification_report(all_labels, all_preds, digits=4)

        best_val_met = max(hist_dict.get(monitor_metric, [0]))

        fold_info = {
            "fold": fold_idx + 1,
            "accuracy": eval_accuracy,
            "f1_macro": float(f1m),
            "f1_weighted": float(f1w),
            "confusion_matrix": cm,
            "classification_report_str": rep,
            "all_labels": all_labels,
            "all_preds": all_preds,
            "all_probs": all_probs,
            "best_val_metric": best_val_met,
            "test_paths": test_paths,
        }
        fold_metrics.append(fold_info)

        # Save the fold model
        if output_dir:
            model_save_path = os.path.join(output_dir, f"fold_{fold_idx+1}_model.keras")
            model.save(model_save_path)
            print(f"  Saved fold model to: {model_save_path}")

        print(f"\n  Fold {fold_idx + 1}  BAcc={eval_accuracy:.2f}%  F1m={f1m:.4f}  F1w={f1w:.4f}")
        print(f"  Confusion matrix:\n{cm}")

        del model
        tf.keras.backend.clear_session()
        gc.collect()

    accs = np.array([f["accuracy"] for f in fold_metrics])
    f1s_macro = np.array([f["f1_macro"] for f in fold_metrics])
    f1s_weighted = np.array([f["f1_weighted"] for f in fold_metrics])
    best_vals = np.array([f["best_val_metric"] for f in fold_metrics])

    agg_cm = sum(f["confusion_matrix"] for f in fold_metrics)

    pooled_labels = np.concatenate([f["all_labels"] for f in fold_metrics])

    pooled_probs = np.concatenate([f["all_probs"] for f in fold_metrics])
    best_global_thr = _sweep_threshold(pooled_labels, pooled_probs)
    pooled_preds_opt = (pooled_probs >= best_global_thr).astype(int)

    pooled_acc_opt = 100.0 * float(balanced_accuracy_score(pooled_labels, pooled_preds_opt))
    pooled_f1m_opt = f1_score(pooled_labels, pooled_preds_opt, average="macro", zero_division=0)
    pooled_f1w_opt = f1_score(pooled_labels, pooled_preds_opt, average="weighted", zero_division=0)
    pooled_cm_opt = confusion_matrix(pooled_labels, pooled_preds_opt)

    summary = {
        "n_folds": n_folds,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s_macro)),
        "f1_macro_std": float(np.std(f1s_macro)),
        "f1_weighted_mean": float(np.mean(f1s_weighted)),
        "f1_weighted_std": float(np.std(f1s_weighted)),
        "best_val_metric_mean": float(np.mean(best_vals)),
        "pooled_optimal_threshold": float(best_global_thr),
        "pooled_accuracy_opt": pooled_acc_opt,
        "pooled_f1_macro_opt": float(pooled_f1m_opt),
        "pooled_f1_weighted_opt": float(pooled_f1w_opt),
        "per_fold": fold_metrics,
        "aggregated_confusion_matrix": agg_cm,
        "pooled_confusion_matrix_opt": pooled_cm_opt,
    }

    sep = "=" * 60
    print(f"\n{sep}")
    print(f"  CROSS-VALIDATION SUMMARY  ({n_folds}-fold)")
    print(sep)

    print(f"\n  ── threshold = 0.50 (fixed) ──")
    print(f"  Balanced Acc    : {np.mean(accs):.2f}% ± {np.std(accs):.2f}%")
    print(f"  F1 (macro)      : {np.mean(f1s_macro):.4f} ± {np.std(f1s_macro):.4f}")
    print(f"  F1 (weighted)   : {np.mean(f1s_weighted):.4f} ± {np.std(f1s_weighted):.4f}")
    
    monitor_name = "Best val auc"
    print(f"  {monitor_name}    : {np.mean(best_vals):.4f} ± {np.std(best_vals):.4f}")

    print(f"\n  Per-fold BAcc: {', '.join(f'{a:.2f}%' for a in accs)}")
    print(f"\n  Aggregated confusion matrix (t=0.50):\n{agg_cm}")

    print(f"\n  ── pooled OOF optimal threshold ──")
    print(f"  Threshold       : {best_global_thr:.2f}")
    print(f"  Balanced Acc    : {pooled_acc_opt:.2f}%")
    print(f"  F1 (macro)      : {pooled_f1m_opt:.4f}")
    print(f"  F1 (weighted)   : {pooled_f1w_opt:.4f}")
    print(f"\n  Pooled confusion matrix:\n{pooled_cm_opt}")

    if output_dir:
        class_names = ["Negative", "Positive"]
            
        # Export image level predictions
        import csv
        image_level_rows = []
        for fold in fold_metrics:
            f_num = fold["fold"]
            f_paths = fold["test_paths"]
            f_labels = fold["all_labels"]
            f_preds = fold["all_preds"]
            f_probs = fold["all_probs"]
            
            for i, p in enumerate(f_paths):
                row = {
                    "fold": f_num,
                    "image_path": p,
                    "filename": os.path.basename(p),
                    "true_label": int(f_labels[i]),
                    "pred_label": int(f_preds[i]),
                }
                prob = float(f_probs[i])
                row["prob_0"] = 1.0 - prob
                row["prob_1"] = prob
                image_level_rows.append(row)
                
        if image_level_rows:
            csv_path = os.path.join(output_dir, "cv_image_predictions.csv")
            keys = list(image_level_rows[0].keys())
            with open(csv_path, "w", encoding="utf-8", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=keys)
                writer.writeheader()
                writer.writerows(image_level_rows)
            print(f"\n  Image-level predictions saved to: {csv_path}")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(24, 5))
        
        n = n_folds
        folds_list = [f"Fold {f['fold']}" for f in fold_metrics]
        x = np.arange(n)

        # -- bar chart: balanced accuracy --
        axes[0].bar(x, accs, color="steelblue", alpha=0.85)
        axes[0].axhline(summary["accuracy_mean"], color="red", linestyle="--",
                        label=f'Mean = {summary["accuracy_mean"]:.2f}%')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(folds_list, rotation=30, ha="right")
        axes[0].set_ylabel("Balanced Acc (%)")
        axes[0].set_title("Per-fold Balanced Acc (t=0.50)")
        axes[0].legend()
        axes[0].set_ylim(0, 105)

        # -- bar chart: F1 macro --
        axes[1].bar(x, f1s_macro, color="darkorange", alpha=0.85)
        axes[1].axhline(summary["f1_macro_mean"], color="red", linestyle="--",
                        label=f'Mean = {summary["f1_macro_mean"]:.4f}')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(folds_list, rotation=30, ha="right")
        axes[1].set_ylabel("F1 (macro)")
        axes[1].set_title("Per-fold F1 macro (t=0.50)")
        axes[1].legend()
        axes[1].set_ylim(0, 1.05)

        # Use actual confusion-matrix size for axis ticks.
        n_cm = agg_cm.shape[0]

        # 1. Aggregated CM
        im1 = axes[2].imshow(agg_cm, cmap="Blues")
        axes[2].set_title(f"Aggregated CM (t=0.50)\nBAcc: {np.mean(accs):.2f}%")
        axes[2].set_xlabel("Predicted")
        axes[2].set_ylabel("Actual")
        axes[2].set_xticks(range(n_cm))
        axes[2].set_yticks(range(n_cm))
        axes[2].set_xticklabels(class_names[:n_cm], rotation=45, ha='right')
        axes[2].set_yticklabels(class_names[:n_cm])
        for i in range(n_cm):
            for j in range(n_cm):
                color = "white" if agg_cm[i, j] > agg_cm.max() / 2 else "black"
                axes[2].text(j, i, str(agg_cm[i, j]), ha="center", va="center", color=color)
        fig.colorbar(im1, ax=axes[2])

        # 2. Pooled OOF CM
        n_cm_pooled = pooled_cm_opt.shape[0]
        im2 = axes[3].imshow(pooled_cm_opt, cmap="Greens")
        thr_str = f"t={best_global_thr:.2f}"
        axes[3].set_title(f"Pooled OOF CM ({thr_str})\nBAcc: {pooled_acc_opt:.2f}%")
        axes[3].set_xlabel("Predicted")
        axes[3].set_ylabel("Actual")
        axes[3].set_xticks(range(n_cm_pooled))
        axes[3].set_yticks(range(n_cm_pooled))
        axes[3].set_xticklabels(class_names[:n_cm_pooled], rotation=45, ha='right')
        axes[3].set_yticklabels(class_names[:n_cm_pooled])
        for i in range(n_cm_pooled):
            for j in range(n_cm_pooled):
                color = "white" if pooled_cm_opt[i, j] > pooled_cm_opt.max() / 2 else "black"
                axes[3].text(j, i, str(pooled_cm_opt[i, j]), ha="center", va="center", color=color)
        fig.colorbar(im2, ax=axes[3])

        plt.suptitle(
            f"CNN {n}-fold CV — "
            f"BAcc: {summary['accuracy_mean']:.1f}±{summary['accuracy_std']:.1f}%  "
            f"F1m: {summary['f1_macro_mean']:.3f}±{summary['f1_macro_std']:.3f}  |  "
            f"Pooled OOF ({thr_str}): "
            f"BAcc={summary['pooled_accuracy_opt']:.1f}%  "
            f"F1m={summary['pooled_f1_macro_opt']:.3f}",
            fontsize=12, fontweight="bold",
        )

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "cv_summary.png"), dpi=150, bbox_inches="tight")
        plt.close()

        summary_for_json = summary.copy()
        for k in summary_for_json:
            if isinstance(summary_for_json[k], np.ndarray):
                summary_for_json[k] = summary_for_json[k].tolist()
        
        for fold in summary_for_json["per_fold"]:
            for k, v in fold.items():
                if isinstance(v, np.ndarray):
                    fold[k] = v.tolist()

        with open(os.path.join(output_dir, "cv_summary.json"), "w") as f:
            json.dump(summary_for_json, f, indent=2)

    return summary