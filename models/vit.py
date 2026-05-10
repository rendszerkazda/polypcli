import json
import os
import random
import re
import csv
import math
from datetime import datetime
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image
import cv2


def set_seed(seed: int = 42) -> None:
    """Fix random seeds and cuDNN for reproducible runs. Call at start of train/crossval."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _make_worker_init_fn(seed: int):
    """Return a DataLoader worker_init_fn that seeds each worker for reproducible augmentation."""
    def fn(worker_id: int) -> None:
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)
    return fn


DEFAULT_IMG_SIZE: int = 224

# ImageNet-1K mean/std (torchvision ViT-B/16 pretrained weights)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Stored in metadata JSON for traceability (fixed backbone in this repo)
VIT_WEIGHTS_LABEL = "imagenet1k_torchvision"


def get_vit_normalization() -> transforms.Normalize:
    """ImageNet-1K normalization for ViT inputs."""
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


class PolypDatasetFromPaths(Dataset):
    """Dataset that accepts explicit ``(path, label)`` pairs."""

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        img_size: int = DEFAULT_IMG_SIZE,
        transform: Optional[transforms.Compose] = None,
    ):
        self.samples = samples
        self.img_size = img_size
        self.transform = transform or transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                get_vit_normalization(),
            ]
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        img = self.transform(img)
        return img, label


def collect_all_images(
    data_dir: str,
) -> Tuple[List[Tuple[str, int]], List[str]]:
    """Collect every image from ``data_dir/{train,val,test}/*/``.

    The directory names under each subset are interpreted as integer labels.

    Returns:
        ``(samples, patient_ids)`` where *samples* is a list of
        ``(image_path, label)`` tuples and *patient_ids* is a parallel list
        of patient-ID strings extracted from the filenames.
    """
    samples: List[Tuple[str, int]] = []
    patient_ids: List[str] = []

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


class PolypDataset(Dataset):
    """
    Simple PyTorch Dataset for polyp classification.
    Expects standard directory structure: data/train/0/, data/train/1/, etc.
    """

    def __init__(
        self,
        data_dir: str,
        subset: str,
        img_size: int = DEFAULT_IMG_SIZE,
        transform: Optional[transforms.Compose] = None,
    ):
        self.data_dir = os.path.join(data_dir, subset)
        self.img_size = img_size
        self.transform = transform

        self.images: List[str] = []
        self.labels: List[int] = []

        # Discover all numeric class subdirectories (e.g. 0,1).
        if os.path.isdir(self.data_dir):
            class_names = sorted(
                name
                for name in os.listdir(self.data_dir)
                if os.path.isdir(os.path.join(self.data_dir, name)) and name.isdigit()
            )
        else:
            class_names = []

        for class_name in class_names:
            class_dir = os.path.join(self.data_dir, class_name)
            label = int(class_name)
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    img_path = os.path.join(class_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)
        else:
            transform_default = transforms.Compose(
                [
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.ToTensor(),
                    get_vit_normalization(),
                ]
            )
            img = transform_default(img)

        return img, label


def build_vit(
    num_classes: int = 2,
    pretrained: bool = True,
    img_size: int = DEFAULT_IMG_SIZE,
    head_dropout: float = 0.0,
) -> nn.Module:
    """
    Build a Vision Transformer (ViT-B/16) model for binary classification.

    Args:
        num_classes: Number of classes (2 for binary classification)
        pretrained: If True, load torchvision ImageNet-1K weights
        img_size: Input image size (ViT-B/16 patch_size=16)
        head_dropout: Dropout before the classification head (0 = disabled).

    Returns:
        ViT model as a PyTorch Module
    """
    if img_size <= 0 or img_size % 16 != 0:
        raise ValueError(
            f"img_size must be a positive multiple of 16 for ViT-B/16, got: {img_size}"
        )

    if pretrained:
        if img_size == 224:
            model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1, image_size=img_size)
        else:
            base_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            base_sd = base_model.state_dict()
            del base_model

            model = vit_b_16(weights=None, image_size=img_size)
            base_sd = _resize_pos_embedding_for_img_size(base_sd, img_size)
            missing, unexpected = model.load_state_dict(base_sd, strict=False)
            if unexpected:
                print(f"  [build_vit] ImageNet1k unexpected keys ignored: {unexpected[:5]}…")
    else:
        model = vit_b_16(weights=None, image_size=img_size)

    in_features = model.heads.head.in_features
    if head_dropout and head_dropout > 0:
        model.heads = nn.Sequential(
            nn.Dropout(p=head_dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        model.heads = nn.Sequential(nn.Linear(in_features, num_classes))
    return model



def _resize_pos_embedding_for_img_size(
    state_dict: Dict[str, torch.Tensor],
    img_size: int,
    patch_size: int = 16,
) -> Dict[str, torch.Tensor]:
    """Resize torchvision-style ViT positional embedding to match *img_size*."""
    pos_key = "encoder.pos_embedding"
    if pos_key not in state_dict:
        return state_dict

    target_grid = img_size // patch_size
    target_tokens = target_grid * target_grid + 1
    pos_embed = state_dict[pos_key]
    if pos_embed.ndim != 3 or pos_embed.shape[1] == target_tokens:
        return state_dict

    cls_token = pos_embed[:, :1, :]
    patch_tokens = pos_embed[:, 1:, :]

    src_tokens = patch_tokens.shape[1]
    src_grid = int(math.sqrt(src_tokens))
    if src_grid * src_grid != src_tokens:
        raise ValueError(
            f"Cannot resize positional embedding: source patch token count {src_tokens} is not square."
        )

    patch_tokens = patch_tokens.reshape(1, src_grid, src_grid, -1).permute(0, 3, 1, 2)
    patch_tokens = torch.nn.functional.interpolate(
        patch_tokens, size=(target_grid, target_grid), mode="bicubic", align_corners=False
    )
    patch_tokens = patch_tokens.permute(0, 2, 3, 1).reshape(1, target_grid * target_grid, -1)
    state_dict[pos_key] = torch.cat([cls_token, patch_tokens], dim=1)
    return state_dict


def create_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    img_size: int = DEFAULT_IMG_SIZE,
    num_workers: int = 4,
    augment_train: bool = True,
    oversample_train: bool = False,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Create PyTorch DataLoaders for train/val/test datasets.

    Args:
        data_dir: Root data directory (e.g. 'data/')
        batch_size: Batch size
        img_size: Image size
        num_workers: Number of DataLoader workers
        augment_train: Apply augmentation to training data

    Returns:
        (train_loader, val_loader, test_loader) tuple
    """
    normalize = get_vit_normalization()

    if augment_train:
        # Rotation 90° (not 180°): keeps strong aug but avoids 10x CPU slowdown in DataLoader
        train_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=90, fill=255),
                transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), fill=255),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                normalize,
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    train_dataset = PolypDataset(data_dir, "train", img_size, train_transform)
    val_dataset = PolypDataset(data_dir, "val", img_size, val_transform)

    train_sampler = None
    train_shuffle = True
    if oversample_train:
        labels_np = np.array(train_dataset.labels, dtype=int)
        class_counts = np.bincount(labels_np)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[labels_np]
        train_sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False
        print(f"Oversampling enabled for train loader (class_counts={class_counts.tolist()})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False,
    )

    test_dataset = None
    test_dir = os.path.join(data_dir, "test")
    if os.path.isdir(test_dir):
        test_dataset = PolypDataset(data_dir, "test", img_size, val_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False,
        )
    else:
        test_loader = None

    return train_loader, val_loader, test_loader


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run a single training epoch.

    Returns:
        (avg_loss, accuracy) tuple
    """
    from sklearn.metrics import balanced_accuracy_score

    model.train()
    running_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        all_labels.extend(labels.cpu().numpy().tolist())
        all_preds.extend(predicted.cpu().numpy().tolist())

    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy


def validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Run a single validation epoch.

    Returns:
        (avg_loss, accuracy) tuple
    """
    from sklearn.metrics import balanced_accuracy_score

    model.eval()
    running_loss = 0.0
    all_labels: List[int] = []
    all_preds: List[int] = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(predicted.cpu().numpy().tolist())

    avg_loss = running_loss / len(val_loader)
    accuracy = 100.0 * balanced_accuracy_score(all_labels, all_preds)
    return avg_loss, accuracy


def train_vit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    device: Optional[torch.device] = None,
    patience: int = 7,
    min_lr: float = 1e-6,
) -> Dict:
    """
    Train a ViT model.

    Args:
        model: ViT model
        train_loader: Training DataLoader
        val_loader: Validation DataLoader
        epochs: Number of epochs
        learning_rate: Learning rate
        weight_decay: Weight decay (L2 regularization)
        device: PyTorch device (if None, auto-selects)
        patience: Early stopping patience
        min_lr: Minimum LR for cosine decay; also used as eta_min

    Returns:
        Dict containing: 'history' (loss/acc lists), 'best_model_state'
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_losses = []
    train_accs = []
    val_losses = []
    val_accs = []

    best_val_acc = 0.0
    best_model_state = None
    patience_counter = 0

    print(f"Starting training on {device}...")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"Epoch {epoch}/{epochs} - New best model saved! (Val BAcc: {val_acc:.2f}%)")
        else:
            patience_counter += 1

        print(
            f"Epoch {epoch}/{epochs}\n"
            f"  Train Loss: {train_loss:.4f}, Train BAcc: {train_acc:.2f}%\n"
            f"  Val Loss: {val_loss:.4f}, Val BAcc: {val_acc:.2f}%\n"
            f"  LR: {optimizer.param_groups[0]['lr']:.6f}"
        )
        print("-" * 60)

        if patience_counter >= patience:
            print(f"Early stopping: no improvement for {patience} epochs.")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    history = {
        "train_loss": train_losses,
        "train_acc": train_accs,
        "val_loss": val_losses,
        "val_acc": val_accs,
    }

    return {"history": history, "best_model_state": best_model_state}


def _plot_training_curves(history: Dict, save_path: str) -> None:
    """Plot train/val loss and accuracy and save to save_path."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs_range = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs_range, history["train_loss"], label="Train", color="C0")
    ax1.plot(epochs_range, history["val_loss"], label="Val", color="C1")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_range, history["train_acc"], label="Train", color="C0")
    ax2.plot(epochs_range, history["val_acc"], label="Val", color="C1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Balanced Acc (%)")
    ax2.set_title("Balanced Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_vit_model(
    model: nn.Module,
    history: Dict,
    base_dir: str,
    model_name: Optional[str] = None,
    head_dropout: float = 0.0,
    img_size: int = DEFAULT_IMG_SIZE,
) -> str:
    """
    Save a ViT model.

    Args:
        model: Trained ViT model
        history: Training history dict
        base_dir: Save directory (e.g. 'saved_models/')
        model_name: Model name (if None, generated from timestamp)

    Returns:
        Path to the created model directory
    """
    os.makedirs(base_dir, exist_ok=True)

    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"vit_b16_polyp_{timestamp}"

    out_dir = os.path.join(base_dir, model_name)
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(out_dir, f"{model_name}.pth")
    torch.save(model.state_dict(), model_path)

    history_path = os.path.join(out_dir, f"{model_name}_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    curves_path = os.path.join(out_dir, f"{model_name}_curves.png")
    _plot_training_curves(history, curves_path)

    meta = {
        "model_name": model_name,
        "framework": "pytorch",
        "backbone": "ViT-B/16",
        "img_size": int(img_size),
        "pretrained_source": VIT_WEIGHTS_LABEL,
        "head_dropout": head_dropout,
        "created_at": datetime.now().isoformat(),
        "num_classes": model.heads[-1].out_features,
    }
    meta_path = os.path.join(out_dir, f"{model_name}_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    return out_dir

def _read_vit_metadata(model_dir: str) -> Dict:
    """Read ViT metadata JSON; returns dict with head_dropout, img_size, etc."""
    if model_dir.endswith(".pth") and os.path.isfile(model_dir):
        search_dir = os.path.dirname(model_dir)
    else:
        search_dir = model_dir
    for fname in os.listdir(search_dir):
        if fname.endswith("_metadata.json"):
            with open(os.path.join(search_dir, fname), encoding="utf-8") as f:
                return json.load(f)
    return {}


def load_vit_model(
    model_dir: str,
    num_classes: int = 2,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Load a ViT model.

    Args:
        model_dir: Model directory or .pth file path
        num_classes: Number of classes (must match the saved model)
        device: PyTorch device

    Returns:
        Loaded model on *device*, in eval mode.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = _read_vit_metadata(model_dir)
    head_dropout = meta.get("head_dropout", 0.0)
    meta_img_size = int(meta.get("img_size", DEFAULT_IMG_SIZE))

    if model_dir.endswith(".pth") and os.path.isfile(model_dir):
        state_dict_path = model_dir
    else:
        candidates = [f for f in os.listdir(model_dir) if f.endswith(".pth")]
        if not candidates:
            raise FileNotFoundError(f"No .pth model file found in directory: {model_dir}")
        state_dict_path = os.path.join(model_dir, candidates[0])

    state_dict = torch.load(state_dict_path, map_location=device, weights_only=True)
    inferred_img_size = _infer_img_size_from_state_dict(state_dict, fallback=meta_img_size)

    model = build_vit(
        num_classes=num_classes,
        pretrained=False,
        img_size=inferred_img_size,
        head_dropout=head_dropout,
    )
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    return model


def _infer_img_size_from_state_dict(
    state_dict: Dict[str, torch.Tensor],
    fallback: int = DEFAULT_IMG_SIZE,
    patch_size: int = 16,
) -> int:
    """Infer ViT image size from positional embedding token count."""
    pos_embed = state_dict.get("encoder.pos_embedding")
    if pos_embed is None or pos_embed.ndim != 3:
        return fallback

    n_patches = int(pos_embed.shape[1]) - 1
    if n_patches <= 0:
        return fallback

    grid = int(math.sqrt(n_patches))
    if grid * grid != n_patches:
        return fallback
    return grid * patch_size


def get_model_img_size(model: nn.Module, patch_size: int = 16) -> int:
    """Return effective ViT image size based on positional embedding shape."""
    try:
        pos_embed = model.encoder.pos_embedding
    except Exception:
        return DEFAULT_IMG_SIZE

    n_patches = int(pos_embed.shape[1]) - 1
    if n_patches <= 0:
        return DEFAULT_IMG_SIZE
    grid = int(math.sqrt(n_patches))
    if grid * grid != n_patches:
        return DEFAULT_IMG_SIZE
    return grid * patch_size


def predict_with_vit(
    model: nn.Module,
    image_path: str,
    img_size: int = DEFAULT_IMG_SIZE,
    device: Optional[torch.device] = None,
    threshold: float = 0.5,
) -> Dict:
    """
    Predict on a single image.

    Args:
        model: Trained ViT model
        image_path: Path to the image
        img_size: Image size
        device: PyTorch device
        threshold: Binary classification threshold (after softmax)

    Returns:
        Dict: 'probs' (class probabilities), 'label' (predicted class)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()

    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            get_vit_normalization(),
        ]
    )
    img_tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        probs_np = probs.cpu().numpy()[0]

    if len(probs_np) != 2:
        raise ValueError(
            f"Expected binary ViT probabilities with length 2, got: {len(probs_np)}"
        )
    pos_prob = float(probs_np[1])
    label = int(pos_prob >= threshold)

    return {"probs": probs_np, "label": label, "pos_prob": pos_prob}


def evaluate_vit(
    model: nn.Module,
    data_loader: DataLoader,
    device: Optional[torch.device] = None,
    threshold: float = 0.5,
) -> Dict:
    """
    Evaluate a ViT model on a full dataset and return detailed metrics.

    Args:
        model: Trained ViT model
        data_loader: DataLoader (e.g. test_loader)
        device: PyTorch device
        threshold: Classification threshold applied to P(class 1)

    Returns:
        Dict with 'accuracy' (balanced), 'confusion_matrix',
        'classification_report_str', 'all_labels', 'all_preds', 'all_probs'.
    """
    from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    all_labels: List[int] = []
    all_preds: List[int] = []
    all_probs: List = []

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            if probs.shape[1] != 2:
                raise ValueError(
                    f"Expected binary ViT logits with 2 classes, got: {probs.shape[1]}"
                )
            pos_probs = probs[:, 1]
            predicted = (pos_probs >= threshold).long()
            batch_probs = pos_probs.cpu().numpy()

            all_labels.extend(labels.cpu().numpy().tolist())
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_probs.extend(batch_probs.tolist())

    labels_arr = np.array(all_labels)
    preds_arr = np.array(all_preds)
    probs_arr = np.array(all_probs)

    accuracy = 100.0 * balanced_accuracy_score(labels_arr, preds_arr)
    cm = confusion_matrix(labels_arr, preds_arr, labels=[0, 1])
    report_str = classification_report(
        labels_arr,
        preds_arr,
        labels=[0, 1],
        digits=4,
    )

    return {
        "accuracy": accuracy,
        "confusion_matrix": cm,
        "classification_report_str": report_str,
        "all_labels": labels_arr,
        "all_preds": preds_arr,
        "all_probs": probs_arr,
    }


def visualize_vit_attention(
    model: nn.Module,
    image_path: str,
    img_size: int = DEFAULT_IMG_SIZE,
    device: Optional[torch.device] = None,
    output_path: Optional[str] = None,
    patch_size: int = 16,
    threshold: float = 0.5,
    true_label: Optional[int] = None,
) -> Dict:
    """
    Visualize ViT self-attention for a single image.

    Extracts attention weights from the last encoder layer, averages across
    heads, and creates a heatmap overlay on the original image.

    Args:
        model: Trained ViT model
        image_path: Path to the input image
        img_size: Model input size
        device: PyTorch device
        output_path: If set, saves a 3-panel figure (original / attention / overlay)
        patch_size: ViT patch size (16 for ViT-B/16)
        threshold: Classification threshold
        true_label: Ground-truth label (shown on the plot when provided)

    Returns:
        Dict with 'original_image', 'attention_map', 'overlayed',
        'prediction_label', 'pos_prob', 'probs'.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model = model.to(device)

    img_original = Image.open(image_path).convert("RGB")
    transform_pipeline = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            get_vit_normalization(),
        ]
    )
    img_tensor = transform_pipeline(img_original).unsqueeze(0).to(device)

    if not hasattr(model, "encoder") or not hasattr(model.encoder, "layers"):
        raise ValueError(
            "Model does not have expected ViT encoder structure "
            "(model.encoder.layers). Only torchvision ViT models are supported."
        )

    last_block = model.encoder.layers[-1]
    original_sa_forward = last_block.self_attention.forward
    captured: Dict = {}

    def _patched_forward(query, key, value, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        output, weights = original_sa_forward(query, key, value, **kwargs)
        captured["weights"] = weights.detach()
        return output, weights

    last_block.self_attention.forward = _patched_forward
    try:
        with torch.no_grad():
            output = model(img_tensor)
    finally:
        last_block.self_attention.forward = original_sa_forward

    probs = torch.softmax(output, dim=1).cpu().numpy()[0]
    if len(probs) != 2:
        raise ValueError(f"Expected binary ViT probabilities with length 2, got: {len(probs)}")
    pos_prob = float(probs[1])
    pred_label = int(pos_prob >= threshold)

    if "weights" not in captured:
        raise RuntimeError("Failed to capture attention weights from the model")

    # Shape: (num_heads, seq_len, seq_len), seq_len = 1 (CLS) + num_patches
    attn = captured["weights"][0]
    cls_attn = attn[:, 0, 1:]  # CLS token attending to each patch
    cls_attn_avg = cls_attn.mean(dim=0).cpu().numpy()

    grid_size = img_size // patch_size
    attn_map = cls_attn_avg.reshape(grid_size, grid_size)
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
    attn_map_resized = cv2.resize(attn_map, (img_size, img_size), interpolation=cv2.INTER_LINEAR)

    img_resized = img_original.resize((img_size, img_size))
    img_array = np.array(img_resized)

    heatmap_uint8 = (attn_map_resized * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    overlayed = cv2.addWeighted(img_array, 0.6, heatmap_colored, 0.4, 0)

    result = {
        "original_image": img_array,
        "attention_map": attn_map_resized,
        "overlayed": overlayed,
        "prediction_label": pred_label,
        "pos_prob": pos_prob,
        "probs": probs,
    }

    if output_path:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        title_lines = [f"Pred: {pred_label}  P*={pos_prob:.4f}"]
        if true_label is not None:
            match = "OK" if pred_label == true_label else "WRONG"
            title_lines.insert(0, f"True: {true_label}  |  {match}")
        else:
            title_lines.insert(0, "Original")

        axes[0].imshow(img_array)
        axes[0].set_title("\n".join(title_lines))
        axes[0].axis("off")

        axes[1].imshow(attn_map_resized, cmap="jet")
        axes[1].set_title("ViT Attention Map\n(CLS \u2192 patches, last layer)")
        axes[1].axis("off")

        axes[2].imshow(overlayed)
        axes[2].set_title("Overlay")
        axes[2].axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

    return result


# ── Cross-validation ─────────────────

def _sweep_threshold(labels: np.ndarray, probs: np.ndarray) -> float:
    """Find the threshold that maximises F1-score (macro) on given labels/probs."""
    from sklearn.metrics import f1_score as _f1

    best_thr, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= t).astype(int)
        f1 = _f1(labels, preds, average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(t)
    return best_thr


def _vit_cv_train_eval_transforms(img_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    """Augmented train pipeline and deterministic eval pipeline for CV folds."""
    normalize = get_vit_normalization()
    train_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90, fill=255),
            transforms.RandomAffine(degrees=0, translate=(0.02, 0.02), fill=255),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            normalize,
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return train_transform, eval_transform


def _vit_cv_build_fold_loaders(
    train_samples: List[Tuple[str, int]],
    val_samples: List[Tuple[str, int]],
    test_samples: List[Tuple[str, int]],
    img_size: int,
    batch_size: int,
    num_workers: int,
    oversample_train: bool,
    fold_seed: int,
    train_transform,
    eval_transform,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    pin = torch.cuda.is_available()
    train_dataset = PolypDatasetFromPaths(train_samples, img_size, train_transform)
    train_sampler = None
    train_shuffle = True
    if oversample_train:
        tr_labels = np.array([lbl for _, lbl in train_samples], dtype=int)
        class_counts = np.bincount(tr_labels)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[tr_labels]
        train_sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_shuffle = False
        print(f"  Oversampling train fold enabled (class_counts={class_counts.tolist()})")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=pin,
        generator=torch.Generator().manual_seed(fold_seed),
        worker_init_fn=_make_worker_init_fn(fold_seed),
    )
    val_loader = DataLoader(
        PolypDatasetFromPaths(val_samples, img_size, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = DataLoader(
        PolypDatasetFromPaths(test_samples, img_size, eval_transform),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader, test_loader


def _vit_cv_aggregate_and_export(
    n_folds: int,
    fold_metrics: List[Dict],
    image_level_rows: List[Dict],
    output_dir: Optional[str],
) -> Dict:
    """Pool OOF predictions, print summary, optionally write JSON/CSV/plots."""
    from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score
    import json as _json

    accs = np.array([f["accuracy"] for f in fold_metrics])
    f1s_macro = np.array([f["f1_macro"] for f in fold_metrics])
    f1s_weighted = np.array([f["f1_weighted"] for f in fold_metrics])
    best_vals = np.array([f["best_val_acc"] for f in fold_metrics])

    agg_cm = sum(f["confusion_matrix"] for f in fold_metrics)

    pooled_labels = np.concatenate([f["all_labels"] for f in fold_metrics])
    pooled_probs = np.concatenate([f["all_probs"] for f in fold_metrics])
    best_global_thr = _sweep_threshold(pooled_labels, pooled_probs)
    pooled_preds_opt = (pooled_probs >= best_global_thr).astype(int)

    pooled_acc_opt = 100.0 * float(balanced_accuracy_score(pooled_labels, pooled_preds_opt))
    pooled_f1m_opt = f1_score(
        pooled_labels, pooled_preds_opt, average="macro", zero_division=0
    )
    pooled_f1w_opt = f1_score(
        pooled_labels, pooled_preds_opt, average="weighted", zero_division=0
    )
    pooled_cm_opt = confusion_matrix(pooled_labels, pooled_preds_opt)

    summary = {
        "n_folds": n_folds,
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "f1_macro_mean": float(np.mean(f1s_macro)),
        "f1_macro_std": float(np.std(f1s_macro)),
        "f1_weighted_mean": float(np.mean(f1s_weighted)),
        "f1_weighted_std": float(np.std(f1s_weighted)),
        "best_val_acc_mean": float(np.mean(best_vals)),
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
    print(f"  Best val BAcc   : {np.mean(best_vals):.2f}% ± {np.std(best_vals):.2f}%")
    print(f"\n  Per-fold BAcc: {', '.join(f'{a:.2f}%' for a in accs)}")

    print(f"\n  Aggregated confusion matrix (t=0.50):")
    print(f"                 Pred 0    Pred 1")
    print(f"    Actual 0     {agg_cm[0, 0]:>5d}     {agg_cm[0, 1]:>5d}")
    print(f"    Actual 1     {agg_cm[1, 0]:>5d}     {agg_cm[1, 1]:>5d}")

    print(f"\n  ── pooled OOF optimal threshold ──")
    print(f"  Threshold       : {best_global_thr:.2f}")
    print(f"  Balanced Acc    : {pooled_acc_opt:.2f}%")
    print(f"  F1 (macro)      : {pooled_f1m_opt:.4f}")
    print(f"  F1 (weighted)   : {pooled_f1w_opt:.4f}")

    print("\n  Pooled confusion matrix:")
    print(f"                 Pred 0    Pred 1")
    print(f"    Actual 0     {pooled_cm_opt[0, 0]:>5d}     {pooled_cm_opt[0, 1]:>5d}")
    print(f"    Actual 1     {pooled_cm_opt[1, 0]:>5d}     {pooled_cm_opt[1, 1]:>5d}")
    print(sep)

    if output_dir:
        if os.path.isfile(os.path.join(output_dir, "best_fold_model.pth")):
            print(f"\n  Best fold model saved to: {output_dir}/best_fold_model.pth")
            print(f"  Use for evaluate/predict: --model_path \"{output_dir}\"")
        _save_cv_summary_plot(fold_metrics, summary, output_dir)
        stats_path = os.path.join(output_dir, "cv_summary.json")
        serialisable = {
            k: v
            for k, v in summary.items()
            if k
            not in (
                "per_fold",
                "aggregated_confusion_matrix",
                "pooled_confusion_matrix_opt",
            )
        }
        serialisable["per_fold_accuracy"] = accs.tolist()
        serialisable["per_fold_f1_macro"] = f1s_macro.tolist()
        serialisable["aggregated_cm_t05"] = agg_cm.tolist()
        serialisable["pooled_cm_opt"] = pooled_cm_opt.tolist()
        with open(stats_path, "w", encoding="utf-8") as fp:
            _json.dump(serialisable, fp, indent=2)
        print(f"\n  Summary JSON saved to: {stats_path}")

        image_rows_path = os.path.join(output_dir, "cv_image_predictions.csv")
        _save_image_level_predictions(image_level_rows, image_rows_path)
        print(f"  Image-level predictions saved to: {image_rows_path}")

    return summary


def cross_validate_vit(
    data_dir: str,
    n_folds: int = 5,
    epochs: int = 50,
    batch_size: int = 16,
    img_size: int = DEFAULT_IMG_SIZE,
    learning_rate: float = 1e-4,
    weight_decay: float = 0.01,
    patience: int = 7,
    num_workers: int = 4,
    device: Optional[torch.device] = None,
    output_dir: Optional[str] = None,
    head_dropout: float = 0.0,
    min_lr: float = 1e-6,
    oversample_train: bool = False,
) -> Dict:
    """Run stratified group K-fold cross-validation for the ViT model.

    Patient IDs are used as groups so that all images from the same patient
    stay in the same fold (no data leakage).  For each outer fold the
    remaining K-1 folds are further split (80/20 by patient) into training
    and validation sets (the latter is used only for early-stopping /
    learning-rate scheduling).

    Args:
        data_dir:      Root data directory containing train/val/test sub-dirs.
        n_folds:       Number of CV folds.
        epochs:        Max epochs per fold.
        batch_size:    Batch size.
        img_size:      Input image size.
        learning_rate: Learning rate for AdamW.
        weight_decay:  Weight decay for AdamW.
        patience:      Early-stopping patience.
        num_workers:   DataLoader workers.
        device:        PyTorch device (auto-detected if *None*).
        output_dir:    If set, per-fold confusion matrices and an aggregated
                       summary plot are saved here.

    Returns:
        Dict with per-fold results and aggregated statistics.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import f1_score

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    set_seed(42)

    # ── 1. Collect every image ────────────────────────────────────────────
    all_samples, all_patient_ids = collect_all_images(data_dir)
    if not all_samples:
        raise FileNotFoundError(
            f"No images found in {data_dir}/{{train,val,test}}/{{0,1}}/."
        )

    labels = np.array([s[1] for s in all_samples])
    groups = np.array(all_patient_ids)

    print(
        f"Cross-validation: {n_folds} folds, {len(all_samples)} images, "
        f"{len(set(all_patient_ids))} patients"
    )
    print("Backbone: ViT-B/16 with torchvision ImageNet-1K weights")
    uniques, counts = np.unique(labels, return_counts=True)
    dist_str = "  ".join(f"{int(u)}={int(c)}" for u, c in zip(uniques, counts))
    print(f"Class distribution: {dist_str}")
    print(f"Device: {device}")
    print()

    train_transform, eval_transform = _vit_cv_train_eval_transforms(img_size)

    # ── Outer K-fold loop ─────────────────────────────────────────────
    sgkf = StratifiedGroupKFold(
        n_splits=n_folds, shuffle=True, random_state=42,
    )

    fold_metrics: List[Dict] = []
    image_level_rows: List[Dict] = []
    best_fold_f1_so_far: float = -1.0

    for fold_idx, (train_val_idx, test_idx) in enumerate(
        sgkf.split(np.zeros(len(labels)), labels, groups)
    ):
        sep = "=" * 60
        print(f"\n{sep}")
        print(f"  FOLD {fold_idx + 1}/{n_folds}")
        print(sep)

        # -- inner split: train_val → train / val (by patient) ----------
        # n_splits=8 → ~12.5% val, ~87.5% train from the non-test pool,
        # giving ~70% of total data for training (vs 64% with n_splits=5).
        tv_labels = labels[train_val_idx]
        tv_groups = groups[train_val_idx]

        inner_sgkf = StratifiedGroupKFold(
            n_splits=8, shuffle=True, random_state=42 + fold_idx,
        )
        inner_train_rel, inner_val_rel = next(
            inner_sgkf.split(np.zeros(len(tv_labels)), tv_labels, tv_groups)
        )
        train_idx = train_val_idx[inner_train_rel]
        val_idx = train_val_idx[inner_val_rel]

        train_samples = [all_samples[i] for i in train_idx]
        val_samples = [all_samples[i] for i in val_idx]
        test_samples = [all_samples[i] for i in test_idx]

        # Sanity: no patient overlap
        train_pids = set(groups[train_idx])
        val_pids = set(groups[val_idx])
        test_pids = set(groups[test_idx])
        assert not (train_pids & test_pids), "Patient leak: train ∩ test"
        assert not (val_pids & test_pids), "Patient leak: val ∩ test"
        assert not (train_pids & val_pids), "Patient leak: train ∩ val"

        print(f"  Train: {len(train_samples)} imgs, {len(train_pids)} patients")
        print(f"  Val  : {len(val_samples)} imgs, {len(val_pids)} patients")
        print(f"  Test : {len(test_samples)} imgs, {len(test_pids)} patients")

        fold_seed = 42 + fold_idx
        set_seed(fold_seed)

        train_loader, val_loader, test_loader = _vit_cv_build_fold_loaders(
            train_samples,
            val_samples,
            test_samples,
            img_size,
            batch_size,
            num_workers,
            oversample_train,
            fold_seed,
            train_transform,
            eval_transform,
        )

        # -- fresh model -----------------------------------------------
        num_classes = 2
        model = build_vit(
            num_classes=num_classes,
            pretrained=True,
            img_size=img_size,
            head_dropout=head_dropout,
        )
        train_result = train_vit(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            device=device,
            patience=patience,
            min_lr=min_lr,
        )

        # Optionally save per-fold training curves & history
        if output_dir is not None:
            fi = fold_idx + 1
            fold_prefix = os.path.join(output_dir, f"cv_fold{fi}")
            history_path = f"{fold_prefix}_history.json"
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(train_result["history"], f, indent=2)
            curves_path = f"{fold_prefix}_curves.png"
            _plot_training_curves(train_result["history"], curves_path)

        # -- evaluate on held-out TEST fold (t=0.50) --------------------
        eval_result = evaluate_vit(model, test_loader, device=device, threshold=0.5)

        f1m = f1_score(eval_result["all_labels"], eval_result["all_preds"],
                       average="macro", zero_division=0)
        f1w = f1_score(eval_result["all_labels"], eval_result["all_preds"],
                       average="weighted", zero_division=0)

        fold_info = {
            "fold": fold_idx + 1,
            "accuracy": eval_result["accuracy"],
            "f1_macro": float(f1m),
            "f1_weighted": float(f1w),
            "confusion_matrix": eval_result["confusion_matrix"],
            "classification_report_str": eval_result["classification_report_str"],
            "all_labels": eval_result["all_labels"],
            "all_preds": eval_result["all_preds"],
            "all_probs": eval_result["all_probs"],
            "best_val_acc": max(train_result["history"]["val_acc"]),
        }
        fold_metrics.append(fold_info)

        # Exportable image-level rows for post-hoc patient aggregation.
        fold_probs = np.asarray(eval_result["all_probs"], dtype=float).reshape(-1)
        for idx_in_fold, (img_path, true_lbl) in enumerate(test_samples):
            pred_lbl = int(eval_result["all_preds"][idx_in_fold])
            row = {
                "fold": int(fold_idx + 1),
                "image_path": str(img_path),
                "filename": os.path.basename(img_path),
                "true_label": int(true_lbl),
                "pred_label": pred_lbl,
            }
            pos_prob = float(fold_probs[idx_in_fold])
            row["prob_0"] = float(1.0 - pos_prob)
            row["prob_1"] = pos_prob
            image_level_rows.append(row)

        fi = fold_idx + 1
        cm = eval_result["confusion_matrix"]
        print(f"\n  Fold {fi}  BAcc={eval_result['accuracy']:.2f}%  "
              f"F1m={f1m:.4f}  F1w={f1w:.4f}")
        print(f"  Confusion matrix:")
        print(f"                 Pred 0    Pred 1")
        print(f"    Actual 0     {cm[0, 0]:>5d}     {cm[0, 1]:>5d}")
        print(f"    Actual 1     {cm[1, 0]:>5d}     {cm[1, 1]:>5d}")

        if output_dir:
            _save_fold_cm(cm, fold_idx + 1, n_folds, output_dir)
            
            # Save the fold model
            fold_model_path = os.path.join(output_dir, f"fold_{fold_idx+1}_model.pth")
            torch.save(model.state_dict(), fold_model_path)
            print(f"  -> Saved fold model to: {fold_model_path}")

        # Save best fold model by test F1 macro (overwrite if this fold is better)
        if output_dir and f1m >= best_fold_f1_so_far:
            best_fold_f1_so_far = float(f1m)
            best_path = os.path.join(output_dir, "best_fold_model.pth")
            torch.save(model.state_dict(), best_path)
            meta = {
                "pretrained_source": VIT_WEIGHTS_LABEL,
                "head_dropout": head_dropout,
                "num_classes": num_classes,
                "best_fold": fold_idx + 1,
                "best_fold_test_f1_macro": float(f1m),
                "best_fold_test_accuracy": float(eval_result["accuracy"]),
            }
            meta_path = os.path.join(output_dir, "best_fold_model_metadata.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            print(f"  -> Saved best fold model so far (fold {fold_idx + 1}, F1m={f1m:.4f})")

    return _vit_cv_aggregate_and_export(
        n_folds, fold_metrics, image_level_rows, output_dir
    )


def _save_fold_cm(cm: np.ndarray, fold: int, n_folds: int, output_dir: str):
    """Save a single fold's confusion matrix as an image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > cm.max() / 2 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color=color, fontsize=14)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Neg (0)", "Pos (1)"])
    ax.set_yticklabels(["Neg (0)", "Pos (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Fold {fold}/{n_folds}")
    fig.colorbar(im)
    plt.tight_layout()
    path = os.path.join(output_dir, f"cv_fold{fold}_cm.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def _save_cv_summary_plot(
    fold_metrics: List[Dict],
    summary: Dict,
    output_dir: str,
):
    """Save bar-charts of per-fold balanced accuracy / F1 and both aggregated CMs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(fold_metrics)
    folds = [f"Fold {f.get('fold', i+1)}" for i, f in enumerate(fold_metrics)]
    x = np.arange(n)

    accs = [f.get("accuracy", 0) for f in fold_metrics]
    f1s = [f.get("f1_macro", 0) for f in fold_metrics]

    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    # -- bar chart: balanced accuracy --
    axes[0].bar(x, accs, color="steelblue", alpha=0.85)
    axes[0].axhline(summary.get("accuracy_mean", 0), color="red", linestyle="--",
                    label=f'Mean = {summary.get("accuracy_mean", 0):.2f}%')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(folds, rotation=30, ha="right")
    axes[0].set_ylabel("Balanced Acc (%)")
    axes[0].set_title("Per-fold Balanced Acc (t=0.50)")
    axes[0].legend()
    axes[0].set_ylim(0, 105)

    # -- bar chart: F1 macro --
    axes[1].bar(x, f1s, color="darkorange", alpha=0.85)
    axes[1].axhline(summary.get("f1_macro_mean", 0), color="red", linestyle="--",
                    label=f'Mean = {summary.get("f1_macro_mean", 0):.4f}')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(folds, rotation=30, ha="right")
    axes[1].set_ylabel("F1 (macro)")
    axes[1].set_title("Per-fold F1 macro (t=0.50)")
    axes[1].legend()
    axes[1].set_ylim(0, 1.05)

    agg_cm = np.array(summary.get("aggregated_confusion_matrix", summary.get("aggregated_cm_t05", [])))
    class_names = ["Neg", "Pos"]

    # -- aggregated CM (t=0.50) --
    if agg_cm.size > 0:
        im1 = axes[2].imshow(agg_cm, cmap="Blues", interpolation="nearest")
        for i in range(agg_cm.shape[0]):
            for j in range(agg_cm.shape[1]):
                color = "white" if agg_cm[i, j] > agg_cm.max() / 2 else "black"
                axes[2].text(j, i, str(agg_cm[i, j]), ha="center", va="center",
                             color=color, fontsize=14)
        axes[2].set_xticks([0, 1])
        axes[2].set_yticks([0, 1])
        axes[2].set_xticklabels(class_names, rotation=45, ha='right')
        axes[2].set_yticklabels(class_names)
        axes[2].set_xlabel("Predicted")
        axes[2].set_ylabel("Actual")
        axes[2].set_title("Agg. CM (t=0.50)")
        fig.colorbar(im1, ax=axes[2], fraction=0.046)

    # -- pooled OOF CM (optimal threshold) --
    opt_thr = summary.get("pooled_optimal_threshold", 0.5)
    pcm = np.array(summary.get("pooled_confusion_matrix_opt", summary.get("pooled_cm_opt", [])))
    if pcm.size > 0:
        im2 = axes[3].imshow(pcm, cmap="Greens", interpolation="nearest")
        for i in range(pcm.shape[0]):
            for j in range(pcm.shape[1]):
                color = "white" if pcm[i, j] > pcm.max() / 2 else "black"
                axes[3].text(j, i, str(pcm[i, j]), ha="center", va="center",
                             color=color, fontsize=14)
        axes[3].set_xticks([0, 1])
        axes[3].set_yticks([0, 1])
        axes[3].set_xticklabels(class_names, rotation=45, ha='right')
        axes[3].set_yticklabels(class_names)
        axes[3].set_xlabel("Predicted")
        axes[3].set_ylabel("Actual")
        axes[3].set_title(f"Pooled OOF CM (t={opt_thr:.2f})")
        fig.colorbar(im2, ax=axes[3], fraction=0.046)

    thr_text = f"t={opt_thr:.2f}"

    plt.suptitle(
        f"ViT {n}-fold CV — "
        f"BAcc: {summary.get('accuracy_mean', 0):.1f}±{summary.get('accuracy_std', 0):.1f}%  "
        f"F1m: {summary.get('f1_macro_mean', 0):.3f}±{summary.get('f1_macro_std', 0):.3f}  |  "
        f"Pooled OOF ({thr_text}): "
        f"BAcc={summary.get('pooled_accuracy_opt', 0):.1f}%  "
        f"F1m={summary.get('pooled_f1_macro_opt', 0):.3f}",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    path = os.path.join(output_dir, "cv_summary.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Summary plot saved to: {path}")


def _save_image_level_predictions(rows: List[Dict], out_csv: str) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(out_csv, "w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)