"""
data_loader_images.py
Loads FER2013 when distributed as folders of images (train/<class>/*.jpg,
test/<class>/*.jpg) rather than the single fer2013.csv. This matches the
common Kaggle "archive.zip" repackaging of FER2013.

Carves a validation split out of the training set (stratified) since this
folder layout only ships train/test.
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

IMG_SIZE = 48

# Folder names -> canonical emotion index, matches original FER2013 ordering
CLASS_TO_IDX = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "sad": 4,
    "surprise": 5,
    "neutral": 6,
}
EMOTIONS = {v: k.capitalize() for k, v in CLASS_TO_IDX.items()}


def _load_split(root_dir):
    X, y = [], []
    for class_name, idx in CLASS_TO_IDX.items():
        class_dir = os.path.join(root_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            try:
                img = Image.open(fpath).convert("L").resize((IMG_SIZE, IMG_SIZE))
            except Exception:
                continue
            X.append(np.array(img, dtype="uint8"))
            y.append(idx)
    X = np.stack(X).astype("float32")[..., np.newaxis] / 255.0
    y = np.array(y, dtype="int64")
    return X, y


def load_fer2013_images(base_dir="data/fer2013_images", val_fraction=0.1, seed=42):
    train_dir = os.path.join(base_dir, "train")
    test_dir = os.path.join(base_dir, "test")

    X_full_train, y_full_train = _load_split(train_dir)
    X_test, y_test = _load_split(test_dir)

    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train, y_full_train,
        test_size=val_fraction, stratify=y_full_train, random_state=seed,
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_class_weights(y_train):
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def class_distribution(y):
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"{EMOTIONS[u]:10s}: {c}")
    ratio = counts.max() / counts.min()
    print(f"\nImbalance ratio (largest:smallest) = {ratio:.1f}:1")
