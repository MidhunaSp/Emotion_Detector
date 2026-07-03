"""
data_loader.py
Loads and preprocesses the FER2013 dataset.

Expected input: fer2013.csv downloaded from Kaggle
(https://www.kaggle.com/datasets/msambare/fer2013 or the original
Kaggle "Challenges in Representation Learning: Facial Expression
Recognition Challenge" dataset), placed at data/fer2013.csv.

The CSV has 3 columns: emotion, pixels, Usage
  - emotion: integer label 0-6
  - pixels: space-separated 48x48 = 2304 grayscale pixel values
  - Usage: "Training", "PublicTest", or "PrivateTest"
"""

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_class_weight

EMOTIONS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

IMG_SIZE = 48


def load_fer2013(csv_path="data/fer2013.csv"):
    """Load FER2013 csv and split into train/val/test arrays."""
    df = pd.read_csv(csv_path)

    def to_pixel_array(pixel_str):
        return np.array(pixel_str.split(), dtype="float32").reshape(IMG_SIZE, IMG_SIZE, 1)

    X = np.stack(df["pixels"].apply(to_pixel_array).values)
    y = df["emotion"].values.astype("int64")
    usage = df["Usage"].values

    X_train = X[usage == "Training"]
    y_train = y[usage == "Training"]
    X_val = X[usage == "PublicTest"]
    y_val = y[usage == "PublicTest"]
    X_test = X[usage == "PrivateTest"]
    y_test = y[usage == "PrivateTest"]

    # Normalize to [0, 1]
    X_train = X_train / 255.0
    X_val = X_val / 255.0
    X_test = X_test / 255.0

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def get_class_weights(y_train):
    """
    Compute balanced class weights to counter FER2013's severe class
    imbalance (Disgust has ~16x fewer samples than Happy).
    Returns a dict usable directly in model.fit(class_weight=...).
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    return {int(c): float(w) for c, w in zip(classes, weights)}


def class_distribution(y):
    """Print class counts, useful for verifying the imbalance."""
    unique, counts = np.unique(y, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"{EMOTIONS[u]:10s}: {c}")
    ratio = counts.max() / counts.min()
    print(f"\nImbalance ratio (largest:smallest) = {ratio:.1f}:1")
