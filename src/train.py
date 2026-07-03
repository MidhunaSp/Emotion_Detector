"""
train.py
Trains the emotion CNN on FER2013 with:
  - class-weighted loss to handle the ~16:1 class imbalance
  - data augmentation (mirrors real-world webcam variation)
  - early stopping + LR reduction on plateau
  - checkpointing of the best model

Usage:
    python src/train.py --epochs 60 --batch_size 64 --patience 8
"""

import argparse
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

sys.path.append(os.path.dirname(__file__))
from data_loader import load_fer2013, get_class_weights, class_distribution, EMOTIONS
from model import build_emotion_cnn


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", default="data/fer2013.csv")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8, help="early stopping patience")
    p.add_argument("--output", default="models/emotion_model.h5")
    p.add_argument("--no_class_weights", action="store_true",
                    help="disable class weighting (for comparison runs)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    print("Loading FER2013...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_fer2013(args.csv_path)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print("\nTraining class distribution:")
    class_distribution(y_train)

    class_weights = None if args.no_class_weights else get_class_weights(y_train)
    if class_weights:
        print("\nClass weights (balanced):")
        for c, w in sorted(class_weights.items()):
            print(f"  {EMOTIONS[c]:10s}: {w:.3f}")

    # Mild augmentation - FER2013 faces are already tightly cropped,
    # so aggressive augmentation tends to hurt more than help.
    train_datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
    )
    train_gen = train_datagen.flow(X_train, y_train, batch_size=args.batch_size)

    model = build_emotion_cnn()
    model.compile(
        optimizer=Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=args.patience,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3,
                           min_lr=1e-6, verbose=1),
        ModelCheckpoint(args.output, monitor="val_accuracy",
                         save_best_only=True, verbose=1),
    ]

    steps_per_epoch = len(X_train) // args.batch_size

    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=callbacks,
    )

    print("\nEvaluating on held-out test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc:.4f}  |  Test loss: {test_loss:.4f}")

    # Per-class report (this is where you'll see whether Fear/Disgust
    # improved from the class weighting)
    from sklearn.metrics import classification_report
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    print(classification_report(y_test, y_pred, target_names=list(EMOTIONS.values())))

    np.save(args.output.replace(".h5", "_history.npy"), history.history)
    print(f"\nModel saved to {args.output}")


if __name__ == "__main__":
    main()
