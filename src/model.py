"""
model.py
CNN architecture for FER2013 emotion classification (7 classes, 48x48
grayscale input). A moderately deep VGG-style stack with batch norm
and dropout, sized to train reasonably fast on a single GPU/CPU while
still having enough capacity to push past the ~55-60% accuracy ceiling
that's typical for FER2013 without heavier augmentation or ensembling.
"""

from tensorflow.keras import layers, models, regularizers


def build_emotion_cnn_light(input_shape=(48, 48, 1), num_classes=7, l2_reg=1e-4):
    """
    Smaller/faster variant of build_emotion_cnn, intended for CPU-only
    training environments (e.g. no GPU available). Same overall design
    (conv blocks -> dense head, batch norm + dropout) but roughly a
    third of the filters/params, which cuts training time substantially
    at some cost to ceiling accuracy.
    """
    reg = regularizers.l2(l2_reg)
    model = models.Sequential(name="emotion_cnn_light")

    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    model.add(layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(128, kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


def build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7, l2_reg=1e-4):
    reg = regularizers.l2(l2_reg)

    model = models.Sequential(name="emotion_cnn")

    # Block 1
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 2
    model.add(layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))

    # Block 3
    model.add(layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.3))

    # Classifier head
    model.add(layers.Flatten())
    model.add(layers.Dense(256, kernel_regularizer=reg))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model
