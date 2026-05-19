"""Skin classifier model: MobileNetV2 transfer-learning head over 7 facial conditions.

We deliberately keep the architecture small. With a modest curated dataset
(low thousands of images), a frozen ImageNet-pretrained backbone + a tiny
classifier head generalizes far better than training a CNN from scratch.
"""
from __future__ import annotations

from typing import List

import numpy as np

# Lazy imports so test harnesses that don't have TF installed can still import
# this module's constants (CLASS_NAMES, IMG_SIZE).
IMG_SIZE = (224, 224)

CLASS_NAMES: List[str] = [
    "acne",
    "eczema",
    "psoriasis",
    "melasma",
    "seborrheic_dermatitis",
    "contact_dermatitis",
    "vitiligo",
]


def build_model(num_classes: int = len(CLASS_NAMES)):
    """Build a transfer-learning classifier on MobileNetV2.

    Stages 1 and 2 of training:
        1. Train only the classifier head (backbone frozen).  ~5 epochs
        2. Optionally unfreeze the top N layers and fine-tune at a lower LR.

    The training script handles stage 1; stage 2 is left as an exercise to
    avoid overfitting on small datasets.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    base = keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(*IMG_SIZE, 3),
    )
    base.trainable = False

    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs, name="skin_classifier")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_proba(model, img_array: np.ndarray) -> np.ndarray:
    """Run a single image through the model and return per-class probabilities.

    `img_array` is expected to be HxWx3 uint8 (or float in 0-255). It will be
    resized + batched + scaled inside this function.
    """
    from tensorflow import image as tf_image

    if img_array.ndim != 3 or img_array.shape[2] != 3:
        raise ValueError(f"expected HxWx3 image, got shape {img_array.shape}")

    img = tf_image.resize(img_array, IMG_SIZE).numpy()
    batch = np.expand_dims(img, 0).astype("float32")
    probs = model.predict(batch, verbose=0)[0]
    return probs


class StubClassifier:
    """A tiny stand-in used when no trained model is available.

    Returns a uniform distribution. Lets the rest of the app (UI, RAG layer)
    run end-to-end on a fresh checkout without a trained `.keras` file.
    """

    def predict(self, batch, verbose: int = 0):
        n = len(CLASS_NAMES)
        return np.full((batch.shape[0], n), 1.0 / n, dtype="float32")
