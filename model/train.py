"""Train the skin classifier on a folder-per-class dataset.

Expected layout under `--data`:

    sample_data/
        acne/*.jpg
        eczema/*.jpg
        psoriasis/*.jpg
        ...

Class folder names must match `classifier.CLASS_NAMES` (order doesn't matter,
the script reorders to match).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

from model.classifier import CLASS_NAMES, IMG_SIZE, build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="Path to dataset root (one folder per class).")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--output", default="model/skin_classifier.keras")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def make_dataset(data_dir: Path, batch_size: int, val_split: float, seed: int):
    """Build (train_ds, val_ds) image datasets with class names locked in."""
    train_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        class_names=CLASS_NAMES,
        label_mode="int",
    )
    val_ds = keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=IMG_SIZE,
        batch_size=batch_size,
        class_names=CLASS_NAMES,
        label_mode="int",
    )

    augment = keras.Sequential([
        keras.layers.RandomFlip("horizontal"),
        keras.layers.RandomRotation(0.05),
        keras.layers.RandomZoom(0.1),
        keras.layers.RandomContrast(0.1),
    ])
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)

    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    data_dir = Path(args.data)
    if not data_dir.is_dir():
        raise SystemExit(f"--data path is not a directory: {data_dir}")

    train_ds, val_ds = make_dataset(data_dir, args.batch_size, args.val_split, args.seed)

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
