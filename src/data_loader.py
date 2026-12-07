"""Official CIFAR-10 loader and reproducible, stratified validation split."""
import json
from functools import lru_cache
import numpy as np
from sklearn.model_selection import train_test_split
from config import CLASSES, RESULTS, SEED, ensure_directories
from src.preprocessing import validate_arrays

def split_indices(labels: np.ndarray, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    return train_test_split(np.arange(len(labels)), test_size=0.1, random_state=seed, stratify=labels.reshape(-1))

@lru_cache(maxsize=2)
def load_data(seed: int = SEED) -> dict:
    import tensorflow as tf
    ensure_directories()
    (images, labels), (test_images, test_labels) = tf.keras.datasets.cifar10.load_data()
    labels, test_labels = labels.ravel(), test_labels.ravel()
    train_idx, val_idx = split_indices(labels, seed)
    data = {"train": (images[train_idx], labels[train_idx]), "validation": (images[val_idx], labels[val_idx]),
            "test": (test_images, test_labels), "train_indices": train_idx, "validation_indices": val_idx, "seed": seed}
    for split in ("train", "validation", "test"):
        validate_arrays(*data[split])
    return data

def save_dataset_info(data: dict) -> None:
    info = {"total_images": 60000, "image_dimensions": [32, 32], "colour_channels": 3,
            "classes": list(CLASSES), "source": "https://www.cs.toronto.edu/~kriz/cifar.html",
            "seed": data["seed"], "splits": {name: {"count": len(data[name][0]),
            "class_distribution": dict(zip(CLASSES, np.bincount(data[name][1], minlength=10).tolist()))}
            for name in ("train", "validation", "test")}}
    (RESULTS / "dataset_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

def make_dataset(images: np.ndarray, labels: np.ndarray, batch_size: int = 64,
                 training: bool = False, seed: int = SEED):
    import tensorflow as tf
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    if training:
        dataset = dataset.shuffle(min(len(images), 10000), seed=seed, reshuffle_each_iteration=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
