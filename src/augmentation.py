"""Conservative training-only transformations for natural images."""
import tensorflow as tf
from config import SEED

def build_augmentation(seed: int = SEED) -> tf.keras.Sequential:
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(15 / 360, seed=seed + 1),
        tf.keras.layers.RandomZoom(0.1, seed=seed + 2),
        tf.keras.layers.RandomTranslation(0.08, 0.08, seed=seed + 3),
        tf.keras.layers.RandomContrast(0.1, seed=seed + 4),
    ], name="training_augmentation")
