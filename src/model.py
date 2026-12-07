"""Custom three-block CNN, with no pretrained weights."""
import tensorflow as tf
from src.augmentation import build_augmentation
from config import SEED

def build_model(learning_rate: float = 0.001, seed: int = SEED) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(seed)
    layers = tf.keras.layers
    inputs = layers.Input((32, 32, 3), name="raw_rgb_pixels")
    x = layers.Rescaling(1 / 255, name="normalize_once")(inputs)
    x = build_augmentation(seed)(x)
    for index, (filters, dropout) in enumerate(((32, .15), (64, .20), (128, .25)), 1):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal",
                          kernel_regularizer=tf.keras.regularizers.l2(1e-4), name=f"conv_{index}")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(dropout)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal",
                     kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(.40)(x)
    outputs = layers.Dense(10, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name="CIFAR10_Custom_CNN")
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
