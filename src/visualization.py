"""Headless, consistently labelled experiment figures."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay
from config import CLASSES

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

def finish(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)

def image_grid(images, labels, path: Path, predictions=None, probabilities=None, title="Dataset samples") -> None:
    count = min(20, len(images))
    fig, axes = plt.subplots(4, 5, figsize=(13, 9))
    fig.suptitle(title)
    for i, axis in enumerate(axes.flat):
        axis.axis("off")
        if i < count:
            axis.imshow(np.asarray(images[i], dtype=np.uint8))
            text = f"Actual: {CLASSES[int(labels[i])]}"
            if predictions is not None:
                text += f"\nPredicted: {CLASSES[int(predictions[i])]}"
            if probabilities is not None:
                text += f" ({float(np.max(probabilities[i])):.1%})"
            axis.set_title(text, fontsize=9)
    if not count:
        fig.text(.5, .5, "No examples in this category", ha="center")
    finish(fig, path)

def augmentation_plot(images, path: Path) -> None:
    from src.augmentation import build_augmentation
    originals = images[:5].astype("float32") / 255
    augmented = np.clip(build_augmentation()(originals, training=True).numpy(), 0, 1)
    fig, axes = plt.subplots(2, 5, figsize=(11, 5))
    for index in range(5):
        axes[0, index].imshow(originals[index]); axes[0, index].set_title("Original")
        axes[1, index].imshow(augmented[index]); axes[1, index].set_title("Augmented")
    for axis in axes.flat:
        axis.axis("off")
    finish(fig, path)

def training_plots(history: pd.DataFrame, directory: Path) -> None:
    for metric in ("accuracy", "loss"):
        fig, axis = plt.subplots(figsize=(9, 4))
        axis.plot(history.epoch, history[metric], label="Training")
        axis.plot(history.epoch, history[f"val_{metric}"], label="Validation")
        axis.set(xlabel="Completed epoch", ylabel=metric.title(), title=f"Training and validation {metric}")
        axis.legend(); finish(fig, directory / f"training_{metric}.png")
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.plot(history.epoch, history.learning_rate)
    axis.set(xlabel="Completed epoch", ylabel="Learning rate", title="Learning rate schedule")
    finish(fig, directory / "learning_rate.png")

def confusion_plot(matrix, path: Path, normalized: bool = False) -> None:
    values = matrix.astype(float)
    if normalized:
        values = np.divide(values, values.sum(axis=1, keepdims=True), out=np.zeros_like(values), where=values.sum(axis=1, keepdims=True) != 0)
    fig, axis = plt.subplots(figsize=(11, 9))
    ConfusionMatrixDisplay(values if normalized else matrix, display_labels=CLASSES).plot(
        ax=axis, cmap="Blues", xticks_rotation=45, values_format=".2f" if normalized else "d", colorbar=False)
    axis.set(xlabel="Predicted class", ylabel="Actual class", title="Confusion matrix" + (" (row normalized)" if normalized else ""))
    finish(fig, path)

def class_performance(report: pd.DataFrame, path: Path) -> None:
    axis = report.loc[list(CLASSES), ["precision", "recall", "f1-score"]].plot.bar(figsize=(12, 5), ylim=(0, 1))
    axis.set(ylabel="Score", xlabel="Class", title="Per-class performance")
    finish(axis.figure, path)
