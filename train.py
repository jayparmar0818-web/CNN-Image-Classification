"""Train the real CIFAR-10 CNN; smoke artifacts are isolated under smoke/."""
import argparse
import json
import time
import config
import numpy as np
import pandas as pd
import tensorflow as tf
from src.data_loader import load_data, make_dataset, save_dataset_info
from src.model import build_model
from src.visualization import image_grid, augmentation_plot, training_plots

class LearningRateLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["learning_rate"] = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))

def make_callbacks(directory, minimum_epochs=10):
    """Epochs are zero based: monitoring starts at epoch 10 for final runs."""
    directory.mkdir(parents=True, exist_ok=True)
    return [LearningRateLogger(),
        tf.keras.callbacks.ModelCheckpoint(str(directory / "best_model.keras"), monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, start_from_epoch=minimum_epochs - 1, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=.5, patience=3, min_lr=1e-6),
        tf.keras.callbacks.CSVLogger(str(directory / "epoch_log.csv"))]

def run_training(epochs=40, batch_size=64, seed=42, learning_rate=.001, smoke=False) -> dict:
    if epochs < (1 if smoke else 10) or batch_size < 1 or learning_rate <= 0:
        raise ValueError("Final training requires at least 10 epochs, positive batch size and learning rate.")
    config.ensure_directories()
    tf.keras.utils.set_random_seed(seed)
    model_dir = config.ROOT / "smoke" / "models" if smoke else config.MODELS
    result_dir = config.ROOT / "smoke" / "results" if smoke else config.RESULTS
    model_dir.mkdir(parents=True, exist_ok=True); result_dir.mkdir(parents=True, exist_ok=True)
    if (model_dir / "best_model.keras").exists():
        raise FileExistsError(f"Existing run found in {model_dir}. Archive it before rerunning to preserve evidence.")
    data = load_data(seed)
    if not smoke:
        save_dataset_info(data)
        image_grid(*data["train"], result_dir / "dataset_samples.png")
        augmentation_plot(data["train"][0], result_dir / "data_augmentation.png")
        np.savez(result_dir / "split_indices.npz", train=data["train_indices"], validation=data["validation_indices"])
    model = build_model(learning_rate, seed)
    lines = []
    model.summary(print_fn=lambda line: lines.append(line))
    (result_dir / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    train_x, train_y = data["train"]
    val_x, val_y = data["validation"]
    if smoke:
        train_x, train_y, val_x, val_y = train_x[:256], train_y[:256], val_x[:128], val_y[:128]
    metadata = {"status": "running", "smoke": smoke, "requested_epochs": epochs, "seed": seed,
                "batch_size": batch_size, "initial_learning_rate": learning_rate, "parameter_count": model.count_params(),
                "tensorflow_version": tf.__version__, "gpu_devices": [d.name for d in tf.config.list_physical_devices("GPU")]}
    metadata_path = result_dir / "training_run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    started = time.perf_counter()
    try:
        history = model.fit(make_dataset(train_x, train_y, batch_size, True, seed),
            validation_data=make_dataset(val_x, val_y, batch_size), epochs=epochs,
            callbacks=make_callbacks(model_dir, 1 if smoke else 10), verbose=2)
        frame = pd.DataFrame(history.history)
        frame.insert(0, "epoch", np.arange(1, len(frame) + 1))
        frame.to_csv(result_dir / "training_history.csv", index=False)
        # Checkpoint tracks ALL epochs, including those before early-stop monitoring.
        best = tf.keras.models.load_model(model_dir / "best_model.keras")
        best.save(model_dir / "final_model.keras")
        metadata.update(status="completed", completed_epochs=len(frame), best_validation_epoch=int(frame.val_loss.idxmin()) + 1,
                        duration_seconds=time.perf_counter() - started, early_stopped=len(frame) < epochs,
                        best_validation_loss=float(frame.val_loss.min()))
        training_plots(frame, result_dir)
    except BaseException as error:
        metadata.update(status="interrupted", duration_seconds=time.perf_counter() - started, error=str(error))
        log = model_dir / "epoch_log.csv"
        metadata["completed_epochs"] = len(pd.read_csv(log)) if log.exists() else 0
        raise
    finally:
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        print(json.dumps(run_training(args.epochs, args.batch_size, args.seed, args.learning_rate, args.smoke), indent=2))
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))

if __name__ == "__main__":
    main()
