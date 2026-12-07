"""One final evaluation against the untouched official CIFAR-10 test split."""
import json
import config
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support, top_k_accuracy_score
from src.data_loader import load_data, make_dataset
from src.visualization import confusion_plot, class_performance, image_grid

def run_evaluation() -> dict:
    run_path = config.RESULTS / "training_run.json"
    if not run_path.exists():
        raise FileNotFoundError("Training metadata missing. Run python train.py first.")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("status") != "completed" or run.get("smoke") or run.get("completed_epochs", 0) < 10:
        raise ValueError("Final evaluation requires a completed non-smoke run of at least 10 epochs.")
    model = tf.keras.models.load_model(config.BEST_MODEL)
    images, labels = load_data(run["seed"])["test"]
    loss, accuracy = model.evaluate(make_dataset(images, labels), verbose=2)
    probabilities = model.predict(make_dataset(images, labels).map(lambda x, y: x), verbose=0)
    predicted = probabilities.argmax(axis=1)
    report = classification_report(labels, predicted, labels=list(range(10)), target_names=config.CLASSES, output_dict=True, zero_division=0)
    report_text = classification_report(labels, predicted, labels=list(range(10)), target_names=config.CLASSES, digits=4, zero_division=0)
    frame = pd.DataFrame({name: values for name, values in report.items() if isinstance(values, dict)}).T
    # Accuracy is a scalar, so do not broadcast it into precision/recall/support.
    frame.loc["accuracy"] = {"precision": np.nan, "recall": np.nan,
                             "f1-score": float(report["accuracy"]), "support": len(labels)}
    frame.to_csv(config.RESULTS / "classification_report.csv", index_label="class")
    (config.RESULTS / "classification_report.txt").write_text(report_text, encoding="utf-8")
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predicted, labels=list(range(10)), average="macro", zero_division=0)
    weighted = report["weighted avg"]["f1-score"]
    metrics = {"test_accuracy": float(accuracy), "test_loss": float(loss), "macro_precision": float(precision),
               "macro_recall": float(recall), "macro_f1": float(f1), "weighted_f1": float(weighted),
               "top_3_accuracy": float(top_k_accuracy_score(labels, probabilities, k=3, labels=list(range(10)))), "test_count": len(labels)}
    (config.RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    matrix = confusion_matrix(labels, predicted, labels=list(range(10)))
    np.save(config.RESULTS / "confusion_matrix.npy", matrix)
    confusion_plot(matrix, config.RESULTS / "confusion_matrix.png")
    confusion_plot(matrix, config.RESULTS / "confusion_matrix_normalized.png", True)
    class_performance(frame, config.RESULTS / "per_class_performance.png")
    for correct, name in ((True, "correct_predictions"), (False, "incorrect_predictions")):
        indices = np.flatnonzero((predicted == labels) == correct)[:20]
        image_grid(images[indices], labels[indices], config.RESULTS / f"{name}.png", predicted[indices], probabilities[indices], name.replace("_", " ").title())
    pd.DataFrame({"actual": labels, "predicted": predicted, "confidence": probabilities.max(axis=1)}).to_csv(config.RESULTS / "test_predictions.csv", index=False)
    return metrics

if __name__ == "__main__":
    try:
        print(json.dumps(run_evaluation(), indent=2))
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
