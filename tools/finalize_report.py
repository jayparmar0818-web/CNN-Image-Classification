"""Build a delivery report from measured artifacts, never assumed results."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import numpy as np
import pandas as pd

def main():
    run = json.loads((config.RESULTS / "training_run.json").read_text(encoding="utf-8"))
    metrics = json.loads((config.RESULTS / "metrics.json").read_text(encoding="utf-8"))
    if run["status"] != "completed" or run["completed_epochs"] < 10 or run["smoke"]:
        raise ValueError("Only completed final experiments may generate the delivery report.")
    root = ElementTree.parse(config.RESULTS / "pytest.xml").getroot()
    suites = root.findall("testsuite") if root.tag != "testsuite" else [root]
    counts = {key: sum(int(suite.attrib.get(key, 0)) for suite in suites) for key in ("tests", "failures", "errors", "skipped")}
    table = "| Measurement | Actual result |\n|---|---|\n"
    values = {
        "Test accuracy": f"{metrics['test_accuracy']:.4%}", "Test loss": f"{metrics['test_loss']:.6f}",
        "Macro precision": f"{metrics['macro_precision']:.6f}", "Macro recall": f"{metrics['macro_recall']:.6f}",
        "Macro F1": f"{metrics['macro_f1']:.6f}", "Weighted F1": f"{metrics['weighted_f1']:.6f}",
        "Top-three accuracy": f"{metrics['top_3_accuracy']:.4%}", "Completed epochs": run["completed_epochs"],
        "Best validation epoch": run["best_validation_epoch"], "Parameters": f"{run['parameter_count']:,}",
        "Training duration": f"{run['duration_seconds']:.2f} seconds ({run['duration_seconds']/60:.2f} minutes)",
        "Early stopping triggered": run["early_stopped"], "Automated tests": str(counts),
    }
    table += "\n".join(f"| {key} | {value} |" for key, value in values.items())
    matrix = np.load(config.RESULTS / "confusion_matrix.npy").copy()
    np.fill_diagonal(matrix, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(matrix.ravel())[-5:][::-1], matrix.shape))[0]
    errors = "\n".join(f"- Actual {config.CLASSES[i]} → predicted {config.CLASSES[j]}: {int(matrix[i,j])} images." for i,j in pairs)
    target = "The measured test accuracy meets the approximately 70% lower target." if metrics["test_accuracy"] >= .70 else "The measured test accuracy is below the approximately 70% target; this shortfall is retained honestly."
    history = pd.read_csv(config.RESULTS / "training_history.csv")
    trajectory = (f"Best validation loss in the first ten epochs: {history.iloc[:10].val_loss.min():.4f}; "
                  f"best across the full run: {history.val_loss.min():.4f}. "
                  f"Best validation accuracy: {history.val_accuracy.max():.2%}. "
                  f"Final training minus validation accuracy: {history.accuracy.iloc[-1] - history.val_accuracy.iloc[-1]:.2%}. "
                  f"The learning rate changed from {history.learning_rate.iloc[0]:.6f} to {history.learning_rate.iloc[-1]:.6f}. "
                  "These are within-run observations; no controlled augmentation/dropout ablation or independent architecture-tuning experiment was performed.")
    measured = f"\n## Measured final experiment\n\n{table}\n\n{target}\n\n{trajectory}\n\n### Largest observed test confusions\n\n{errors}\n\nThese observations describe the final test evaluation and were not used to tune the model.\n"
    for path in (config.ROOT / "README.md", config.ROOT / "docs" / "PROJECT_REPORT.md"):
        original = path.read_text(encoding="utf-8").split("\n## Measured final experiment")[0]
        path.write_text(original.rstrip() + "\n" + measured, encoding="utf-8")
    files = "\n".join(f"- `{path.relative_to(config.ROOT)}`" for directory in (config.MODELS, config.RESULTS) for path in sorted(directory.iterdir()) if path.is_file())
    delivery = f"# Final delivery report\n\nProject: `{config.ROOT}`\n\n{table}\n\n{target}\n\n## Completed features\n\nCustom three-block CNN, stratified CIFAR-10 preparation, training-only augmentation, regularization, minimum-aware stopping, checkpoints, full metrics and visualizations, robust image prediction, seven-section dashboard, educational notebook, tests and academic documentation.\n\n## Generated files\n\n{files}\n\n## Reproduction\n\nUse the commands in README.md with the locked project environment. Archive existing models/results before intentional retraining. Training: `python train.py --epochs 40 --batch-size 64 --seed 42`; evaluation: `python evaluate.py`; dashboard: `python -m streamlit run app.py`; tests: `python -m pytest -q`.\n\n## Limitations\n\nNative Windows CPU execution, ten closed classes at low resolution, uncalibrated confidence and hardware-dependent floating-point reproducibility. Exact interrupted-run continuation is not implemented; checkpoints are preserved and a full rerun is documented.\n\nSee `docs/REQUIREMENTS.md` for the assignment map and `results/verification.json` for confirmed checks and any remaining unverified requirements.\n"
    (config.RESULTS / "DELIVERY_REPORT.md").write_text(delivery, encoding="utf-8")
    print(table)

if __name__ == "__main__":
    main()
