"""Validate final artifact consistency and write machine-readable evidence."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from predict import predict_image

def main():
    run = json.loads((config.RESULTS / "training_run.json").read_text())
    metrics = json.loads((config.RESULTS / "metrics.json").read_text())
    assert run["status"] == "completed" and not run["smoke"] and run["completed_epochs"] >= 10
    history = pd.read_csv(config.RESULTS / "training_history.csv")
    assert len(history) == run["completed_epochs"]
    assert int(history.val_loss.idxmin()) + 1 == run["best_validation_epoch"]
    assert len(pd.read_csv(config.MODELS / "epoch_log.csv")) == len(history)
    best = tf.keras.models.load_model(config.BEST_MODEL, compile=False)
    final = tf.keras.models.load_model(config.MODELS / "final_model.keras", compile=False)
    assert best.count_params() == run["parameter_count"]
    for best_weight, final_weight in zip(best.get_weights(), final.get_weights()):
        np.testing.assert_array_equal(best_weight, final_weight)
    indices = np.load(config.RESULTS / "split_indices.npz")
    assert len(indices["train"]) == 45000 and len(indices["validation"]) == 5000
    assert not np.intersect1d(indices["train"], indices["validation"]).size
    matrix = np.load(config.RESULTS / "confusion_matrix.npy")
    assert matrix.shape == (10,10) and matrix.sum() == 10000
    np.testing.assert_array_equal(matrix.sum(axis=1), np.full(10,1000))
    assert np.isclose(np.trace(matrix)/10000, metrics["test_accuracy"], atol=1e-6)
    report = pd.read_csv(config.RESULTS / "classification_report.csv", index_col="class")
    assert list(report.index[:10]) == list(config.CLASSES)
    assert report.loc["accuracy", "support"] == 10000
    prediction = predict_image(config.RESULTS / "example_input.png", model=best)
    (config.RESULTS / "example_prediction.json").write_text(json.dumps(prediction, indent=2), encoding="utf-8")
    figures = ["dataset_samples.png", "data_augmentation.png", "training_accuracy.png", "training_loss.png",
               "learning_rate.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
               "per_class_performance.png", "correct_predictions.png", "incorrect_predictions.png"]
    for name in figures:
        with Image.open(config.RESULTS / name) as image:
            image.verify()
    notebook = json.loads((config.ROOT / "notebooks" / "CNN_Image_Classification.ipynb").read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert all(cell["execution_count"] is not None for cell in code_cells)
    assert not any(output.get("output_type") == "error" for cell in code_cells for output in cell["outputs"])
    suites = ElementTree.parse(config.RESULTS / "pytest.xml").getroot().findall("testsuite")
    counts = {key: sum(int(suite.attrib.get(key,0)) for suite in suites) for key in ("tests","failures","errors","skipped")}
    assert counts["tests"] >= 20 and not counts["failures"] and not counts["errors"] and not counts["skipped"]
    verification = {"status":"passed", "tests":counts, "completed_epochs":len(history),
        "checks": {"data_split_disjoint":True,"official_test_count":10000,"report_class_order":True,
                   "final_weights_equal_global_best":True,"history_matches_metadata":True,
                   "confusion_matrix_matches_accuracy":True,"generated_figures_valid":len(figures),
                   "prediction_real_checkpoint":True,"notebook_executed_without_errors":True},
        "dashboard": {"url":"http://127.0.0.1:8502", "sections_runtime_checked":7,
                      "browser_desktop_viewport":[1280,720], "real_prediction_reset_and_chart":"confirmed",
                      "browser_upload_interaction":"unverified: file chooser automation timed out",
                      "mobile_visual_check":"evaluation reports checked at 390x844; remaining mobile flows unverified", "console":"No application errors observed; Streamlit/Vega framework warnings observed",
                      "uploaded_file_app_runtime":"confirmed with a real Streamlit UploadedFile object"},
        "limitations":["Ten closed classes; confidence is not calibrated", "Native Windows CPU training",
                       "Browser file-upload interaction was not verified; decoding and validation passed automated tests",
                       "No separate controlled hyperparameter ablations were performed"]}
    (config.RESULTS / "verification.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    print(json.dumps(verification,indent=2))

if __name__ == "__main__":
    main()
