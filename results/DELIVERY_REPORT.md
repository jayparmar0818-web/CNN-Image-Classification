# Final delivery report

Project: `C:\CNN-Image-Classification`

| Measurement | Actual result |
|---|---|
| Test accuracy | 79.3500% |
| Test loss | 0.708214 |
| Macro precision | 0.801855 |
| Macro recall | 0.793500 |
| Macro F1 | 0.790750 |
| Weighted F1 | 0.790750 |
| Top-three accuracy | 95.6300% |
| Completed epochs | 40 |
| Best validation epoch | 40 |
| Parameters | 622,282 |
| Training duration | 1042.98 seconds (17.38 minutes) |
| Early stopping triggered | False |
| Automated tests | {'tests': 21, 'failures': 0, 'errors': 0, 'skipped': 0} |

The measured test accuracy meets the approximately 70% lower target.

## Completed features

Custom three-block CNN, stratified CIFAR-10 preparation, training-only augmentation, regularization, minimum-aware stopping, checkpoints, full metrics and visualizations, robust image prediction, seven-section dashboard, educational notebook, tests and academic documentation.

## Generated files

- `models\best_model.keras`
- `models\epoch_log.csv`
- `models\final_model.keras`
- `results\classification_report.csv`
- `results\classification_report.txt`
- `results\confusion_matrix.npy`
- `results\confusion_matrix.png`
- `results\confusion_matrix_normalized.png`
- `results\correct_predictions.png`
- `results\data_augmentation.png`
- `results\dataset_info.json`
- `results\dataset_samples.png`
- `results\environment.json`
- `results\example_input.png`
- `results\example_prediction.json`
- `results\incorrect_predictions.png`
- `results\learning_rate.png`
- `results\metrics.json`
- `results\model_summary.txt`
- `results\per_class_performance.png`
- `results\pytest.xml`
- `results\split_indices.npz`
- `results\test_predictions.csv`
- `results\training_accuracy.png`
- `results\training_history.csv`
- `results\training_loss.png`
- `results\training_run.json`
- `results\verification.json`

## Reproduction

Use the commands in README.md with the locked project environment. Archive existing models/results before intentional retraining. Training: `python train.py --epochs 40 --batch-size 64 --seed 42`; evaluation: `python evaluate.py`; dashboard: `python -m streamlit run app.py`; tests: `python -m pytest -q`.

## Limitations

Native Windows CPU execution, ten closed classes at low resolution, uncalibrated confidence and hardware-dependent floating-point reproducibility. Exact interrupted-run continuation is not implemented; checkpoints are preserved and a full rerun is documented.

See `docs/REQUIREMENTS.md` for the assignment map and `results/verification.json` for confirmed checks and any remaining unverified requirements.
