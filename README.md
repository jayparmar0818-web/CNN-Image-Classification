# CNN Image Classification System

A custom TensorFlow/Keras CNN for CIFAR-10, with reproducible training, official test evaluation, image inference and a seven-section Streamlit dashboard. No pretrained weights or external classification APIs are used.

## Results at a glance

The included model completed 40 epochs and achieved **79.35% test accuracy** on all 10,000 official test images. Macro F1 is **0.79075**. Both trained `.keras` checkpoints, the executed notebook, reports and figures are included. The environment and downloadable dataset are excluded from Git; recreate the environment and let the Keras loader fetch the data when exploring dataset images.

![Training and validation accuracy](results/training_accuracy.png)

![Test confusion matrix with actual rows and predicted columns](results/confusion_matrix.png)

![Original and augmented CIFAR-10 images](results/data_augmentation.png)

## Problem and objectives

Learn ten image categories from small RGB images, explain convolutional learning and regularization, and measure generalization using precision, recall, F1 and confusion matrices. Report only measured results; saved smoke experiments are never assignment results.

## Features and architecture

- Stratified 45,000/5,000 training/validation split with seed 42; original 10,000 test images preserved.
- Three Conv–BatchNorm–ReLU–Pool–Dropout blocks (32, 64, 128 filters), Dense 256 and Softmax 10.
- Embedded rescaling, training-only augmentation, L2 regularization and dropout.
- At least ten final training epochs, validation-loss checkpoints, early stopping, learning-rate reduction and CSV logs.
- Complete evaluation, labelled figures, upload validation and RGB/grayscale/RGBA handling.
- Dashboard: Overview, Image Classifier, Dataset Explorer, Model Architecture, Training Analytics, Evaluation and Reports, About.

```text
app.py                     Streamlit dashboard
train.py                   training CLI and callbacks
evaluate.py                official-test evaluation
predict.py                 reusable and CLI predictions
config.py                  paths, class order and defaults
src/data_loader.py         loader, stratified split and tf.data
src/preprocessing.py       bounded image decoding and shape validation
src/augmentation.py        training-only Keras augmentation
src/model.py               custom CNN
src/visualization.py       headless plots
models/                    final assignment checkpoints
results/                   actual experiment reports and figures
smoke/                     isolated smoke experiment artifacts
notebooks/CNN_Image_Classification.ipynb
tests/                     automated data/model/inference checks
docs/PROJECT_REPORT.md     academic explanation and experimental evidence
docs/REQUIREMENTS.md       assignment traceability
```

## Installation (PowerShell)

Python 3.10.6 was found on the development machine and is supported by this dependency set. Python 3.11 is also suitable. Use the recorded versions for reproduction. Install only after authorizing package downloads.

```powershell
cd C:\CNN-Image-Classification
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

The stack includes TensorFlow 2.18, Keras 3.8, NumPy, Pandas, Scikit-learn, Matplotlib, Pillow, Streamlit, Pytest, Notebook and ipykernel. Fully resolved versions are recorded in `requirements-lock.txt` after installation.

Modern native Windows TensorFlow uses CPU. CUDA training requires a supported Linux/WSL2 environment; no system configuration changes are required for this project. The CPU implementation works with the detected hardware. All dataset and Matplotlib caches are redirected inside this project.

## Dataset

CIFAR-10 contains 60,000 RGB 32 × 32 images. Category order is Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck. Training has 4,500 images per class, validation 500, and test 1,000. The loader is `tf.keras.datasets.cifar10.load_data()`; its first use downloads the official archive into `data/keras/datasets/`. Network access and sufficient free space are required. The archive is validated by the Keras loader.

The validation set comes exclusively from the original training partition. Model selection uses validation loss; the official test partition is used only for final evaluation. Raw pixels enter the model in [0,255]; `Rescaling(1/255)` normalizes once. Do not normalize images in caller code.

If the original host is slow, the optional `python tools/download_dataset.py` downloads the identical archive from TensorFlow's Google Storage mirror and verifies the exact Keras SHA256 before populating the cache. The required Keras dataset loader still handles extraction and loading.

## Train, evaluate and reproduce

```powershell
# Initial bounded integration check; never reported as final results
.\.venv\Scripts\python.exe train.py --smoke --epochs 1
.\.venv\Scripts\python.exe -m pytest -q
# Full assignment training: default maximum 40 epochs; minimum 10
.\.venv\Scripts\python.exe train.py --epochs 40 --batch-size 64 --seed 42
.\.venv\Scripts\python.exe evaluate.py
```

Early stopping monitors validation loss starting at zero-based epoch 9 and has patience 7. ModelCheckpoint monitors all epochs. The final model is explicitly reloaded from the globally best checkpoint, including epochs before the early-stopping monitoring window. The official test split never selects weights. Adam starts at 0.001; ReduceLROnPlateau halves it after three unimproved validation epochs.

Final runs shorter than ten epochs are rejected. Smoke uses only 256 training and 128 validation examples, with artifacts under `smoke/`. Existing checkpoints cause a clear error to protect evidence. Before an intentional rerun, archive the complete corresponding `models/` and `results/` (or `smoke/`) directory under a new project subdirectory. Recreate the empty directories and rerun the same command. An interrupted run preserves its best checkpoint and completed epoch CSV; rerun from scratch after archiving it. Exact continuation of optimizer/random state is not implemented. Seeds improve reproducibility but hardware and TensorFlow kernels can still produce small numeric differences.

## Prediction and dashboard

```powershell
.\.venv\Scripts\python.exe predict.py --image path\to\image.jpg
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the localhost URL printed by Streamlit. Image Classifier accepts JPEG/PNG uploads (up to 20 MiB and 25 megapixels), shows original/input images, estimates all ten probabilities, returns top three classes and measures inference time. Grayscale converts to RGB; transparency composites onto white. A random test sample displays its true label. Dataset gallery loading is explicit. Models are cached by path and modification time.

Confidence is a model-estimated probability and may be miscalibrated. CIFAR-10 has no unknown-object class; arbitrary external photographs can be confidently misclassified.

## Notebook

```powershell
.\.venv\Scripts\python.exe -m notebook notebooks\CNN_Image_Classification.ipynb
```

Select the project `.venv` interpreter. The notebook imports project modules, reads saved artifacts and keeps training behind `RUN_TRAINING = False`. It has no invented outputs. Run training explicitly only when no existing run is being preserved.

## Results and evidence

See `results/training_run.json` for status, completed epochs, best validation epoch, parameter count and elapsed time; `results/metrics.json` for official test metrics; and `results/verification.json` for recorded checks when available. Missing files mean the corresponding experiment has not finished. The dashboard displays missing states instead of fabricated measurements. The final delivery updates `docs/PROJECT_REPORT.md` with actual values.

Generated reports include dataset information, split indices, dataset samples, augmentation comparisons, model summary, epoch log, history CSV, training accuracy/loss/learning-rate figures, classification CSV/text, raw and normalized confusion matrices, per-class score chart, prediction examples and test prediction CSV. The best and restored final models use the portable `.keras` format.

## Testing and troubleshooting

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests check split sizes/disjointness/reproducibility, label and image bounds, normalization, model shapes and layer counts, inference stability, serialization, minimum-epoch stopping, invalid uploads and prediction schema. The official-data integration check skips only if the archive has not been downloaded. Tests use untrained networks to check contracts, never as evidence of classification accuracy.

- Missing model: run training before prediction; missing evaluation: run `evaluate.py` after completed training.
- Dataset download error: check network access to the official CIFAR host, then retry; preserve the Keras checksum check.
- No GPU: native Windows CPU execution is expected with TensorFlow 2.18.
- Slow training: CPU training takes time; inspect `models/epoch_log.csv` and keep the process running. A final run still requires ten full epochs over all 45,000 examples.
- Memory pressure: reduce batch size; this does not alter the dataset partitions.
- Import errors: use `.venv\Scripts\python.exe`, not a different system interpreter.
- Port busy: pass `--server.port 8502` to Streamlit.

## Limitations and future improvements

The 70–80% accuracy target is not guaranteed. Low resolution, ten closed categories, CPU runtime and imperfect confidence calibration limit generalization. Tune only on validation data. Future work can compare augmentation strengths, calibration, out-of-distribution rejection and richer architectures while retaining an untouched final test set.

## References

- [CIFAR-10: Krizhevsky, Learning Multiple Layers of Features from Tiny Images (2009)](https://www.cs.toronto.edu/~kriz/cifar.html)
- [TensorFlow installation and Windows GPU support](https://www.tensorflow.org/install/pip)
- [Keras EarlyStopping](https://keras.io/api/callbacks/early_stopping/)
- [Scikit-learn classification report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)

## Measured final experiment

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

Best validation loss in the first ten epochs: 1.1247; best across the full run: 0.6799. Best validation accuracy: 79.46%. Final training minus validation accuracy: -1.99%. The learning rate changed from 0.001000 to 0.000125. These are within-run observations; no controlled augmentation/dropout ablation or independent architecture-tuning experiment was performed.

### Largest observed test confusions

- Actual Cat → predicted Frog: 150 images.
- Actual Bird → predicted Frog: 138 images.
- Actual Deer → predicted Frog: 123 images.
- Actual Dog → predicted Cat: 112 images.
- Actual Cat → predicted Dog: 95 images.

These observations describe the final test evaluation and were not used to tune the model.
