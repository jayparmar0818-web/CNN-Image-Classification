# Assignment implementation and evidence map

Execution evidence is recorded in `results/verification.json` and the measured run artifacts. Source implementation alone does not establish successful execution. Smoke results under `smoke/` do not satisfy final training or accuracy requirements.

| Original requirement | Implementation | Completion evidence |
|---|---|---|
| CIFAR-10, Python, TensorFlow/Keras; custom CNN, no transfer learning | `src/data_loader.py`, `src/model.py`, `requirements.txt` | Dependency lock, data test and model summary |
| Three convolution layers, activation and pooling after every block, fully connected head | `src/model.py` | `tests/test_model.py`, `results/model_summary.txt` |
| Data augmentation and regularization | `src/augmentation.py`, `src/model.py` | Augmentation figure, deterministic inference check, layer summary |
| At least ten completed epochs; validation loss monitoring; minimum-aware early stopping | `train.py` | `tests/test_model.py`, `results/training_run.json`, history CSV |
| Precision, recall, F1; full classification report; confusion matrix | `evaluate.py` | `results/metrics.json`, report CSV/text, matrix figures |
| Understandable visualizations | `src/visualization.py`, `app.py` | Dataset/augmentation/training/per-class/prediction plots |
| Save trained model and classify uploads | `train.py`, `predict.py`, `app.py` | `models/best_model.keras`, `models/final_model.keras`, prediction verification |
| Environment inspection and isolated environment | `config.py`, `.venv/` | `results/environment.json`, dependency check, lock |
| Required project structure and reusable modules | Project root and `src/`, `tests/`, `docs/`, `notebooks/` | File inventory and import/compile check |
| 45k/5k/10k split, seed 42, no data leakage, official test untouched | `src/data_loader.py` | Split tests, `results/dataset_info.json`, `results/split_indices.npz` |
| Dataset statistics, class order and at least 20 correctly labelled samples | `config.py`, `src/data_loader.py`, `src/visualization.py` | Dataset JSON and `results/dataset_samples.png` |
| Shape/range validation, RGB, grayscale/RGBA, resize, normalize once, bad uploads | `src/preprocessing.py`, `src/model.py` | `tests/test_data.py`, `tests/test_prediction.py`, normalization test |
| Efficient batching, shuffle, prefetch; no repeated data loading | `src/data_loader.py` | Shared cached loader and tf.data smoke/full training |
| Flip, rotation, zoom, x/y translation and contrast; training only | `src/augmentation.py` | Augmentation PNG; deterministic evaluation test |
| Exact initial architecture, He initialization, L2, Adam .001, sparse cross entropy | `src/model.py` | Model summary, notebook compilation inspection |
| Maximum 40, minimum 10, batch 64; CLI configuration and validation | `train.py` | CLI defaults, invalid-final-run test, run JSON |
| EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger | `train.py` | Callback test, epoch log, checkpoint files |
| Save global best and final restored model, training history and duration | `train.py` | Models, `results/training_history.csv`, run JSON |
| Test loss/accuracy, macro precision/recall/F1, weighted F1, top-3, per-class support | `evaluate.py` | Metrics JSON and ten-class report |
| Training curves, class scores, actual/predicted labels, correct/errors/confidences | `src/visualization.py`, `evaluate.py` | Training figures, per-class chart, prediction grids, prediction CSV |
| 70–80% target; honest measured outcome and validation-only tuning | `docs/PROJECT_REPORT.md` | Actual experiment section; target status explicitly stated |
| Reusable inference returns class, confidence, all ten probabilities and top three | `predict.py` | Prediction schema tests and real model CLI output |
| Missing models, invalid paths/formats, corruption and large uploads | `src/preprocessing.py`, `predict.py` | Negative tests and dashboard error states |
| Confidence and closed-category limitations | `app.py`, `README.md`, notebook | Visible classifier notice and report limitations |
| Seven functional dashboard sections and model cache | `app.py` | Dashboard automated/runtime verification |
| Overview actual metrics/status and classifier navigation | `app.py` | Overview state checks |
| Upload, preview, classify, top three, horizontal chart, timing, reset, random test sample | `app.py` | Classifier interaction checks |
| Dataset explorer with class selection, statistics and augmentation | `app.py` | Explorer interaction checks and figures |
| Architecture explanation, pipeline and parameters | `app.py` | Architecture page, summary |
| Training analytics: curves, LR, epoch/duration/stopping and overfitting analysis | `app.py` | Analytics state checks and history |
| Evaluation page, reports and working downloads | `app.py` | Evaluation state and download controls |
| About: methodology, applications, limitations and execution | `app.py` | About page state check |
| Notebook: twenty educational sections, reusable modules, no automatic retraining | `notebooks/CNN_Image_Classification.ipynb` | Notebook validation/execution; explicit opt-in flags |
| Automated data/model/prediction tests and isolated smoke training | `tests/`, `train.py --smoke` | Pytest output and smoke run JSON |
| Comprehensive README and twenty-section academic report | `README.md`, `docs/PROJECT_REPORT.md` | Document review and measured experiment appendix |
| Final end-to-end validation, reproducibility and truthful delivery | `results/verification.json`, delivery response | Fresh checks plus explicit limitations/incomplete items |

If a referenced evidence file is absent, that execution requirement is unverified rather than complete. See the final verification record for the actual delivered state.
