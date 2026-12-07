# Pre-publication verification — 7 December 2026

The project was checked before publication to the public `jayparmar0818-web/CNN-Image-Classification` repository.

| Check | Result and evidence |
|---|---|
| Automated suite | 21 passed; zero failures, errors or skips. `results/pytest.xml` |
| Dependency compatibility | `python -m pip check`: no broken requirements |
| Source imports/syntax | `python -m compileall` passed for application, modules, tests and tools |
| Actual checkpoint evaluation | Re-evaluated the saved best model against 10,000 official test images: accuracy 0.7935, loss 0.708214, macro precision 0.801855, macro recall 0.7935, macro and weighted F1 0.79075 |
| Saved model consistency | Best and restored final checkpoint weights match exactly; parameter count 622,282 |
| Splits and reporting | 45,000/5,000 indices are disjoint; confusion matrix has 1,000 actual images per class and agrees with accuracy; report preserves all ten classes |
| Generated images | All 11 PNG outputs opened successfully; a contact sheet was visually inspected for sample labels, augmentation pairs, correct/incorrect predictions, axes and readable chart layouts. `results/image_audit_contact_sheet.jpg` |
| Notebook | All code cells have genuine saved execution outputs; no error outputs |
| Dashboard | All seven sections passed runtime checks. A real test image was selected and classified in the browser; actual Automobile, predicted Automobile; top-three results and estimated probability displayed |
| Upload processing | RGB, grayscale, RGBA, invalid/corrupted and oversized uploads passed automated checks; real Streamlit upload-object prediction passed |
| Browser file picker | Still unverified: in-app browser picker automation did not expose a usable file chooser. This is a tooling gap, not a confirmed application failure |
| Publish contents | Environment, raw dataset, caches, bytecode and secret-file locations excluded by `.gitignore`; source, notebook, models, measured reports and images included |

The test suite emits non-failing third-party deprecation warnings and an optimizer-state warning when round-tripping an untrained test model. Confidence remains an uncalibrated model estimate. The classifier is limited to ten CIFAR-10 classes; arbitrary external objects may be confidently misclassified.
