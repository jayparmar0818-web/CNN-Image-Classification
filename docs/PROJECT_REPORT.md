# CNN Image Classification System — Project Report

## 1. Abstract

This project develops a custom convolutional neural network for ten-class CIFAR-10 image classification. It combines reproducible preparation, augmentation, regularized learning, independent test evaluation and an interactive interface. Experimental values are drawn exclusively from saved run artifacts.

## 2. Introduction

Image classification assigns a category to an image. A convolutional network learns spatial features directly from pixel examples. Small images make CIFAR-10 useful for an explainable college experiment with bounded computation.

## 3. Problem statement

Given a 32 × 32 RGB image, estimate probabilities for Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship and Truck. The model must learn from scratch, without pretrained features or classification services.

## 4. Objectives

Build and train a three-block CNN, prevent data leakage, monitor validation loss, satisfy the ten-epoch minimum, calculate class-specific metrics and expose reliable inference and visualization through Streamlit.

## 5. Literature and conceptual background

Convolution applies trainable filters to local regions, allowing repeated patterns such as edges to share weights. ReLU activation returns max(0,x), providing nonlinear feature combinations. Max pooling retains the strongest local activation while reducing spatial dimensions. Fully connected layers combine learned features into category evidence. Softmax converts final scores into a distribution summing to one.

## 6. Dataset description

CIFAR-10 comprises 60,000 labelled colour images. Its original 50,000-image training partition is split into 45,000 training and 5,000 validation examples by stratified sampling with seed 42. The original 10,000 test images remain unchanged. Each final split is balanced across ten classes. Actual counts and distributions are stored in `results/dataset_info.json`; split membership is saved in `results/split_indices.npz`.

## 7. System methodology

The workflow loads official data, validates shapes and labels, prepares tf.data batches, learns features, selects the lowest validation-loss checkpoint, evaluates the fixed test set, generates reports and serves predictions. Separate modules share the same preprocessing and class order across command line, notebook and dashboard.

## 8. Data preprocessing

Training images remain uint8 until the model casts and rescales by 1/255. Uploads are decoded under byte and pixel limits, converted to RGB, resized to 32 × 32 and represented as float32 raw pixels. Normalization occurs once inside the model. Grayscale is replicated into RGB; transparent images are composited on white. Invalid images fail with an understandable error.

## 9. Data augmentation

Training-only Keras layers randomly flip horizontally, rotate by approximately ±15 degrees, zoom by 10%, translate by up to 8% in each direction and vary contrast mildly. These transformations increase plausible visual diversity and reduce memorization. Keras disables random augmentation during evaluation and inference. Validation/test images are never randomly transformed.

## 10. CNN architecture

Input 32 × 32 × 3 → Rescaling → Augmentation → Conv32/BN/ReLU/Pool/Dropout .15 → Conv64/BN/ReLU/Pool/Dropout .20 → Conv128/BN/ReLU/Pool/Dropout .25 → Flatten → Dense256/ReLU/BN/Dropout .40 → Dense10/Softmax. All convolution kernels are 3 × 3 with same padding, and max pooling uses 2 × 2 windows. He initialization and L2 0.0001 regularize convolution and hidden dense weights. Actual parameter count is recorded by Keras in the run metadata and model summary.

## 11. Training strategy

Adam begins at learning rate 0.001 with sparse categorical cross-entropy. Default batch size is 64 and maximum training length is 40 epochs. Final runs reject fewer than ten epochs. Early stopping begins monitoring at the tenth epoch and waits seven unimproved validation epochs. Learning-rate reduction uses validation loss and patience three. ModelCheckpoint tracks the best validation loss from every epoch, and the final saved model reloads that global checkpoint. CSV logs preserve completed epochs even after interruption. A separate one-epoch smoke experiment checks integration without becoming final evidence.

## 12. Regularization

Overfitting occurs when training improves while unseen-data performance deteriorates. Dropout randomly suppresses activations during learning to reduce reliance on individual units. L2 penalizes large weights; augmentation adds variability; validation-guided stopping avoids unnecessary continued fitting. Batch normalization stabilizes intermediate distributions. No hyperparameter selection uses the official test set.

## 13. Evaluation metrics

Accuracy is the proportion of correct predictions. Precision for one class is TP/(TP+FP), the fraction of predictions for that class that are correct. Recall is TP/(TP+FN), the fraction of actual members recovered. F1 is the harmonic mean 2PR/(P+R), balancing precision and recall. Macro averages weight each class equally; weighted F1 weights by support. Top-three accuracy measures whether the true class appears among the three highest probabilities. Test loss includes the model's regularization loss. A confusion matrix has actual classes on rows and predicted classes on columns; row normalization highlights class-specific error proportions.

## 14. Experimental results

No experimental results are claimed until training and evaluation have actually completed. Authoritative values live in `results/training_run.json` and `results/metrics.json`. The delivery process appends the measured experiment below after execution. The aspirational 70–80% accuracy range is a target, not a fabricated result.

## 15. Confusion matrix analysis

The evaluation script creates integer and row-normalized confusion matrices, per-class scores and correctly/incorrectly classified examples. The diagonal counts correct classifications. Off-diagonal cells expose systematic confusions. Measured dominant error pairs are appended after the final experiment; no assumptions about specific learned errors replace observation.

## 16. Model limitations

CIFAR-10 contains ten closed categories at low resolution. Arbitrary external objects may be confidently assigned an incorrect known class. Softmax probabilities are not correctness guarantees. The network has no unknown class or calibrated rejection threshold. CPU training can be slow. Seed control improves reproducibility but does not promise bit-identical results across hardware.

## 17. Real-world applications

Related classification workflows support product cataloguing, image organization, inspection and educational research. Deployment in consequential domains requires representative data, robustness studies, calibration and domain-specific validation beyond this experiment.

## 18. Conclusion

The implementation joins an explainable custom architecture with reproducible data boundaries, measured evaluation and accessible inspection. Whether the accuracy objective is achieved must be determined from the saved official-test metrics. Unfinished experiments remain explicitly labelled unfinished.

## 19. Future enhancements

Compare augmentation intensity and dropout using validation data, consider an additional convolution per block, investigate calibration and unknown-object rejection, and evaluate reproducibility on GPU hardware. Record validation-selected improvements before a new independent final evaluation.

## 20. References

Krizhevsky (2009), *Learning Multiple Layers of Features from Tiny Images*, and the [CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html). [TensorFlow installation](https://www.tensorflow.org/install/pip). [Keras callbacks](https://keras.io/api/callbacks/). [Scikit-learn classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics). [Streamlit documentation](https://docs.streamlit.io/).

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
