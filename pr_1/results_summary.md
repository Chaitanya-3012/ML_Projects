# Results Summary — Handwritten Digit Recognition using Neural Networks (MNIST)

**Project 1 — Handwritten Digit Recognition Using Neural Networks**

This file freezes the results of the executed notebook `Handwritten_Digit_Recognition.ipynb` (seed = 3, 10 epochs, Google Colab). All numbers in the README, project summary, companion guide, report and presentation must match this summary.

## 1. Run metadata

| Item | Value |
|---|---|
| Notebook | `Handwritten_Digit_Recognition.ipynb` (25 cells: 16 code, 9 markdown; 0 errors) |
| Script | `handwritten_digit_recognition.py` (standalone script, same workflow) |
| Environment | Google Colab — Python 3.13.18, TensorFlow 2.22.0, Keras 3.15.1, NumPy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1 |
| Random seed | `SEED = 3` (`random`, NumPy, `tf.random.set_seed`, `keras.utils.set_random_seed`) |
| Saved model | `mnist_model.keras` (535,604 bytes, Keras 3.15.1 archive, saved 2026-12-27 14:33:45 UTC) |
| Sample input | `digit_7.png` (300 × 298 grayscale PNG, white 7 on black background) |

> The notebook was executed twice in Colab with seed 3 and reproduced identical training history and test metrics on both runs.

## 2. Dataset

| Property | Value |
|---|---|
| Source | `keras.datasets.mnist.load_data()` — MNIST handwritten digits |
| Training set | `X_train` (60,000, 28, 28) uint8, `y_train` (60,000,) |
| Test set | `X_test` (10,000, 28, 28) uint8, `y_test` (10,000,) |
| Pixel range before scaling | 0 to 255 (uint8) |
| Labels | 0–9 in both training and test sets |
| Total images | 70,000 grayscale 28 × 28 images |

### Class distribution (all 70,000 images)

| Digit | Train count | Test count | Total | Share (%) |
|---:|---:|---:|---:|---:|
| 0 | 5923 | 980 | 6903 | 9.86 |
| 1 | 6742 | 1135 | 7877 | 11.25 |
| 2 | 5958 | 1032 | 6990 | 9.99 |
| 3 | 6131 | 1010 | 7141 | 10.20 |
| 4 | 5842 | 982 | 6824 | 9.75 |
| 5 | 5421 | 892 | 6313 | 9.02 |
| 6 | 5918 | 958 | 6876 | 9.82 |
| 7 | 6265 | 1028 | 7293 | 10.42 |
| 8 | 5851 | 974 | 6825 | 9.75 |
| 9 | 5949 | 1009 | 6958 | 9.94 |

The classes are close to balanced: the most frequent digit is 1 (11.25%) and the least frequent is 5 (9.02%).

## 3. Preprocessing and data splits

- Pixel values cast to `float32` and divided by 255.0 → range 0.0 to 1.0 for both train and test sets.
- Labels cast to `int32`; the network is trained on the 60,000-image training set only.

| Split | Samples | Used for |
|---|---:|---|
| Training (fit) | 54,000 (first 90% of the training data) | Updating weights during `model.fit` |
| Validation | 6,000 (last 10% of the training data, `validation_split=0.1`) | `val_accuracy` / `val_loss` after each epoch; learning curves |
| Test | 10,000 (official MNIST test set) | Untouched until the final `model.evaluate` / classification report / confusion matrix |

`validation_split=0.1` in Keras holds out the **last** 10% of the data passed to `fit` without shuffling. The test set is never seen during training or model selection.

## 4. Model architecture

`Input (28, 28) → Flatten (784) → Dense(50, ReLU) → Dense(50, ReLU) → Dense(10, Softmax)`

| Layer | Type | Output shape | Parameters |
|---|---|---|---:|
| `flatten` | Flatten | (None, 784) | 0 |
| `hidden_1` | Dense, ReLU | (None, 50) | 39,250 |
| `hidden_2` | Dense, ReLU | (None, 50) | 2,550 |
| `output` | Dense, Softmax | (None, 10) | 510 |
| **Total** | | | **42,310** (165.27 KB; all trainable, 0 non-trainable) |

| Training setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 32 (1,688 steps per epoch) |
| Validation split | 0.1 of the 60,000 training images → 6,000 validation images |

Parameter check: hidden_1 = 784 × 50 + 50 = 39,250; hidden_2 = 50 × 50 + 50 = 2,550; output = 50 × 10 + 10 = 510; total 42,310.

## 5. Training history (from notebook outputs)

| Epoch | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---:|---:|---:|---:|
| 1 | 0.9079 | 0.3166 | 0.9598 | 0.1411 |
| 2 | 0.9567 | 0.1425 | 0.9645 | 0.1197 |
| 3 | 0.9692 | 0.1053 | 0.9678 | 0.1120 |
| 4 | 0.9759 | 0.0838 | 0.9688 | 0.1054 |
| 5 | 0.9797 | 0.0691 | 0.9703 | 0.1078 |
| 6 | 0.9831 | 0.0573 | 0.9698 | 0.1077 |
| 7 | 0.9859 | 0.0480 | **0.9723** | **0.1054** |
| 8 | 0.9874 | 0.0414 | 0.9705 | 0.1147 |
| 9 | 0.9890 | 0.0358 | 0.9718 | 0.1235 |
| 10 | 0.9899 | 0.0325 | 0.9705 | 0.1277 |

- Each epoch took 4–6 s (epoch 9: 11 s) at 2–4 ms/step (epoch 9: 6 ms/step).
- Training accuracy and loss improve monotonically across all 10 epochs.
- **Validation accuracy peaks at epoch 7 (0.9723)** and validation loss reaches its minimum at epochs 4 and 7 (0.1054), then rises to 0.1277 by epoch 10 while training loss keeps falling to 0.0325 — a clear sign of **mild overfitting** in the later epochs.
- Final gap (epoch 10): train accuracy 0.9899 vs validation accuracy 0.9705 (gap 0.0194); train loss 0.0325 vs validation loss 0.1277 (gap 0.0952).

## 6. Test-set results (10,000 images)

| Metric | Value |
|---|---:|
| Test loss | 0.1227 |
| **Test accuracy** | **0.9699 (96.99%)** — 9,699 of 10,000 correct |
| Correct predictions | 9,699 |
| Misclassified | 301 |
| Precision (weighted) | 0.9702 |
| Recall (weighted) | 0.9699 |
| F1 score (weighted) | 0.9699 |
| Macro average precision | 0.9702 |
| Macro average recall | 0.9695 |
| Macro average F1 | 0.9697 |

The manual's expected outcome is test accuracy above 95%; the model achieves **96.99%**, i.e. 1.99 percentage points above the target. For reference, the earlier reference notebook reported 97.04% while training on all 60,000 images; the small difference is consistent with 10% fewer training images (54,000) and a different output/run setup.

### Per-class metrics (`classification_report`, digits 0–9)

| Digit | Precision | Recall | F1 score | Support |
|---:|---:|---:|---:|---:|
| 0 | 0.9897 | 0.9765 | 0.9831 | 980 |
| 1 | 0.9817 | 0.9930 | 0.9873 | 1135 |
| 2 | 0.9762 | 0.9525 | 0.9642 | 1032 |
| 3 | 0.9348 | 0.9792 | 0.9565 | 1010 |
| 4 | 0.9855 | 0.9684 | 0.9769 | 982 |
| 5 | 0.9640 | 0.9596 | 0.9618 | 892 |
| 6 | 0.9699 | 0.9749 | 0.9724 | 958 |
| 7 | 0.9563 | 0.9796 | 0.9678 | 1028 |
| 8 | 0.9829 | 0.9415 | 0.9617 | 974 |
| 9 | 0.9607 | 0.9693 | 0.9650 | 1009 |
| Macro average | 0.9702 | 0.9695 | 0.9697 | 10000 |
| Weighted average | 0.9702 | 0.9699 | 0.9699 | 10000 |

- **Best precision:** digit 0 (0.9897). **Lowest precision:** digit 3 (0.9348).
- **Best recall:** digit 1 (0.9930). **Lowest recall:** digit 8 (0.9415).
- **Highest F1:** digit 1 (0.9873). **Lowest F1:** digit 3 (0.9565).
- All ten digits have F1 above 0.95, showing balanced performance across classes.

### Probability output check

- `model.predict` output shape: `(10000, 10)`.
- Row sums (first 5 test images): `[1.0, 1.0, 1.0, 1.0, 1.0]` — confirms the Softmax output layer produces valid probability distributions.
- First test image: true label 7, predicted 7, confidence 99.98%.

## 7. Confusion matrix

Rows = true label (T0–T9), columns = predicted label (P0–P9). From the notebook output:

| True \ Pred | P0 | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **T0** | 957 | 1 | 2 | 3 | 0 | 4 | 6 | 0 | 3 | 4 |
| **T1** | 0 | 1127 | 3 | 1 | 0 | 0 | 1 | 1 | 2 | 0 |
| **T2** | 1 | 3 | 983 | 16 | 5 | 2 | 5 | 11 | 5 | 1 |
| **T3** | 0 | 1 | 5 | 989 | 0 | 2 | 0 | 7 | 1 | 5 |
| **T4** | 1 | 1 | 2 | 1 | 951 | 0 | 8 | 4 | 0 | 14 |
| **T5** | 2 | 0 | 0 | 23 | 2 | 856 | 4 | 1 | 2 | 2 |
| **T6** | 3 | 3 | 2 | 1 | 1 | 9 | 934 | 2 | 2 | 1 |
| **T7** | 0 | 4 | 7 | 3 | 0 | 0 | 1 | 1007 | 1 | 5 |
| **T8** | 2 | 3 | 3 | 15 | 3 | 13 | 2 | 8 | 917 | 8 |
| **T9** | 1 | 5 | 0 | 6 | 3 | 2 | 2 | 12 | 0 | 978 |

- Diagonal (correct) total: **9,699 / 10,000**; off-diagonal (misclassified): **301**.
- Errors by true digit: 0 → 23, 1 → 8, 2 → 49, 3 → 21, 4 → 31, 5 → 36, 6 → 24, 7 → 21, 8 → **57** (most frequently missed), 9 → 31.
- Correct per digit (recall): 8 has the lowest recall (917 / 974 = 94.15%); 1 has the highest (1,127 / 1,135 = 99.30%).

### Most frequent confusions (true → predicted : count)

| True → Predicted | Count |
|---|---:|
| 5 → 3 | 23 |
| 2 → 3 | 16 |
| 8 → 3 | 15 |
| 4 → 9 | 14 |
| 8 → 5 | 13 |
| 9 → 7 | 12 |
| 2 → 7 | 11 |
| 6 → 5 | 9 |

**Digit 3 is the main "attractor":** 69 of the 301 errors (22.9%) are other digits predicted as 3 (23 from 5, 16 from 2, 15 from 8, and 15 more from the remaining digits), which explains why digit 3 has the lowest precision (0.9348). Digit 8 is the most frequently misread true digit (57 errors), mostly as 3 (15) and 5 (13) — both digits that share its upper and lower loops.

## 8. Single-image prediction — `digit_7.png`

Pipeline (`predict_digit` in cell 22 / 0-indexed 21): open image → grayscale (`convert("L")`) → resize to 28 × 28 (`LANCZOS`) → normalise `/ 255.0` → reshape `(1, 28, 28)` → `model.predict` → `argmax`.

| Item | Value |
|---|---|
| Input file | `digit_7.png` — 300 × 298 grayscale PNG, white handwritten 7 on black background, plain 7 without a crossbar |
| Displayed input size | `Input image (300 x 298)` → `Resized to 28 x 28` |
| **Predicted digit** | **7** |
| **Confidence** | **99.99%** |
| Probability of digit 3 | 0.01% |
| Probability of all other digits (0, 1, 2, 4, 5, 6, 8, 9) | 0.00% (rounded to 2 decimals) |

Per-digit probabilities printed by the notebook:

```
Predicted digit : 7
Confidence      : 99.99%

Probability for each digit 0-9:
  0:   0.00%
  1:   0.00%
  2:   0.00%
  3:   0.01%
  4:   0.00%
  5:   0.00%
  6:   0.00%
  7:  99.99%  ########################################
  8:   0.00%
  9:   0.00%
```

### Model save / reload verification

- `model.save("mnist_model.keras")` → saved at `/content/mnist_model.keras` (535,604 bytes).
- `keras.models.load_model("mnist_model.keras")` → reloaded without retraining.
- Reloaded model prediction for `digit_7.png`: **7 (99.99% confidence)** — `assert digit_reloaded == digit` passed.
- Output: `Reload verified: predictions match without retraining.`

## 9. Final results snapshot (notebook cell 25 / 0-indexed 24)

```
==============================================================
MNIST — FINAL RESULTS SNAPSHOT
==============================================================
Images               : 60000 training (54000 fit / 6000 validation), 10000 test
Model parameters     : 42,310
Final training acc   : 0.9899 | validation acc: 0.9705
Final training loss  : 0.0325 | validation loss: 0.1277
Test loss            : 0.1227
Test accuracy        : 0.9699 (96.99%)
Weighted P / R / F1  : 0.9702 / 0.9699 / 0.9699
Macro P / R / F1     : 0.9702 / 0.9695 / 0.9697
Correct / total test : 9699 / 10000 | misclassified: 301
digit_7.png predicted: 7 (99.99% confidence)
```

## 10. Figures produced by the notebook

| Figure | Notebook cell | Description |
|---|---|---|
| Sample MNIST training images | Cell 6 (0-indexed 5) | 2 × 10 grid of training images with true labels |
| Learning curves | Cell 14 (0-indexed 13) | Two panels: Accuracy across epochs and Loss across epochs, training vs validation over 10 epochs |
| Confusion matrix heatmap | Cell 19 (0-indexed 18) | 10 × 10 annotated heatmap (`Blues`), rows = true label, columns = predicted label |
| Single-image prediction | Cell 22 (0-indexed 21) | Input image (300 × 298), resized 28 × 28, and probability bar chart (prediction: 7, 99.99%) |

## 11. Screenshots in `Submission\pr_1\Screenshots`

| File | Captured content |
|---|---|
| `01_dataset.png` | Class distribution table (0–9, train/test counts, share) + 2 × 10 sample digit grid |
| `02_learning_curves.png` | Training-history table (Epoch 1–10) + accuracy and loss learning curves |
| `03_test_accuracy.png` | Test loss 0.1227, accuracy 0.9699 (96.99%), PASSED target + classification report |
| `04_training_log.png` | Training code + Epoch 1/10 → 10/10 log with all four metrics |
| `05_confusion_matrix.png` | Printed 10 × 10 confusion matrix + heatmap |
| `06_prediction.png` | Cell 22 output: `Predicted digit : 7`, `Confidence : 99.99%`, per-digit probability list/bars and 3-panel figure titled `Single-image prediction — digit_7.png` |

## 12. Artifacts in `Submission\pr_1`

| File | Description |
|---|---|
| `Handwritten_Digit_Recognition.ipynb` | Executed notebook with all outputs, metrics and figures |
| `handwritten_digit_recognition.py` | Standalone script — same workflow end to end; prints metrics and writes a console log |
| `mnist_model.keras` | Trained model saved from the final run (42,310 parameters) |
| `digit_7.png` | Sample input image used for single-image prediction |
| `Screenshots\` | Labelled screenshots from the frozen run — `01_dataset.png` to `06_prediction.png` |
| `README.md` | Project overview, run steps and results |
| `Project1_MNIST_Summary.md` | Concise project summary / synopsis |
| `results_summary.md` | This frozen, detailed results summary |
| `MNIST_Project_Guide.docx` / `.pdf` | Step-by-step companion guide (14 steps mapped to notebook cells) |
| `Project1_MNIST_Report.docx` / `.pdf` | Full 38-page project report (13 sections + 2 appendices, 8 figures, 13 IEEE references, TOC and PDF bookmarks) |
| `Project1_MNIST_Presentation.pptx` | 14-slide 16:9 presentation deck (20 × 11.25 in) with speaker notes on every slide and PNG charts |

## 13. Notes and limitations

- Educational project only; the model is a small fully connected network on 28 × 28 grayscale MNIST images — it is not a general-purpose handwriting recognition system.
- `validation_split=0.1` holds out the last 6,000 training images (not shuffled before splitting); there is no separate stratified validation split and no cross-validation. The 10,000-image test set is untouched during training.
- Validation loss rises after epoch 7 while training loss keeps falling — mild overfitting. Early stopping (restoring epoch 7 weights), dropout or L2 regularisation are natural improvements.
- The single-image pipeline assumes MNIST-style inputs: white stroke on black background, digit centred with a margin. Photos of dark ink on light paper must be inverted, thresholded and cropped first; a crossbar 7 is out of the MNIST distribution and may be misread. `digit_7.png` already matches the MNIST format.
- The saved Colab notebook shows an upload-prompt artefact in cell 21's output (0-indexed 20: `Saving digit_7.png to digit_7.png`); placing `digit_7.png` next to the notebook avoids the prompt on later runs.
- Results depend on library versions and hardware; re-running the notebook retrains the model and may change the last digits slightly.
