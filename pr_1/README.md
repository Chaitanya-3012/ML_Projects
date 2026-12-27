# Handwritten Digit Recognition using Neural Networks (MNIST)

**Project 1 — Handwritten Digit Recognition Using Neural Networks**

## Overview

This project builds and trains a feed-forward neural network that classifies handwritten digits (0–9) from 28 × 28 grayscale images in the **MNIST** dataset. The complete workflow is implemented in `Handwritten_Digit_Recognition.ipynb` and reproduced as a standalone script in `handwritten_digit_recognition.py`:

1. Load the MNIST dataset from Keras (60,000 training images, 10,000 test images).
2. Explore the class distribution and sample images.
3. Normalise pixel values from 0–255 to 0–1.
4. Hold out the last 10% of the training data (6,000 images) as the validation set.
5. Build and train a dense network: `Input (28, 28) → Flatten → Dense(50, ReLU) → Dense(50, ReLU) → Dense(10, Softmax)`.
6. Evaluate on the untouched 10,000-image test set with accuracy, per-digit precision/recall/F1 and a confusion matrix.
7. Predict the handwritten sample image `digit_7.png`.

**Where to start:** `Project1_MNIST_Summary.md` gives a two-minute overview, `MNIST_Project_Guide.docx` / `.pdf` explains every notebook step with its observed output, `Project1_MNIST_Report.docx` / `.pdf` is the full 38-page project report, `Project1_MNIST_Presentation.pptx` is the 14-slide deck with speaker notes, and `results_summary.md` is the frozen, detailed record that all documents are checked against.

## Dataset

| Property | Value |
|---|---|
| Source | `keras.datasets.mnist.load_data()` |
| Training set | 60,000 images, 28 × 28 pixels, grayscale (`uint8`, 0–255) |
| Test set | 10,000 images, 28 × 28 pixels, grayscale (`uint8`, 0–255) |
| Labels | 0–9 (ten classes) |
| Sample input | `digit_7.png` — 300 × 298 PNG, white handwritten 7 on black background |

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

### Data splits

| Split | Samples | Used for |
|---|---:|---|
| Training (fit) | 54,000 | Updating network weights during `model.fit` |
| Validation | 6,000 (last 10% of the training data) | `val_accuracy` / `val_loss` per epoch and learning curves (`validation_split=0.1`) |
| Test | 10,000 (official MNIST test set) | Final `model.evaluate`, classification report and confusion matrix only |

## Model

| Item | Value |
|---|---|
| Architecture | `Input(28, 28) → Flatten (784) → Dense(50, ReLU) → Dense(50, ReLU) → Dense(10, Softmax)` |
| Parameters | 42,310 (39,250 + 2,550 + 510), all trainable |
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 32 (1,688 steps per epoch) |
| Validation | `validation_split=0.1` — last 6,000 of the 60,000 training images |
| Random seed | 3 (`random`, NumPy, TensorFlow, Keras) |
| Saved model | `mnist_model.keras` |

The Softmax output layer produces a probability for each digit 0–9; the probabilities of every test row sum to 1.0.

## Results

Results below are from the executed notebook in this folder (seed = 3, 10 epochs, Google Colab). They match `results_summary.md`.

| Metric | Value |
|---|---:|
| Test loss | 0.1227 |
| **Test accuracy** | **0.9699 (96.99%)** — 9,699 of 10,000 correct |
| Misclassified test images | 301 |
| Precision (weighted) | 0.9702 |
| Recall (weighted) | 0.9699 |
| F1 score (weighted) | 0.9699 |
| Macro average precision / recall / F1 | 0.9702 / 0.9695 / 0.9697 |

The manual's expected outcome is test accuracy above 95%; the model achieves **96.99%** on the 10,000-image test set.

### Per-digit metrics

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

### Confusion matrix highlights

- **301 misclassifications** out of 10,000 test images.
- Top confusions (true → predicted): **5 → 3 (23)**, 2 → 3 (16), 8 → 3 (15), 4 → 9 (14), 8 → 5 (13), 9 → 7 (12), 2 → 7 (11), 6 → 5 (9).
- Digit 3 has the lowest precision (0.9348): 69 of the 301 errors were predicted as 3.
- Digit 8 is the most frequently missed digit (57 errors) and has the lowest recall (0.9415).
- Digit 1 has the highest F1 score (0.9873).

### Training progress (final epoch)

| Metric | Value |
|---|---:|
| Training accuracy | 0.9899 |
| Validation accuracy | 0.9705 |
| Training loss | 0.0325 |
| Validation loss | 0.1277 |

Validation accuracy peaks at epoch 7 (0.9723) and validation loss rises after epoch 7 (0.1054 → 0.1277) while training loss keeps falling — mild overfitting in the later epochs.

### Single-image prediction — `digit_7.png`

| Item | Value |
|---|---|
| Input | `digit_7.png` (300 × 298, grayscale, white 7 on black) → resized to 28 × 28 → /255 |
| Predicted digit | **7** |
| Confidence | **99.99%** (digit 3 gets 0.01%; all other digits 0.00%) |
| Reload check | `mnist_model.keras` reloaded; prediction again 7 (99.99%) with no retraining |

## Screenshots in `Screenshots\`

| File | Captured content | Status |
|---|---|---|
| `01_dataset.png` | Class distribution table (0–9) and 2 × 10 sample digit grid | Available |
| `02_learning_curves.png` | Training-history table (epochs 1–10) and accuracy/loss curves | Available |
| `03_test_accuracy.png` | Test loss 0.1227, accuracy 96.99%, target PASSED and classification report | Available |
| `04_training_log.png` | Training code and the epoch 1/10 → 10/10 log | Available |
| `05_confusion_matrix.png` | Printed 10 × 10 confusion matrix, heatmap and top confusions | Available |
| `06_prediction.png` | Cell 22 (0-indexed 21): `digit_7.png` → 7 at 99.99% with the probability bars and 3-panel figure | Available |

## Files in this folder

| File | Status | Description |
|---|---|---|
| `Handwritten_Digit_Recognition.ipynb` | Available | Main notebook — full workflow with executed outputs, plots and evaluation (25 cells: 16 code, 9 markdown; 0 errors) |
| `handwritten_digit_recognition.py` | Available | Standalone script — runs the same workflow end to end and writes `handwritten_digit_recognition.log` |
| `mnist_model.keras` | Available | Trained Keras model saved from the final run (42,310 parameters; 535,604 bytes) |
| `digit_7.png` | Available | Sample handwritten digit used for the single-image prediction (300 × 298, white 7 on black) |
| `Screenshots\` | Available (01–06) | Six labelled screenshots captured from the executed notebook (`01_dataset.png` to `06_prediction.png`) |
| `MNIST_Project_Guide.docx` / `.pdf` | Available | 8-page companion guide — 14 steps mapped to notebook cells, with code, tables and observed outputs |
| `Project1_MNIST_Summary.md` | Available | Concise project summary / synopsis — overview, method, headline results, takeaways and files |
| `results_summary.md` | Available | Frozen, detailed results record — single source of truth for all documents |
| `Project1_MNIST_Report.docx` / `.pdf` | Available | 38-page project report — 13 sections + 2 appendices, 8 figures, full tables, 13 IEEE references, TOC and PDF bookmarks |
| `Project1_MNIST_Presentation.pptx` | Available | 14-slide 16:9 presentation deck (20 × 11.25 in) — speaker notes on every slide, PNG charts, real `digit_7.png` embedded |
| `README.md` | Available | This file |

## Libraries used

All libraries are pre-installed in Google Colab; no `requirements.txt` is needed.

- `numpy` — numerical operations
- `pandas` — tables for class distribution, training history and confusion matrix
- `matplotlib` and `seaborn` — sample-image grid, learning curves and confusion-matrix heatmap (notebook)
- `scikit-learn` — accuracy, per-class classification report and confusion matrix
- `tensorflow` / `keras` — dataset loading (`keras.datasets.mnist`) and the neural network
- `Pillow` — loading and resizing `digit_7.png`

To run locally instead of Colab, install them with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow pillow
```

## Versions recorded for reproducibility

| Library | Version (Colab run) |
|---|---|
| Python | 3.13.18 |
| TensorFlow | 2.22.0 |
| Keras | 3.15.1 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| Random seed | 3 |

## How to run

**Option A — Google Colab (recommended)**

1. Open <https://colab.research.google.com> and upload `Handwritten_Digit_Recognition.ipynb` (File → Upload notebook).
2. Upload `digit_7.png` to `/content` through the Files panel (folder icon) — so the prediction cell does not need to prompt for an upload.
3. Select **Runtime → Run all** (or run the cells top to bottom).
4. The notebook trains the model, prints all metrics, predicts `digit_7.png` and saves `mnist_model.keras` to `/content`.

To run the standalone script in the same Colab session, upload `handwritten_digit_recognition.py` to `/content` and run:

```python
!python handwritten_digit_recognition.py
```

It prints the same metrics, saves `mnist_model.keras` and writes the console log `handwritten_digit_recognition.log` to `/content`.

**Option B — Local run**

1. Install the libraries listed above.
2. Run `python handwritten_digit_recognition.py` for the script version, or open `Handwritten_Digit_Recognition.ipynb` in Jupyter/VS Code and run all cells.

The `.ipynb` file in this folder is already executed, so its outputs, plots and metrics are visible without re-running. Re-running retrains the model and overwrites `mnist_model.keras`; metrics should stay very close and may vary slightly with different library versions or hardware.

## Notes and limitations

- This is an **educational project**; the model is a small fully connected network on 28 × 28 grayscale MNIST images, not a general-purpose handwriting recognition system.
- `validation_split=0.1` holds out the last 6,000 training images without shuffling; there is no cross-validation or external validation beyond the official test set.
- Validation loss rises after epoch 7 while training loss keeps falling (mild overfitting). Early stopping (restoring epoch 7 weights), dropout or L2 regularisation are natural improvements.
- The single-image pipeline expects MNIST-style inputs: white stroke on black background, digit centred with a black margin. Photos of dark ink on light paper need inversion, thresholding and cropping first; a crossbar 7 is outside the MNIST distribution and may be misread.
- Future work: a convolutional neural network (CNN), data augmentation for shifted/rotated/thicker strokes, early stopping, multi-digit detection/OCR and a simple web app for demonstration.
