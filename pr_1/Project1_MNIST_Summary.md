# Project Summary — Handwritten Digit Recognition Using Neural Networks (MNIST)

**Project 1 of 2  |  AI Internship Programme  |  Academic Year 2026–2027**

| | |
|---|---|
| **Submitted by** | Chaitanya Nevse |
| **Email** | Chaitanyanevse3012@gmail.com |
| **Institution** | KJ College of Engineering and Management Research |
| **Project Guide** | [Guide Name] |

## 1. Overview

This project builds, trains and evaluates a feed-forward neural network that recognises handwritten
digits (0–9) from 28 × 28 grayscale images in the **MNIST** dataset. The complete workflow is
implemented in `Handwritten_Digit_Recognition.ipynb` and mirrored in the standalone script
`handwritten_digit_recognition.py`: load and inspect the data, normalise the pixels, hold out a
validation split, train a compact dense network, evaluate it on 10,000 unseen test images, and
classify a separate handwritten image, `digit_7.png`.

The model achieves **96.99% test accuracy** (9,699 of 10,000 images correct), exceeding the project
target of more than 95%, and classifies `digit_7.png` as **7 with 99.99% confidence**.

## 2. Objectives

1. Load the MNIST dataset and verify image shapes, pixel range, data types and class distribution.
2. Preprocess the images by normalising pixel intensities from 0–255 to the range [0, 1].
3. Design and train a feed-forward neural network with two hidden ReLU layers and a Softmax output.
4. Evaluate the model using accuracy, precision, recall, F1 score and a 10 × 10 confusion matrix.
5. Build a single-image prediction routine that converts an external image to MNIST format.
6. Save the trained model, verify that it reloads, and document the workflow reproducibly.

## 3. Dataset

| Property | Value |
|---|---|
| Dataset | MNIST handwritten digits, loaded with `keras.datasets.mnist.load_data()` |
| Total images | 70,000 grayscale images, 28 × 28 pixels, labels 0–9 |
| Training set | 60,000 images — `(60000, 28, 28)` `uint8`, pixel range 0–255 |
| Test set | 10,000 images — `(10000, 28, 28)` `uint8`, pixel range 0–255 |
| Class balance | Close to balanced: digit 1 is the most frequent (7,877 images, 11.25%) and digit 5 the least frequent (6,313, 9.02%) |

## 4. Method

- **Preprocessing:** pixels cast to `float32` and divided by 255.0, giving values in [0, 1]; labels
  cast to `int32`; the 28 × 28 layout is preserved for the Flatten layer.
- **Data splits:** `validation_split = 0.1` inside `model.fit` holds out the last 6,000 training
  images for per-epoch monitoring. The network fits on **54,000 images**; the 10,000-image test set
  is untouched until the final evaluation.
- **Architecture:** `Input(28, 28) → Flatten(784) → Dense(50, ReLU) → Dense(50, ReLU) → Dense(10, Softmax)`.
- **Training:** Adam optimiser, sparse categorical crossentropy loss, 10 epochs, batch size 32
  (1,688 steps per epoch), random seed 3 for reproducibility.

| Layer | Type | Output shape | Parameters |
|---|---|---|---:|
| `flatten` | Flatten | (None, 784) | 0 |
| `hidden_1` | Dense, ReLU | (None, 50) | 39,250 |
| `hidden_2` | Dense, ReLU | (None, 50) | 2,550 |
| `output` | Dense, Softmax | (None, 10) | 510 |
| **Total** | | | **42,310** (all trainable) |

## 5. Results

### Headline metrics (10,000 test images)

| Metric | Value |
|---|---|
| Test loss | 0.1227 |
| **Test accuracy** | **0.9699 (96.99%)** — 9,699 correct, 301 misclassified |
| Precision / recall / F1 (weighted) | 0.9702 / 0.9699 / 0.9699 |
| Precision / recall / F1 (macro) | 0.9702 / 0.9695 / 0.9697 |

### Training behaviour

Training accuracy rose from 0.9079 to 0.9899 and training loss fell from 0.3166 to 0.0325 over 10
epochs. Validation accuracy peaked at **0.9723 in epoch 7**, when validation loss was at its minimum
of **0.1054**; validation loss then rose to 0.1277 by epoch 10 while training loss kept falling.
This is **mild overfitting** in the last three epochs; early stopping or regularisation is the
natural next step.

### Per-digit highlights

- Every digit has an F1 score above 0.95.
- **Best F1:** digit 1 (0.9873), which also has the highest recall (0.9930).
- **Lowest precision:** digit 3 (0.9348); **lowest recall:** digit 8 (0.9415, 57 missed images).
- **Lowest F1:** digit 3 (0.9565); **highest precision:** digit 0 (0.9897).

### Error analysis

- Most frequent confusions (true → predicted): **5 → 3 (23)**, 2 → 3 (16), 8 → 3 (15), 4 → 9 (14),
  8 → 5 (13), 9 → 7 (12), 2 → 7 (11), 6 → 5 (9).
- **Digit 3 is the main “attractor”:** 69 of the 301 errors (22.9%) are other digits predicted as 3,
  which explains its low precision.
- **Digit 8 is the most frequently missed true digit:** 57 errors, mostly predicted as 3 (15) or
  5 (13) — both digits that share its loop structure.

### Single-image prediction — `digit_7.png`

| Item | Value |
|---|---|
| Input | `digit_7.png` — 300 × 298 grayscale PNG, white handwritten 7 on black |
| Preprocessing | grayscale → resize to 28 × 28 (Lanczos) → divide by 255.0 → shape (1, 28, 28) |
| Prediction | **7 with 99.99% confidence** (digit 3: 0.01%; all other digits: 0.00%) |
| Reload check | `mnist_model.keras` (535,604 bytes) reloaded and reproduced 7 at 99.99% without retraining |

## 6. Key Takeaways

- A small fully connected network (42,310 parameters) trained in about one minute on a Colab CPU
  reaches 96.99% accuracy on unseen MNIST digits — 1.99 percentage points above the 95% target.
- Separating fitting (54,000), validation (6,000) and test (10,000) images gives an honest estimate
  of generalisation and makes overfitting visible in the learning curves.
- Accuracy alone is not enough: per-class metrics and the confusion matrix show that the residual
  errors concentrate on visually similar shapes (3, 5 and 8), not on random noise.
- The model is an educational prototype for centred, MNIST-style 28 × 28 images. It is not a
  general-purpose handwriting recogniser; photographs of dark ink on light paper need inversion,
  thresholding and cropping first.

## 7. Future Scope

Early stopping with restoration of the epoch-7 weights, dropout or L2 regularisation, a convolutional
neural network to exploit spatial structure, data augmentation, stratified validation / cross-validation,
retraining on all 60,000 training images, and a simple drawing or upload interface for demonstration.

## 8. Project Files

| File | Purpose |
|---|---|
| `Handwritten_Digit_Recognition.ipynb` | Executed notebook — full workflow, outputs and plots |
| `handwritten_digit_recognition.py` | Standalone script — same workflow end to end |
| `mnist_model.keras` | Saved trained model |
| `digit_7.png` | Sample handwritten digit used for single-image prediction |
| `MNIST_Project_Guide.docx` / `.pdf` | Step-by-step companion guide (14 steps, observed outputs) |
| `Project1_MNIST_Summary.md` | This concise project summary |
| `results_summary.md` | Frozen, detailed results record — single source of truth for all documents |
| `README.md` | Overview, results, libraries, run instructions and limitations |
| `Screenshots\` | Captured notebook screenshots (`01_dataset` to `06_prediction`) |

Detailed metrics, the full training table, the 10 × 10 confusion matrix and the verification logs are
in `results_summary.md`.

## 9. How to Reproduce

1. Open `Handwritten_Digit_Recognition.ipynb` in Google Colab and upload it.
2. Upload `digit_7.png` to the working directory so the prediction cell finds it.
3. Select **Runtime → Run all**. With seed 3, expect 42,310 parameters, test accuracy 0.9699
   (96.99%), and `digit_7.png` predicted as 7 (99.99%). Re-running retrains the model and overwrites
   `mnist_model.keras`.
