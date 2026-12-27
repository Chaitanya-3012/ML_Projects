# Breast Cancer Classification using Neural Networks

**Project 2 — Cancer Classification and Prediction Using Neural Networks**

## Overview

This project builds and trains a feed-forward neural network that classifies breast tumours as **Malignant (cancerous)** or **Benign (non-cancerous)** from 30 numeric measurements taken from digitised images of a breast mass.

The complete workflow is implemented in `breast_cancer_classification.ipynb` and reproduced as a standalone script in `breast_cancer_classification.py`:

1. Load the Breast Cancer Wisconsin (Diagnostic) dataset from scikit-learn.
2. Check for missing values and duplicate records.
3. Split the data into training (80%) and test (20%) sets.
4. Standardise features with `StandardScaler`, fitted on the training data only.
5. Build and train a neural network with one hidden layer.
6. Evaluate with accuracy, precision, recall, F1 score and a confusion matrix.
7. Predict individual patients and display the predicted probabilities.

## Dataset

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_breast_cancer()` — Breast Cancer Wisconsin (Diagnostic) |
| Samples | 569 patients |
| Features | 30 numeric features (mean, error and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension) |
| Classes | `0` = Malignant (212 patients), `1` = Benign (357 patients) |
| Missing values | 0 |
| Duplicate rows | 0 |
| Dataset snapshot | `breast_cancer.csv` — 569 rows × 31 columns (30 features + `label`) |

### Train / test split

The split uses `train_test_split(..., test_size=0.2, random_state=2, stratify=y)` so both sets keep the original class ratio.

| Split | Samples | Malignant (0) | Benign (1) |
|---|---:|---:|---:|
| Training | 455 | 170 | 285 |
| Testing | 114 | 42 | 72 |

## Model

| Item | Value |
|---|---|
| Architecture | `Input(30) → Flatten → Dense(20, ReLU) → Dense(2, Softmax)` |
| Parameters | 662 (620 hidden + 42 output) |
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Epochs | 10 |
| Batch size | 32 |
| Validation | 10% of the training data (`validation_split=0.1`) |
| Random seed | 3 |

The Softmax output layer produces probabilities for the two classes that sum to 1.0.

## Results

Results below are from the executed notebook in this folder (seed = 3, 10 epochs).

| Metric | Value |
|---|---|
| Test loss | 0.1014 |
| **Test accuracy** | **0.9649 (96.49%)** |
| Precision (weighted) | 0.9649 |
| Recall (weighted) | 0.9649 |
| F1 score (weighted) | 0.9649 |
| Malignant recall (sensitivity) | 0.9524 |

The manual's expected outcome for this project is accuracy above 90%; the model achieves **96.49%** on the 114-patient test set.

### Per-class metrics

| Class | Precision | Recall | F1 score | Support |
|---|---:|---:|---:|---:|
| Malignant (0) | 0.9524 | 0.9524 | 0.9524 | 42 |
| Benign (1) | 0.9722 | 0.9722 | 0.9722 | 72 |
| Macro average | 0.9623 | 0.9623 | 0.9623 | 114 |
| Weighted average | 0.9649 | 0.9649 | 0.9649 | 114 |

### Confusion matrix

Rows = actual class, columns = predicted class.

| | Predicted Malignant | Predicted Benign |
|---|---:|---:|
| **Actual Malignant** | 40 | 2 |
| **Actual Benign** | 2 | 70 |

- **40 of 42** malignant tumours were correctly identified; **2** were predicted as benign (missed cancer — the most critical error in screening).
- **70 of 72** benign tumours were correctly identified; **2** were predicted as malignant (false alarms).
- Total misclassifications: **4 out of 114** patients.

### Training progress (final epoch)

| Metric | Value |
|---|---|
| Training accuracy | 0.9609 |
| Validation accuracy | 0.9348 |
| Validation loss | 0.1210 |

### Single-patient predictions

| Patient | Actual class | Malignant probability | Benign probability | Predicted class |
|---|---|---:|---:|---|
| Patient A | Benign (1) | 0.0062 | 0.9938 | Benign (non-cancerous) |
| Patient B | Malignant (0) | 0.9298 | 0.0702 | Malignant (cancerous) |

## Files in this folder

| File | Description |
|---|---|
| `breast_cancer_classification.ipynb` | Main notebook — full workflow with executed outputs, plots and evaluation |
| `breast_cancer_classification.py` | Standalone Python script exported from the notebook; runs the same workflow end-to-end |
| `breast_cancer_model.keras` | Trained Keras model saved after the final run |
| `breast_cancer.csv` | Dataset snapshot used by the notebook (569 × 31) |
| `README.md` | This file |

## Libraries used

All libraries are pre-installed in Google Colab; no separate requirements file is needed.

- `numpy` — numerical operations
- `pandas` — data handling
- `matplotlib` and `seaborn` — plots and confusion-matrix heatmap
- `scikit-learn` — dataset, train/test split, `StandardScaler`, evaluation metrics
- `tensorflow` / `keras` — neural network model

To run locally instead of Colab, install them with:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn tensorflow
```

## How to run

**Option A — Google Colab (recommended)**

1. Open <https://colab.research.google.com> and upload `breast_cancer_classification.ipynb` (File → Upload notebook).
2. Select **Runtime → Run all** (or run the cells top to bottom).
3. The notebook trains the model, prints all metrics, and saves `breast_cancer_model.keras` and `breast_cancer.csv`.

**Option B — Local run**

1. Install the libraries listed above.
2. Run `python breast_cancer_classification.py` for the script version, or open the notebook in Jupyter/VS Code and run all cells.

The `.ipynb` file in this folder is already executed, so its outputs, plots and metrics are visible without re-running. Re-running retrains the model and overwrites the saved model and CSV; metrics may vary slightly with different library versions or hardware.

## Notes and limitations

- This is an **educational project**, not a medical device and not clinical advice.
- The dataset is small (569 patients, single source), and the evaluation uses one 80/20 split without cross-validation or external validation.
- The model is a simple dense network on tabular features; it does not use images or patient history.
- Future work: k-fold cross-validation, larger and multi-centre datasets, explainability (e.g., SHAP), and a simple web application for demonstration.
