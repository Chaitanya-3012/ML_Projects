# Results Summary — Breast Cancer Classification using Neural Networks

**Project 2 — Cancer Classification and Prediction Using Neural Networks**

This file freezes the results of the executed notebook `breast_cancer_classification.ipynb` (seed = 3, 10 epochs). All numbers in the README, companion guide, report and presentation should match this summary.

## 1. Run metadata

| Item | Value |
|---|---|
| Notebook | `breast_cancer_classification.ipynb` (12 code cells, 0 errors) |
| Script | `breast_cancer_classification.py` |
| Environment | Google Colab — Python 3.13, TensorFlow / Keras, scikit-learn, NumPy, pandas, Matplotlib, Seaborn |
| Random seed | `SEED = 3` (Python `random`, NumPy, TensorFlow) |
| Saved model | `breast_cancer_model.keras` |
| Dataset snapshot | `breast_cancer.csv` |

## 2. Dataset

| Property | Value |
|---|---|
| Source | `sklearn.datasets.load_breast_cancer()` — Breast Cancer Wisconsin (Diagnostic) |
| Feature matrix | 569 patients × 30 numeric features |
| DataFrame shape | 569 rows × 31 columns (30 features + `label`) |
| Classes | `0` = Malignant — 212 patients (37.26%) |
| | `1` = Benign — 357 patients (62.74%) |
| Missing values | 0 |
| Duplicate rows | 0 (checked before `drop_duplicates()`; shape unchanged at 569 × 31) |
| Features | Mean, error and worst values of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension |

## 3. Train / test split and preprocessing

Split: `train_test_split(X, y, test_size=0.2, random_state=2, stratify=y)`

| Split | Samples | Malignant (0) | Benign (1) |
|---|---:|---:|---:|
| Training | 455 | 170 | 285 |
| Testing | 114 | 42 | 72 |
| **Total** | **569** | **212** | **357** |

- `StandardScaler` fitted on `X_train` only (`fit_transform`) and applied to `X_test` (`transform`) — no data leakage.
- After scaling, training feature means ≈ 0 and standard deviations = 1 (first five features: mean `[0, -0, 0, -0, 0]`, std `[1, 1, 1, 1, 1]`).

## 4. Model architecture

| Layer | Type | Output shape | Parameters |
|---|---|---|---:|
| `input` | InputLayer | (None, 30) | 0 |
| `flatten` | Flatten | (None, 30) | 0 |
| `hidden` | Dense, ReLU | (None, 20) | 620 |
| `output` | Dense, Softmax | (None, 2) | 42 |
| **Total** | | | **662** (all trainable) |

| Training setting | Value |
|---|---|
| Optimizer | Adam |
| Loss | Sparse categorical crossentropy |
| Metric | Accuracy |
| Epochs | 10 |
| Batch size | 32 (13 steps per epoch) |
| Validation split | 0.1 of training data → 409 train / 46 validation samples (13 / 2 batches) |

## 5. Training history (from notebook outputs)

| Epoch | Train accuracy | Train loss | Val accuracy | Val loss |
|---:|---:|---:|---:|---:|
| 1 | 0.6870 | 0.6141 | 0.7391 | 0.4939 |
| 2 | 0.8362 | 0.4006 | 0.8696 | 0.3318 |
| 3 | 0.9071 | 0.2918 | 0.9130 | 0.2486 |
| 4 | 0.9267 | 0.2365 | 0.9130 | 0.2060 |
| 5 | 0.9340 | 0.2036 | 0.9130 | 0.1793 |
| 6 | 0.9389 | 0.1811 | 0.9130 | 0.1613 |
| 7 | 0.9487 | 0.1645 | 0.9130 | 0.1478 |
| 8 | 0.9511 | 0.1515 | 0.9348 | 0.1371 |
| 9 | 0.9609 | 0.1409 | 0.9348 | 0.1284 |
| 10 | 0.9609 | 0.1318 | 0.9348 | 0.1210 |

Both accuracy curves rise and both loss curves fall monotonically; the small train–validation gap at epoch 10 (0.9609 vs 0.9348) shows the compact model is not severely overfitting.

## 6. Test-set results (114 patients)

| Metric | Value |
|---|---:|
| Test loss | 0.1014 |
| **Test accuracy** | **0.9649 (96.49%)** — 110 of 114 correct |
| Precision (weighted) | 0.9649 |
| Recall (weighted) | 0.9649 |
| F1 score (weighted) | 0.9649 |
| Macro average precision / recall / F1 | 0.9623 |
| Malignant recall (sensitivity, class 0) | 0.9524 |

The manual's expected outcome is accuracy above 90%; the model achieves **96.49%**.

### Per-class metrics

| Class | Precision | Recall | F1 score | Support |
|---|---:|---:|---:|---:|
| Malignant (0) | 0.9524 | 0.9524 | 0.9524 | 42 |
| Benign (1) | 0.9722 | 0.9722 | 0.9722 | 72 |
| Macro average | 0.9623 | 0.9623 | 0.9623 | 114 |
| Weighted average | 0.9649 | 0.9649 | 0.9649 | 114 |

### Probability output check

- `model.predict` output shape: `(114, 2)`
- First test patient: `[0.9298, 0.0702]` (Malignant, Benign)
- Sum of probabilities: `1.0` — confirms the Softmax output layer is working correctly.

## 7. Confusion matrix

Rows = actual class, columns = predicted class.

| | Predicted Malignant | Predicted Benign |
|---|---:|---:|
| **Actual Malignant** | **40** (true positive) | **2** (false negative — missed cancer) |
| **Actual Benign** | **2** (false positive — false alarm) | **70** (true negative) |

- **Malignant:** 40 of 42 correctly identified; 2 predicted as Benign — the most critical error in screening.
- **Benign:** 70 of 72 correctly identified; 2 predicted as Malignant — false alarms that would trigger extra testing.
- Total misclassifications: **4 of 114** patients.
- Colab array form: `[[40, 2], [2, 70]]`.

## 8. Single-patient predictions

| Patient | Actual class | Malignant probability | Benign probability | Predicted class |
|---|---|---:|---:|---|
| Patient A | Benign (1) | 0.0062 | 0.9938 | Benign (non-cancerous) |
| Patient B | Malignant (0) | 0.9298 | 0.0702 | Malignant (cancerous) |

Both examples were selected from test-set patients that the model classified correctly. The prediction function scales the raw 30-feature input with the training-fitted `StandardScaler` and applies `argmax` to the Softmax probabilities.

## 9. Figures produced by the notebook

| Figure | Cell | Description |
|---|---|---|
| Learning curves | Cell 8 (0-indexed 7) | Two panels: Model Accuracy and Model Loss, training vs validation over 10 epochs |
| Confusion matrix heatmap | Cell 11 (0-indexed 10) | 2 × 2 annotated heatmap (`Blues`), rows = actual label, columns = predicted label |

## 10. Artifacts in `Submission\pr_2`

| File | Description |
|---|---|
| `breast_cancer_classification.ipynb` | Executed notebook with all outputs, metrics and figures |
| `breast_cancer_classification.py` | Standalone script exported from the notebook |
| `breast_cancer_model.keras` | Trained model (Input → Flatten → Dense → Dense) |
| `breast_cancer.csv` | Dataset snapshot, 569 rows × 31 columns |
| `README.md` | Project overview, run steps and results |
| `Cancer_Classification_Project_Guide.docx` / `.pdf` | Step-by-step companion guide |
| `results_summary.md` | This frozen results summary |

## 11. Notes and limitations

- Educational project only; **not a medical device and not clinical advice**.
- Small single-source dataset (569 patients) and one stratified 80/20 split; no cross-validation or external validation.
- Results depend on library versions and hardware; re-running the notebook retrains the model and may change the last digits slightly.
- The prediction cell emits a harmless scikit-learn `UserWarning` about feature names because the scaler was fitted on a DataFrame and transforms a NumPy array; predictions are unaffected.
- Future work: k-fold cross-validation, larger multi-centre datasets, explainability (e.g., SHAP), threshold tuning to reduce missed malignancies, and a simple demo web application.
