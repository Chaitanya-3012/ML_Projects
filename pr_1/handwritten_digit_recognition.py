# -*- coding: utf-8 -*-
"""Project 1 - Handwritten Digit Recognition Using Neural Networks (MNIST).

Standalone script equivalent to ``Handwritten_Digit_Recognition.ipynb``.
It runs the complete workflow from the command line:

    load MNIST -> explore -> normalise -> build dense network -> train 10 epochs
    -> evaluate on the 10,000 test images -> per-class metrics -> confusion matrix
    -> predict digit_7.png -> save + reload the model

Architecture : Input (28, 28) -> Flatten (784) -> Dense(50, relu)
               -> Dense(50, relu) -> Dense(10, softmax)   (42,310 parameters)
Training     : Adam, sparse categorical crossentropy, 10 epochs, batch 32,
               validation_split=0.1, seed 3

Run:
    Google Colab :  !python handwritten_digit_recognition.py   (in /content)
    Local        :  python handwritten_digit_recognition.py

Inputs  : ``digit_7.png`` (white handwritten 7 on a black background), looked up
          next to this script or in the current working directory.
Outputs : ``mnist_model.keras`` and ``handwritten_digit_recognition.log``,
          written next to this script. The console output is also saved in
          the log file.
"""

import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import tensorflow as tf
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
SEED = 3
EPOCHS = 10
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.1

SCRIPT_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE_NAME = "digit_7.png"
MODEL_PATH = SCRIPT_DIR / "mnist_model.keras"
LOG_PATH = SCRIPT_DIR / "handwritten_digit_recognition.log"


class Tee:
    """Write everything written to stdout to the console and to a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    keras.utils.set_random_seed(seed)


def find_sample_image():
    """Return the path of digit_7.png (next to this script or in the cwd)."""
    candidates = [SCRIPT_DIR / SAMPLE_IMAGE_NAME, Path.cwd() / SAMPLE_IMAGE_NAME]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"{SAMPLE_IMAGE_NAME} was not found. Searched:\n  - {searched}\n"
        "In Colab, upload digit_7.png to /content (or place it next to this "
        "script) and run the script again."
    )


def load_dataset():
    (X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
    return X_train, y_train, X_test, y_test


def preprocess(X_train, y_train, X_test, y_test):
    X_train = X_train.astype("float32") / 255.0
    X_test = X_test.astype("float32") / 255.0
    y_train = y_train.astype("int32")
    y_test = y_test.astype("int32")
    return X_train, y_train, X_test, y_test


def build_model():
    model = keras.Sequential(
        [
            keras.Input(shape=(28, 28)),
            layers.Flatten(name="flatten"),
            layers.Dense(50, activation="relu", name="hidden_1"),
            layers.Dense(50, activation="relu", name="hidden_2"),
            layers.Dense(10, activation="softmax", name="output"),
        ],
        name="mnist_dense_network",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_digit(image_path, model):
    """Load an image, convert it to MNIST format and return (digit, probabilities)."""
    original = Image.open(image_path).convert("L")                    # grayscale
    resized = original.resize((28, 28), Image.Resampling.LANCZOS)     # 28 x 28
    arr = np.asarray(resized, dtype="float32") / 255.0                # normalise to [0, 1]
    arr_input = arr.reshape(1, 28, 28)                                # (batch, height, width)
    probs = model.predict(arr_input, verbose=0)[0]
    digit = int(np.argmax(probs))
    return digit, probs


def print_confusion_matrix(cm):
    labels = [f"P{d}" for d in range(10)]
    table = pd.DataFrame(cm, index=[f"T{d}" for d in range(10)], columns=labels)
    print(table.to_string())


def print_top_confusions(cm, top_n=8):
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)
    order = np.argsort(cm_off.ravel())[::-1]
    print(f"Most frequent confusions (true -> predicted : count, top {top_n}):")
    shown = 0
    for index in order:
        true_d, pred_d = np.unravel_index(index, cm_off.shape)
        if cm_off[true_d, pred_d] == 0 or shown >= top_n:
            break
        print(f"  {true_d} -> {pred_d} : {cm_off[true_d, pred_d]}")
        shown += 1


def main():
    seed_everything(SEED)
    sample_image = find_sample_image()

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------
    section("ENVIRONMENT")
    print("Python       :", sys.version.split()[0])
    print("TensorFlow   :", tf.__version__)
    print("Keras        :", keras.__version__)
    print("NumPy        :", np.__version__)
    print("pandas       :", pd.__version__)
    print("scikit-learn :", sklearn.__version__)
    print("Seed         :", SEED)
    print("Sample image :", sample_image.resolve())

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    section("1. LOAD THE MNIST DATASET")
    X_train, y_train, X_test, y_test = load_dataset()
    print("X_train shape :", X_train.shape, "| y_train shape:", y_train.shape)
    print("X_test shape  :", X_test.shape, "| y_test shape :", y_test.shape)
    print("Pixel range before scaling :", X_train.min(), "to", X_train.max())
    print("Data type     :", X_train.dtype)
    print("Unique labels (train):", np.unique(y_train))
    print("Unique labels (test) :", np.unique(y_test))

    section("2. EXPLORE THE DATASET - CLASS DISTRIBUTION")
    train_counts = pd.Series(y_train).value_counts().sort_index()
    test_counts = pd.Series(y_test).value_counts().sort_index()
    dist = pd.DataFrame(
        {
            "Digit": train_counts.index,
            "Train count": train_counts.values,
            "Test count": test_counts.values,
        }
    )
    dist["Total"] = dist["Train count"] + dist["Test count"]
    dist["Share (%)"] = (dist["Total"] / dist["Total"].sum() * 100).round(2)
    print(dist.to_string(index=False))

    section("3. PREPROCESS - NORMALISE PIXEL VALUES TO [0, 1]")
    X_train, y_train, X_test, y_test = preprocess(X_train, y_train, X_test, y_test)
    print("Train range after scaling :", X_train.min(), "to", X_train.max())
    print("Test range after scaling  :", X_test.min(), "to", X_test.max())
    print("X_train shape:", X_train.shape, "| X_test shape:", X_test.shape)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    section("4. BUILD THE NEURAL NETWORK")
    model = build_model()
    model.summary()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    n_total = X_train.shape[0]
    n_val = int(round(n_total * VALIDATION_SPLIT))
    n_fit = n_total - n_val

    section("5. TRAIN THE MODEL")
    print(
        f"Training on {n_fit:,} images, validating on the last {n_val:,} training "
        f"images (validation_split={VALIDATION_SPLIT}); the {X_test.shape[0]:,} "
        "test images stay untouched."
    )
    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        verbose=2,
    )

    hist = pd.DataFrame(history.history)
    hist.index = hist.index + 1
    hist.index.name = "Epoch"
    print("\nTraining history:")
    print(hist.round(4).to_string())

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    section("6. EVALUATE ON THE 10,000 TEST IMAGES")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test loss     : {test_loss:.4f}")
    print(f"Test accuracy : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(f"Target        : > 95%  ->  {'PASSED' if test_acc > 0.95 else 'NOT MET'}")

    y_prob = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    print("\nProbability matrix shape:", y_prob.shape)
    print("Row sums (first 5)      :", np.round(y_prob[:5].sum(axis=1), 4))
    print(
        "First test image -> true:", y_test[0], "| predicted:", y_pred[0],
        "| confidence:", f"{y_prob[0].max() * 100:.2f}%",
    )

    acc = accuracy_score(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True, digits=4)
    weighted = report_dict["weighted avg"]
    macro = report_dict["macro avg"]

    section("PER-DIGIT PRECISION / RECALL / F1")
    print(f"Accuracy : {acc:.4f} ({acc * 100:.2f}%)\n")
    print("Classification report (digits 0-9):\n")
    print(classification_report(y_test, y_pred, digits=4))
    print(
        "Weighted averages -> precision: "
        f"{weighted['precision']:.4f} | recall: {weighted['recall']:.4f} | "
        f"F1: {weighted['f1-score']:.4f}"
    )
    print(
        "Macro averages    -> precision: "
        f"{macro['precision']:.4f} | recall: {macro['recall']:.4f} | "
        f"F1: {macro['f1-score']:.4f}"
    )

    section("CONFUSION MATRIX (rows = true label, columns = predicted label)")
    cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))
    print_confusion_matrix(cm)
    errors = int(cm.sum() - np.trace(cm))
    print(
        f"\nCorrect predictions: {int(np.trace(cm))} / {int(cm.sum())} | "
        f"Misclassified: {errors}"
    )
    print_top_confusions(cm)

    # ------------------------------------------------------------------
    # Single-image prediction
    # ------------------------------------------------------------------
    section(f"7. SINGLE-IMAGE PREDICTION - {sample_image.name}")
    digit, probs = predict_digit(sample_image, model)
    print("Predicted digit :", digit)
    print("Confidence      :", f"{probs[digit] * 100:.2f}%")
    print("\nProbability for each digit 0-9:")
    for d, p in enumerate(probs):
        bar = "#" * int(round(p * 40))
        print(f"  {d}: {p * 100:6.2f}%  {bar}")

    # ------------------------------------------------------------------
    # Save and reload
    # ------------------------------------------------------------------
    section("8. SAVE THE MODEL AND VERIFY RELOAD")
    model.save(MODEL_PATH)
    print("Saved model to:", MODEL_PATH.resolve())
    reloaded = keras.models.load_model(MODEL_PATH)
    digit_reloaded, probs_reloaded = predict_digit(sample_image, reloaded)
    print(
        f"Reloaded model prediction for {sample_image.name}: {digit_reloaded} "
        f"({probs_reloaded[digit_reloaded] * 100:.2f}% confidence)"
    )
    assert digit_reloaded == digit, "Reloaded model prediction differs from the original model"
    print("Reload verified: predictions match without retraining.")

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------
    section("MNIST - FINAL RESULTS SNAPSHOT")
    print(
        f"Images               : {n_total} training ({n_fit} fit / {n_val} "
        f"validation), {X_test.shape[0]} test"
    )
    print(f"Model parameters     : {model.count_params():,}")
    print(
        f"Final training acc   : {hist['accuracy'].iloc[-1]:.4f} | "
        f"validation acc: {hist['val_accuracy'].iloc[-1]:.4f}"
    )
    print(
        f"Final training loss  : {hist['loss'].iloc[-1]:.4f} | "
        f"validation loss: {hist['val_loss'].iloc[-1]:.4f}"
    )
    print(f"Test loss            : {test_loss:.4f}")
    print(f"Test accuracy        : {test_acc:.4f} ({test_acc * 100:.2f}%)")
    print(
        f"Weighted P / R / F1  : {weighted['precision']:.4f} / "
        f"{weighted['recall']:.4f} / {weighted['f1-score']:.4f}"
    )
    print(
        f"Macro P / R / F1     : {macro['precision']:.4f} / "
        f"{macro['recall']:.4f} / {macro['f1-score']:.4f}"
    )
    print(
        f"Correct / total test : {int(np.trace(cm))} / {int(cm.sum())} | "
        f"misclassified: {errors}"
    )
    print(
        f"{sample_image.name} predicted: {digit} "
        f"({probs[digit] * 100:.2f}% confidence)"
    )
    print(f"\nConsole log saved to: {LOG_PATH.resolve()}")


if __name__ == "__main__":
    original_stdout = sys.stdout
    with open(LOG_PATH, "w", encoding="utf-8") as log_file:
        sys.stdout = Tee(original_stdout, log_file)
        try:
            main()
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout
