"""
train_cnn_baseline.py
Trains and evaluates a lightweight 1D-CNN baseline on the SAME preprocessed
tabular features used by the other four baseline algorithms (Random Forest,
XGBoost, SVM, MLP), for a fair, like-for-like comparison rather than a deep
sequence model requiring a different feature representation.

The feature vector (77 features for CICIDS2017, 122 for NSL-KDD after
one-hot encoding) is treated as a 1D sequence with a single channel, and a
small stack of Conv1D layers extracts local feature-interaction patterns
before a dense classification head. This is deliberately lightweight
(three conv blocks, <100k parameters) to keep it a fair comparison against
the existing tabular baselines rather than a heavyweight architecture that
would confound "does depth help" with "does more compute help".

Usage:
    python evaluation/train_cnn_baseline.py --data_dir data/processed --model_dir models --mode binary
    python evaluation/train_cnn_baseline.py --data_dir data/processed --model_dir models --mode multiclass
"""

import argparse
import json
import os
import time

import joblib
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, f1_score,
    precision_score, recall_score, accuracy_score, roc_auc_score,
)
import matplotlib.pyplot as plt

try:
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
except ImportError:
    raise ImportError(
        "TensorFlow is required for the CNN baseline. Install with:\n"
        "    pip install tensorflow --break-system-packages\n"
        "(drop --break-system-packages on Windows)"
    )


def build_1d_cnn(input_dim, num_classes):
    """A deliberately lightweight 1D-CNN: three Conv1D blocks with
    increasing filters, global pooling, and a small dense head. Kept small
    on purpose so parameter count is comparable in spirit to the MLP
    baseline (128,64) rather than a heavyweight architecture."""
    inputs = layers.Input(shape=(input_dim, 1))

    x = layers.Conv1D(32, kernel_size=5, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=5, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)

    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    if num_classes == 2:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss = "sparse_categorical_crossentropy"

    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss=loss, metrics=["accuracy"])
    return model, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=512)
    args = ap.parse_args()

    data_dir = os.path.join(args.data_dir, args.mode)
    model_dir = os.path.join(args.model_dir, "cnn", args.mode)
    results_dir = os.path.join("evaluation", "results", "cnn", args.mode)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    print(f"Loading {args.mode} data from {data_dir}...")
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))

    num_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    print(f"Input dim: {input_dim}, classes: {num_classes}, "
          f"train: {X_train.shape[0]}, test: {X_test.shape[0]}")

    # Reshape to (samples, features, 1) - single-channel 1D sequence
    X_train_cnn = X_train.reshape(-1, input_dim, 1).astype("float32")
    X_test_cnn = X_test.reshape(-1, input_dim, 1).astype("float32")

    # Class weighting, consistent with the balanced-weighting approach used
    # by the other baselines (RF/SVM class_weight="balanced")
    classes, counts = np.unique(y_train, return_counts=True)
    total = len(y_train)
    class_weight = {int(c): total / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    print(f"Class weights: {class_weight}")

    model, loss_fn = build_1d_cnn(input_dim, num_classes)
    model.summary()

    y_train_fit = y_train.astype("float32") if num_classes == 2 else y_train

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    print("\nTraining 1D-CNN baseline...")
    t0 = time.time()
    history = model.fit(
        X_train_cnn, y_train_fit,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=2,
    )
    train_time = time.time() - t0
    print(f"Training completed in {train_time:.1f}s ({len(history.history['loss'])} epochs)")

    model.save(os.path.join(model_dir, "cnn_model.keras"))
    with open(os.path.join(model_dir, "training_time.json"), "w") as f:
        json.dump({"train_seconds": train_time, "epochs_run": len(history.history["loss"])}, f, indent=2)

    # ---- Evaluation, same metrics as the other baselines for direct comparison ----
    print("\nEvaluating on test set...")
    if num_classes == 2:
        y_proba = model.predict(X_test_cnn, batch_size=args.batch_size).ravel()
        y_pred = (y_proba >= 0.5).astype(int)
        roc_auc = roc_auc_score(y_test, y_proba)
    else:
        y_proba_full = model.predict(X_test_cnn, batch_size=args.batch_size)
        y_pred = np.argmax(y_proba_full, axis=1)
        try:
            roc_auc = roc_auc_score(y_test, y_proba_full, multi_class="ovr", average="weighted")
        except Exception as e:
            print(f"(ROC-AUC skipped: {e})")
            roc_auc = None

    acc = accuracy_score(y_test, y_pred)
    prec_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    result = {
        "model": "1D-CNN",
        "accuracy": acc,
        "precision_weighted": prec_w,
        "recall_weighted": rec_w,
        "f1_weighted": f1_w,
        "roc_auc": roc_auc,
    }

    if num_classes > 2:
        f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)
        prec_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
        result.update({"precision_macro": prec_m, "recall_macro": rec_m, "f1_macro": f1_m})

    # Inference latency, same benchmarking convention as evaluate.py
    n = min(1000, len(X_test_cnn))
    sample = X_test_cnn[:n]
    t0 = time.time()
    model.predict(sample, batch_size=n, verbose=0)
    elapsed = time.time() - t0
    latency_ms = (elapsed / n) * 1000
    result["latency_ms_per_sample"] = latency_ms

    print(f"\n=== 1D-CNN Baseline ({args.mode}) ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)

    with open(os.path.join(results_dir, "cnn_results.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(results_dir, "classification_report_cnn.txt"), "w") as f:
        f.write("=== 1D-CNN ===\n\n")
        f.write(report)

    fig, ax = plt.subplots(figsize=(8, 6) if num_classes == 2 else (9, 7))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Confusion Matrix - 1D-CNN ({args.mode})")
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix_cnn.png"), dpi=150)
    plt.close()

    print(f"\nSaved results to {results_dir}/")
    print("Compare f1_weighted / f1_macro above directly against Table 2 and Table 3 "
          "for the paper's fifth baseline row.")


if __name__ == "__main__":
    main()