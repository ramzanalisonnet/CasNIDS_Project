"""
evaluate.py
Loads trained models, evaluates them on the held-out test set, and produces
all the artifacts you need for the thesis Results chapter:
  - Per-model classification report (precision/recall/F1)
  - Confusion matrices (saved as PNGs)
  - ROC-AUC curves (binary mode) or macro-averaged ROC (multiclass)
  - Inference latency benchmark (for the "real-time feasibility" discussion)
  - A single comparison table (CSV) across all models

Usage:
    python evaluation/evaluate.py --data_dir data/processed --model_dir models --output_dir evaluation/results
"""

import argparse
import json
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def load_data(data_dir):
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    return X_test, y_test


def load_models(model_dir):
    models = {}
    if os.path.exists(os.path.join(model_dir, "random_forest.pkl")):
        models["Random Forest"] = joblib.load(os.path.join(model_dir, "random_forest.pkl"))
    if os.path.exists(os.path.join(model_dir, "svm.pkl")):
        models["SVM"] = joblib.load(os.path.join(model_dir, "svm.pkl"))
    if os.path.exists(os.path.join(model_dir, "mlp.pkl")):
        models["Neural Net (MLP)"] = joblib.load(os.path.join(model_dir, "mlp.pkl"))
    if os.path.exists(os.path.join(model_dir, "xgboost.json")):
        xgb_model = xgb.XGBClassifier()
        xgb_model.load_model(os.path.join(model_dir, "xgboost.json"))
        models["XGBoost"] = xgb_model
    return models


def benchmark_latency(model, X_test, n_samples=1000):
    """Average per-sample inference time in milliseconds - key for the 'real-time feasibility' claim."""
    n = min(n_samples, len(X_test))
    sample = X_test[:n]
    t0 = time.time()
    model.predict(sample)
    elapsed = time.time() - t0
    return (elapsed / n) * 1000  # ms per sample


def evaluate_model(name, model, X_test, y_test, output_dir, num_classes):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    roc_auc = None
    try:
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
            if num_classes == 2:
                roc_auc = roc_auc_score(y_test, y_proba[:, 1])
            else:
                roc_auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
    except Exception as e:
        print(f"  (ROC-AUC skipped for {name}: {e})")

    latency_ms = benchmark_latency(model, X_test)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax, cmap="Blues", colorbar=True)
    ax.set_title(f"Confusion Matrix - {name}")
    plt.tight_layout()
    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(os.path.join(output_dir, f"confusion_matrix_{safe_name}.png"), dpi=150)
    plt.close()

    report_txt = classification_report(y_test, y_pred, zero_division=0)
    with open(os.path.join(output_dir, f"classification_report_{safe_name}.txt"), "w") as f:
        f.write(f"=== {name} ===\n\n")
        f.write(report_txt)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    if roc_auc is not None:
        print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Avg inference latency: {latency_ms:.3f} ms/sample")

    return {
        "model": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "latency_ms_per_sample": latency_ms,
    }


def plot_comparison_bar(results_df, output_dir):
    metrics = ["accuracy", "precision", "recall", "f1_score"]
    fig, ax = plt.subplots(figsize=(10, 6))
    results_df.set_index("model")[metrics].plot(kind="bar", ax=ax)
    ax.set_title("Model Comparison Across Metrics")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary",
                     help="Must match the --mode used in preprocess.py / train_models.py")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--output_dir", default="evaluation/results")
    args = ap.parse_args()

    # Match preprocess.py / train_models.py's mode-specific subfolder layout
    args.data_dir = os.path.join(args.data_dir, args.mode)
    args.model_dir = os.path.join(args.model_dir, args.mode)
    args.output_dir = os.path.join(args.output_dir, args.mode)
    os.makedirs(args.output_dir, exist_ok=True)
    X_test, y_test = load_data(args.data_dir)
    num_classes = len(np.unique(y_test))
    models = load_models(args.model_dir)

    if not models:
        print("No trained models found. Run src/train_models.py first.")
        return

    results = []
    for name, model in models.items():
        result = evaluate_model(name, model, X_test, y_test, args.output_dir, num_classes)
        results.append(result)

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False)
    results_df.to_csv(os.path.join(args.output_dir, "model_comparison.csv"), index=False)
    plot_comparison_bar(results_df, args.output_dir)

    print("\n\n=== FINAL COMPARISON TABLE (also saved as CSV) ===")
    print(results_df.to_string(index=False))
    print(f"\nAll results, plots, and reports saved to {args.output_dir}/")
    print("Use model_comparison.csv and the confusion matrix PNGs directly in your thesis Results chapter.")


if __name__ == "__main__":
    main()
