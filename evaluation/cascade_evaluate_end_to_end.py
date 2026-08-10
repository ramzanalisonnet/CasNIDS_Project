"""
cascade_evaluate_end_to_end.py
Evaluates the DEPLOYED cascade (Stage 1 predictions feeding Stage 2, not
ground-truth routing) on the full test set, producing a macro-F1 across all
15 original classes directly comparable to the flat-model baseline in the
paper's Table 2.

Usage:
    python evaluation/cascade_evaluate_end_to_end.py --data_dir data/processed --model_dir models
"""

import argparse
import os

import joblib
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay, classification_report, f1_score
)
import matplotlib.pyplot as plt
import xgboost as xgb


def load_stage1(model_dir):
    path = os.path.join(model_dir, "cascade")
    m = xgb.XGBClassifier()
    m.load_model(os.path.join(path, "stage1_xgboost.json"))
    threshold = joblib.load(os.path.join(path, "stage1_threshold.pkl"))
    print(f"Using calibrated Stage-1 threshold: {threshold:.2f}")
    return m, threshold


def load_stage2(model_dir):
    cascade_dir = os.path.join(model_dir, "cascade")
    files = [
        f for f in os.listdir(cascade_dir)
        if f.startswith("stage2_") and f.endswith(".pkl") and f != "stage2_label_map.pkl"
    ]
    if not files:
        raise FileNotFoundError("No stage2_*.pkl model found — run cascade_train.py first.")
    model_path = os.path.join(cascade_dir, files[0])
    print(f"Loading Stage-2 model: {files[0]}")
    return joblib.load(model_path), joblib.load(os.path.join(cascade_dir, "stage2_label_map.pkl"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--output_dir", default="evaluation/results/cascade")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Full multiclass test set (ground truth, all 15 classes, including BENIGN)
    mc_dir = os.path.join(args.data_dir, "multiclass")
    X_test = np.load(os.path.join(mc_dir, "X_test.npy"))
    y_test_true = np.load(os.path.join(mc_dir, "y_test.npy"))  # original labels 0..14

    stage1, stage1_threshold = load_stage1(args.model_dir)
    stage2, stage2_to_orig = load_stage2(args.model_dir)

    # Stage 1 predicts BENIGN(0) vs ATTACK(1) using the calibrated threshold
    # rather than the default 0.5 cutoff, to favor recall on rare attack classes.
    stage1_proba = stage1.predict_proba(X_test)[:, 1]
    stage1_pred = (stage1_proba >= stage1_threshold).astype(int)

    final_pred = np.zeros_like(y_test_true)  # default BENIGN (0)
    attack_idx = np.where(stage1_pred == 1)[0]

    if len(attack_idx) > 0:
        stage2_raw_pred = stage2.predict(X_test[attack_idx])
        # Map Stage-2's contiguous 0..13 predictions back to original 1..14 label space
        stage2_mapped_pred = np.array([stage2_to_orig[p] for p in stage2_raw_pred])
        final_pred[attack_idx] = stage2_mapped_pred

    # ---- End-to-end metrics across all 15 original classes ----
    macro_f1 = f1_score(y_test_true, final_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test_true, final_pred, average="weighted", zero_division=0)

    print(f"\n=== End-to-End Cascade Evaluation (full 15-class test set) ===")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")
    print(f"\nDirectly compare Macro F1 above to Table 2's flat-model macro-F1 values "
          f"(e.g. flat XGBoost = 0.87) — this IS the apples-to-apples number for the paper.")

    report = classification_report(y_test_true, final_pred, zero_division=0)
    with open(os.path.join(args.output_dir, "end_to_end_classification_report.txt"), "w") as f:
        f.write("=== Cascade Framework: End-to-End Evaluation ===\n\n")
        f.write(f"Macro F1: {macro_f1:.4f}\nWeighted F1: {weighted_f1:.4f}\n\n")
        f.write(report)
    print(report)

    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay.from_predictions(y_test_true, final_pred, ax=ax, cmap="Blues", colorbar=True)
    ax.set_title("End-to-End Cascade Confusion Matrix (15 classes)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "end_to_end_confusion_matrix.png"), dpi=200)
    plt.close()

    print(f"\nSaved report and confusion matrix to {args.output_dir}/")


if __name__ == "__main__":
    main()