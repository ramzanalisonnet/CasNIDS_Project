"""
train_models.py
Trains and saves multiple ML models (Random Forest, XGBoost, SVM, MLP) on the
preprocessed CICIDS2017 data for comparative evaluation.

Usage:
    python src/train_models.py --data_dir data/processed --output_dir models
"""

import argparse
import json
import os
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb


def load_data(data_dir):
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    return X_train, X_test, y_train, y_test


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, num_classes):
    if num_classes == 2:
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=42,
            eval_metric="logloss",
        )
    else:
        model = xgb.XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            n_jobs=-1,
            random_state=42,
            objective="multi:softprob",
            num_class=num_classes,
            eval_metric="mlogloss",
        )
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train, sample_cap=50000, min_per_class=50):
    """
    SVM doesn't scale well to hundreds of thousands of rows -> subsample for tractable
    training time. Note this tradeoff explicitly in your thesis methodology section.

    Subsampling is stratified with a floor: every class keeps at least
    min(min_per_class, its full count) samples, so rare classes (e.g. Heartbleed,
    SQL Injection in CICIDS2017) are never accidentally reduced below what
    CalibratedClassifierCV's internal cross-validation needs. Remaining budget
    is filled by randomly subsampling the abundant classes.
    """
    y_train = np.asarray(y_train)
    rng = np.random.RandomState(42)
    classes, counts = np.unique(y_train, return_counts=True)

    selected_idx = []
    for c, cnt in zip(classes, counts):
        idx = np.where(y_train == c)[0]
        take = min(cnt, min_per_class)
        chosen = idx if cnt <= take else rng.choice(idx, size=take, replace=False)
        selected_idx.append(chosen)
    selected_idx = np.concatenate(selected_idx)

    remaining_budget = sample_cap - len(selected_idx)
    if remaining_budget > 0:
        all_idx = np.arange(len(y_train))
        remaining_idx = np.setdiff1d(all_idx, selected_idx)
        extra = (
            rng.choice(remaining_idx, size=remaining_budget, replace=False)
            if len(remaining_idx) > remaining_budget
            else remaining_idx
        )
        selected_idx = np.concatenate([selected_idx, extra])

    X_sub, y_sub = X_train[selected_idx], y_train[selected_idx]

    # Size CV folds to the smallest class actually present in the subsample,
    # so calibration never requests more folds than a class has examples for.
    _, sub_counts = np.unique(y_sub, return_counts=True)
    min_class_count = int(sub_counts.min())
    cv_folds = min(3, min_class_count)

    if cv_folds < 2:
        print(f"  [WARNING] rarest class has only {min_class_count} sample(s) even after "
              "preserving all its data - calibrated probabilities skipped for this class; "
              "ROC-AUC involving it may be unreliable. Report this in your Limitations section.")
        base = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
        base.fit(X_sub, y_sub)
        return base  # no calibration wrapper; predict_proba unavailable, predict() still works

    base = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
    model = CalibratedClassifierCV(base, cv=cv_folds)
    model.fit(X_sub, y_sub)
    return model


def train_mlp(X_train, y_train):
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=100,
        early_stopping=True,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary",
                     help="Must match the --mode used in preprocess.py")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--output_dir", default="models")
    ap.add_argument("--skip_svm", action="store_true", help="SVM is slowest; skip during quick iteration")
    args = ap.parse_args()

    # Match preprocess.py's mode-specific subfolder layout
    args.data_dir = os.path.join(args.data_dir, args.mode)
    args.output_dir = os.path.join(args.output_dir, args.mode)

    os.makedirs(args.output_dir, exist_ok=True)
    X_train, X_test, y_train, y_test = load_data(args.data_dir)
    num_classes = len(np.unique(y_train))
    print(f"Loaded data: {X_train.shape[0]} train / {X_test.shape[0]} test, {num_classes} classes")

    timings = {}

    print("\n[1/4] Training Random Forest...")
    t0 = time.time()
    rf = train_random_forest(X_train, y_train)
    timings["random_forest"] = time.time() - t0
    joblib.dump(rf, os.path.join(args.output_dir, "random_forest.pkl"))
    print(f"  done in {timings['random_forest']:.1f}s")

    print("\n[2/4] Training XGBoost...")
    t0 = time.time()
    xgb_model = train_xgboost(X_train, y_train, num_classes)
    timings["xgboost"] = time.time() - t0
    xgb_model.save_model(os.path.join(args.output_dir, "xgboost.json"))
    print(f"  done in {timings['xgboost']:.1f}s")

    if not args.skip_svm:
        print("\n[3/4] Training SVM (subsampled for tractability)...")
        t0 = time.time()
        svm_model = train_svm(X_train, y_train)
        timings["svm"] = time.time() - t0
        joblib.dump(svm_model, os.path.join(args.output_dir, "svm.pkl"))
        print(f"  done in {timings['svm']:.1f}s")
    else:
        print("\n[3/4] Skipping SVM (--skip_svm set)")

    print("\n[4/4] Training MLP (Neural Net)...")
    t0 = time.time()
    mlp = train_mlp(X_train, y_train)
    timings["mlp"] = time.time() - t0
    joblib.dump(mlp, os.path.join(args.output_dir, "mlp.pkl"))
    print(f"  done in {timings['mlp']:.1f}s")

    with open(os.path.join(args.output_dir, "training_timings.json"), "w") as f:
        json.dump(timings, f, indent=2)

    print("\n--- Training complete. Timings (seconds): ---")
    for k, v in timings.items():
        print(f"  {k}: {v:.1f}s")
    print(f"\nModels saved to {args.output_dir}/")
    print("Next: run evaluation/evaluate.py to compare all models")


if __name__ == "__main__":
    main()
