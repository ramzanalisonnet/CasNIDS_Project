"""
stratified_bootstrap.py
A tighter version of the bootstrap confidence interval from significance_test.py.
Instead of resampling the full test set uniformly (which lets some resamples
randomly under-represent or entirely miss ultra-rare classes like Heartbleed
or SQL Injection, inflating the CI width), this resamples WITHIN each class
separately, guaranteeing every class is represented in every resample at
roughly its true proportion. This isolates "how stable is the improvement
given the data we have" from "how much does the CI widen purely because a
resample got unlucky on 2-7-sample classes."

Usage:
    python evaluation/stratified_bootstrap.py --data_dir data/processed --model_dir models
"""

import argparse
import os

import joblib
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score


def load_flat_baseline(model_dir):
    path = os.path.join(model_dir, "multiclass")
    m = xgb.XGBClassifier()
    m.load_model(os.path.join(path, "xgboost.json"))
    return m


def load_cascade(model_dir):
    path = os.path.join(model_dir, "cascade")
    stage1 = xgb.XGBClassifier()
    stage1.load_model(os.path.join(path, "stage1_xgboost.json"))
    threshold = joblib.load(os.path.join(path, "stage1_threshold.pkl"))
    stage2 = joblib.load(os.path.join(path, "stage2_xgboost.pkl"))
    stage2_to_orig = joblib.load(os.path.join(path, "stage2_label_map.pkl"))
    return stage1, threshold, stage2, stage2_to_orig


def cascade_predict(stage1, threshold, stage2, stage2_to_orig, X):
    proba = stage1.predict_proba(X)[:, 1]
    stage1_pred = (proba >= threshold).astype(int)
    final_pred = np.zeros(len(X), dtype=int)
    attack_idx = np.where(stage1_pred == 1)[0]
    if len(attack_idx) > 0:
        raw = stage2.predict(X[attack_idx])
        final_pred[attack_idx] = np.array([stage2_to_orig[p] for p in raw])
    return final_pred


def stratified_bootstrap(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    classes = np.unique(y_true)
    class_indices = {c: np.where(y_true == c)[0] for c in classes}

    diffs, a_scores, b_scores = [], [], []

    for _ in range(n_boot):
        # Resample each class's indices WITH replacement, at its own original
        # count, then concatenate - guarantees every class appears in every
        # resample at exactly its true sample count.
        resampled_idx = np.concatenate([
            rng.choice(idx, size=len(idx), replace=True) for idx in class_indices.values()
        ])
        f1_a = f1_score(y_true[resampled_idx], pred_a[resampled_idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[resampled_idx], pred_b[resampled_idx], average="macro", zero_division=0)
        a_scores.append(f1_a)
        b_scores.append(f1_b)
        diffs.append(f1_b - f1_a)

    diffs = np.array(diffs)
    a_scores = np.array(a_scores)
    b_scores = np.array(b_scores)

    return {
        "flat_baseline_macro_f1_mean": float(a_scores.mean()),
        "flat_baseline_macro_f1_ci95": (float(np.percentile(a_scores, 2.5)),
                                         float(np.percentile(a_scores, 97.5))),
        "cascade_macro_f1_mean": float(b_scores.mean()),
        "cascade_macro_f1_ci95": (float(np.percentile(b_scores, 2.5)),
                                   float(np.percentile(b_scores, 97.5))),
        "improvement_mean": float(diffs.mean()),
        "improvement_ci95": (float(np.percentile(diffs, 2.5)),
                              float(np.percentile(diffs, 97.5))),
        "pct_bootstrap_samples_favoring_cascade": float(np.mean(diffs > 0) * 100),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    mc_dir = os.path.join(args.data_dir, "multiclass")
    X_test = np.load(os.path.join(mc_dir, "X_test.npy"))
    y_test = np.load(os.path.join(mc_dir, "y_test.npy"))

    print("Loading flat baseline and cascade framework...")
    flat_model = load_flat_baseline(args.model_dir)
    stage1, threshold, stage2, stage2_to_orig = load_cascade(args.model_dir)

    print("Generating predictions...")
    flat_pred = flat_model.predict(X_test)
    cascade_pred = cascade_predict(stage1, threshold, stage2, stage2_to_orig, X_test)

    print(f"\nRunning stratified bootstrap ({args.n_boot} resamples, this guarantees "
          "every class appears in every resample)...")
    result = stratified_bootstrap(y_test, flat_pred, cascade_pred, n_boot=args.n_boot)

    print("\n=== Stratified Bootstrap Results ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    ci_low, ci_high = result["improvement_ci95"]
    print(f"\n  => 95% CI on improvement: [{ci_low:.4f}, {ci_high:.4f}]")
    if ci_low > 0:
        print("  => CI excludes zero under stratified resampling: the improvement is "
              "robust once rare-class sampling variance is controlled for.")
    else:
        print("  => CI still includes zero even under stratified resampling.")

    out_dir = os.path.join("evaluation", "results", "significance")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "stratified_bootstrap_results.txt"), "w") as f:
        f.write("=== Stratified Bootstrap Results ===\n")
        for k, v in result.items():
            f.write(f"{k}: {v}\n")
    print(f"\nSaved to {out_dir}/stratified_bootstrap_results.txt")


if __name__ == "__main__":
    main()