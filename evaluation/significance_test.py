"""
significance_test.py
Statistical significance testing for the flat-baseline vs. cascade-framework
comparison, addressing the reviewer's #1 major-revision item: "the macro-F1
gain is a point estimate on one split, which is not enough for a firm claim."

Two tests are run:
  1. McNemar's test - compares whether the cascade and the flat baseline
     disagree on which samples they get right, in a way that's unlikely
     under the null hypothesis that they're equally accurate.
  2. Bootstrap confidence intervals - resamples the test set with
     replacement many times, recomputes macro-F1 for both systems each
     time, and reports the resulting distribution and CI on the
     improvement (cascade macro-F1 minus flat macro-F1).

Usage:
    python evaluation/significance_test.py --data_dir data/processed --model_dir models
"""

import argparse
import os

import joblib
import numpy as np
import xgboost as xgb
from scipy import stats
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


def mcnemar_test(y_true, pred_a, pred_b):
    """
    Manual McNemar's test with continuity correction (no extra dependency
    beyond scipy, which is already required by scikit-learn).

    n01: A correct, B incorrect
    n10: A incorrect, B correct
    Tests whether these two disagreement counts are significantly different.
    """
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)

    n01 = int(np.sum(a_correct & ~b_correct))  # A right, B wrong
    n10 = int(np.sum(~a_correct & b_correct))  # A wrong, B right

    n_disagree = n01 + n10
    if n_disagree == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0,
                "note": "No disagreements between the two systems - test undefined."}

    if n_disagree < 25:
        # Exact binomial test is more reliable for small disagreement counts
        p_value = 2 * stats.binom.cdf(min(n01, n10), n_disagree, 0.5)
        p_value = min(p_value, 1.0)
        stat_note = "exact binomial (small n_disagree)"
        statistic = None
    else:
        statistic = (abs(n01 - n10) - 1) ** 2 / n_disagree  # continuity-corrected
        p_value = 1 - stats.chi2.cdf(statistic, df=1)
        stat_note = "chi-square with continuity correction"

    return {
        "n01_A_right_B_wrong": n01,
        "n10_A_wrong_B_right": n10,
        "statistic": statistic,
        "p_value": p_value,
        "method": stat_note,
    }


def bootstrap_macro_f1_diff(y_true, pred_a, pred_b, n_boot=2000, seed=42):
    """
    Resamples the test set with replacement n_boot times, recomputing
    macro-F1 for both systems each time, to get a confidence interval on
    the improvement (B - A) rather than relying on a single point estimate.
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs = []
    a_scores = []
    b_scores = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        f1_a = f1_score(y_true[idx], pred_a[idx], average="macro", zero_division=0)
        f1_b = f1_score(y_true[idx], pred_b[idx], average="macro", zero_division=0)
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

    print("Loading flat baseline (XGBoost) and cascade framework...")
    flat_model = load_flat_baseline(args.model_dir)
    stage1, threshold, stage2, stage2_to_orig = load_cascade(args.model_dir)

    print("Generating predictions from both systems on the test set...")
    flat_pred = flat_model.predict(X_test)
    cascade_pred = cascade_predict(stage1, threshold, stage2, stage2_to_orig, X_test)

    print("\n=== McNemar's Test (flat baseline vs. cascade framework) ===")
    mcnemar_result = mcnemar_test(y_test, flat_pred, cascade_pred)
    for k, v in mcnemar_result.items():
        print(f"  {k}: {v}")

    if isinstance(mcnemar_result.get("p_value"), float):
        alpha = 0.05
        if mcnemar_result["p_value"] < alpha:
            print(f"\n  => p < {alpha}: the two systems' disagreement pattern is "
                  "statistically significant, not attributable to chance alone.")
        else:
            print(f"\n  => p >= {alpha}: cannot reject the null hypothesis that "
                  "both systems are equally accurate based on this test alone.")

    print(f"\n=== Bootstrap Confidence Intervals ({args.n_boot} resamples) ===")
    boot_result = bootstrap_macro_f1_diff(y_test, flat_pred, cascade_pred, n_boot=args.n_boot)
    for k, v in boot_result.items():
        print(f"  {k}: {v}")

    ci_low, ci_high = boot_result["improvement_ci95"]
    print(f"\n  => 95% CI on improvement: [{ci_low:.4f}, {ci_high:.4f}]")
    if ci_low > 0:
        print("  => CI excludes zero: the improvement is unlikely to be due to sampling noise.")
    else:
        print("  => CI includes zero: cannot rule out that the improvement is sampling noise "
              "based on this test alone.")

    out_dir = os.path.join("evaluation", "results", "significance")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "significance_test_results.txt"), "w") as f:
        f.write("=== McNemar's Test ===\n")
        for k, v in mcnemar_result.items():
            f.write(f"{k}: {v}\n")
        f.write(f"\n=== Bootstrap CI ({args.n_boot} resamples) ===\n")
        for k, v in boot_result.items():
            f.write(f"{k}: {v}\n")
    print(f"\nResults saved to {out_dir}/significance_test_results.txt")


if __name__ == "__main__":
    main()