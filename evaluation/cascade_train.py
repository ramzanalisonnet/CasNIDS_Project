"""
cascade_train.py
Implements the Two-Stage Cascaded Classification Framework with
Macro-F1-Guided Rebalancing (Algorithm 1 in the paper).

This version uses a SINGLE shared train/validation split (stratified on the
full multiclass label) for both stages, and selects the Stage-1 decision
threshold by the metric that actually matters: end-to-end macro-F1 across
all classes, routed through the real trained Stage-2 model on the
validation set. An earlier version selected the threshold using overall
binary F1, which is itself dominated by the largest attack classes (the
same weighted-metric blind spot this paper's whole argument is about) and
consequently never moved the threshold away from the default 0.5.

Usage:
    python evaluation/cascade_train.py --data_dir data/processed --model_dir models
"""

import argparse
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb


def stratified_floor_rebalance(X, y, floor=50, budget=50000, seed=42):
    rng = np.random.RandomState(seed)
    classes, counts = np.unique(y, return_counts=True)
    selected = []
    for c, cnt in zip(classes, counts):
        idx = np.where(y == c)[0]
        take = min(cnt, floor)
        chosen = idx if cnt <= take else rng.choice(idx, size=take, replace=False)
        selected.append(chosen)
    selected = np.concatenate(selected)

    remaining_budget = budget - len(selected)
    if remaining_budget > 0:
        all_idx = np.arange(len(y))
        remaining = np.setdiff1d(all_idx, selected)
        extra = (rng.choice(remaining, size=remaining_budget, replace=False)
                 if len(remaining) > remaining_budget else remaining)
        selected = np.concatenate([selected, extra])
    return X[selected], y[selected]


def train_candidate(name, X_train, y_train, num_classes):
    if name == "random_forest":
        m = RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1,
                                    random_state=42, class_weight="balanced")
        m.fit(X_train, y_train)
        return m
    if name == "xgboost":
        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                               n_jobs=-1, random_state=42,
                               objective="multi:softprob", num_class=num_classes,
                               eval_metric="mlogloss")
        m.fit(X_train, y_train)
        return m
    if name == "svm":
        base = LinearSVC(class_weight="balanced", max_iter=5000, random_state=42)
        _, counts = np.unique(y_train, return_counts=True)
        cv = min(3, int(counts.min()))
        if cv < 2:
            base.fit(X_train, y_train)
            return base
        m = CalibratedClassifierCV(base, cv=cv)
        m.fit(X_train, y_train)
        return m
    if name == "mlp":
        m = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                           max_iter=100, early_stopping=True, random_state=42)
        m.fit(X_train, y_train)
        return m
    raise ValueError(name)


def route_and_score(stage1, threshold, stage2, stage2_to_orig, X, y_true_multiclass):
    """Runs the full two-stage pipeline at a given Stage-1 threshold and
    returns end-to-end macro-F1 against ground-truth multiclass labels."""
    proba = stage1.predict_proba(X)[:, 1]
    stage1_pred = (proba >= threshold).astype(int)
    final_pred = np.zeros_like(y_true_multiclass)
    attack_idx = np.where(stage1_pred == 1)[0]
    if len(attack_idx) > 0:
        raw = stage2.predict(X[attack_idx])
        final_pred[attack_idx] = np.array([stage2_to_orig[p] for p in raw])
    return f1_score(y_true_multiclass, final_pred, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--floor", type=int, default=50)
    ap.add_argument("--budget", type=int, default=50000)
    args = ap.parse_args()

    mc_dir = os.path.join(args.data_dir, "multiclass")
    X_train_full = np.load(os.path.join(mc_dir, "X_train.npy"))
    y_train_full = np.load(os.path.join(mc_dir, "y_train.npy"))
    X_test = np.load(os.path.join(mc_dir, "X_test.npy"))
    y_test = np.load(os.path.join(mc_dir, "y_test.npy"))

    # ONE shared split, stratified on the full multiclass label, used by both stages.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=42, stratify=y_train_full
    )

    out_dir = os.path.join(args.model_dir, "cascade")
    os.makedirs(out_dir, exist_ok=True)

    # ---- Stage 1: binary filter, trained on the shared split ----
    print("Training Stage 1 (binary filter)...")
    y_tr_bin = (y_tr != 0).astype(int)
    stage1 = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                                n_jobs=-1, random_state=42, eval_metric="logloss")
    stage1.fit(X_tr, y_tr_bin)
    stage1.save_model(os.path.join(out_dir, "stage1_xgboost.json"))

    # ---- Stage 2: rebalanced attack-type classifier, trained on the SAME split's
    #      attack-only rows ----
    attack_mask = y_tr != 0
    X_tr_atk_orig, y_tr_atk_orig = X_tr[attack_mask], y_tr[attack_mask]

    original_classes = np.unique(y_tr_atk_orig)
    orig_to_stage2 = {orig: i for i, orig in enumerate(original_classes)}
    stage2_to_orig = {i: orig for orig, i in orig_to_stage2.items()}
    y_tr_atk = np.array([orig_to_stage2[v] for v in y_tr_atk_orig])
    joblib.dump(stage2_to_orig, os.path.join(out_dir, "stage2_label_map.pkl"))
    print(f"Stage 2 label space: {len(original_classes)} attack classes -> 0..{len(original_classes)-1}")

    X_tr_bal, y_tr_bal = stratified_floor_rebalance(X_tr_atk_orig, y_tr_atk, args.floor, args.budget)
    num_classes = len(original_classes)

    print("Training Stage-2 candidates...")
    best_name, best_model, best_score = None, None, -1
    for name in ["random_forest", "xgboost", "svm", "mlp"]:
        print(f"  {name}...")
        m = train_candidate(name, X_tr_bal, y_tr_bal, num_classes)
        # Score candidates by END-TO-END macro-F1 on the validation split (via Stage 1
        # at default 0.5), not an isolated attack-only score, so model selection
        # reflects real deployed performance from the start.
        score = route_and_score(stage1, 0.5, m, stage2_to_orig, X_val, y_val)
        print(f"    end-to-end validation macro-F1 (threshold=0.5): {score:.4f}")
        if score > best_score:
            best_name, best_model, best_score = name, m, score

    print(f"\nSelected Stage-2 model: {best_name} (end-to-end val macro-F1 = {best_score:.4f})")
    joblib.dump(best_model, os.path.join(out_dir, f"stage2_{best_name}.pkl"))

    # ---- Threshold sweep, judged by actual end-to-end macro-F1 on validation ----
    print("\nSweeping Stage-1 threshold, scored by END-TO-END macro-F1 (not binary F1)...")
    best_thresh, best_thresh_score = 0.5, -1
    for t in np.arange(0.05, 0.55, 0.05):
        score = route_and_score(stage1, t, best_model, stage2_to_orig, X_val, y_val)
        print(f"  threshold={t:.2f}: end-to-end macro-F1={score:.4f}")
        if score > best_thresh_score:
            best_thresh, best_thresh_score = t, score
    default_score = route_and_score(stage1, 0.5, best_model, stage2_to_orig, X_val, y_val)
    print(f"\nSelected Stage-1 threshold: {best_thresh:.2f} "
          f"(end-to-end validation macro-F1 = {best_thresh_score:.4f}, "
          f"vs. default 0.5 = {default_score:.4f})")
    joblib.dump(best_thresh, os.path.join(out_dir, "stage1_threshold.pkl"))

    # ---- Final held-out test evaluation ----
    test_score = route_and_score(stage1, best_thresh, best_model, stage2_to_orig, X_test, y_test)
    print(f"\nFinal end-to-end TEST macro-F1: {test_score:.4f}")
    print("Compare this directly against Table 2's flat-model macro-F1 values "
          "(e.g. flat XGBoost = 0.87) for the paper.")


if __name__ == "__main__":
    main()