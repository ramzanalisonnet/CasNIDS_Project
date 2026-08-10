"""
check_feature_importance.py
Quick diagnostic: inspects which features are driving the Random Forest's
predictions. Run this if your accuracy/ROC-AUC looks suspiciously perfect -
CICIDS2017 is known to have a few features that leak near-total separability
(see Engelen et al. 2021, "Troubleshooting an Intrusion Detection Dataset:
the CICIDS2017 Case Study"). If one or two features dominate, that's worth
discussing explicitly in your thesis rather than presenting 99.9% accuracy
at face value.

Usage:
    python evaluation/check_feature_importance.py --mode binary
"""

import argparse
import os

import joblib
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--top_n", type=int, default=15)
    args = ap.parse_args()

    model_dir = os.path.join(args.model_dir, args.mode)
    model = joblib.load(os.path.join(model_dir, "random_forest.pkl"))
    feature_names = joblib.load(os.path.join(model_dir, "feature_names.pkl"))

    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][: args.top_n]

    print(f"Top {args.top_n} most important features (Random Forest, {args.mode} mode):\n")
    cumulative = 0.0
    for rank, i in enumerate(idx, 1):
        cumulative += importances[i]
        print(f"  {rank:2d}. {feature_names[i]:<35s} {importances[i]:.4f}  (cumulative: {cumulative:.4f})")

    top3_share = sum(sorted(importances, reverse=True)[:3])
    print(f"\nTop 3 features account for {top3_share:.1%} of total importance.")
    if top3_share > 0.6:
        print("This is a WARNING SIGN: a small number of features dominate the model.")
        print("Investigate whether these features plausibly encode attack SEMANTICS")
        print("(e.g. packet size patterns) vs. an artifact of how the dataset/flows")
        print("were generated. Discuss this explicitly in your thesis Limitations.")
    else:
        print("Importance is reasonably distributed across features - good sign for")
        print("generalizability, but still worth a sentence in your Discussion.")


if __name__ == "__main__":
    main()
