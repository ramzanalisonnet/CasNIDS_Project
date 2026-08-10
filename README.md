# CasNID: A Two-Stage Cascade for Imbalanced Network Intrusion Detection

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()
[![Status](https://img.shields.io/badge/status-research--project-orange)]()

Research project implementing and evaluating **CasNID**, a two-stage cascaded classification framework that addresses the gap between weighted and macro-averaged evaluation metrics in imbalanced network intrusion detection. Includes full comparative baselines (Random Forest, XGBoost, SVM, MLP, 1D-CNN), an honest end-to-end evaluated cascade with statistical significance testing, and cross-dataset validation on CICIDS2017 and NSL-KDD.

## Table of Contents

- [Key Finding](#key-finding)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Datasets](#datasets)
- [Full Pipeline — CICIDS2017](#full-pipeline--cicids2017)
- [Full Pipeline — NSL-KDD](#full-pipeline--nsl-kdd-cross-dataset-validation)
- [Key Results Summary](#key-results-summary)
- [Paper](#paper)
- [Known Limitations](#known-limitations)
- [Author](#author)

## Key Finding

> [!IMPORTANT]
> Standard evaluation metrics hide minority-class failure. On CICIDS2017, a flat XGBoost classifier reports **weighted F1 = 1.00** while **macro F1 = 0.87**, and an SVM baseline scores **F1 = 0.00** on four attack categories despite 97% weighted F1. CasNID's cascade-plus-rebalancing architecture raises macro-F1 to **0.9048**, a statistically validated improvement (McNemar's p = 0.024; bootstrap 95% CI [0.002, 0.070]).

## Project Structure

```
nids-project/
├── data/
│   ├── raw/                          # CICIDS2017 source CSVs
│   ├── raw_nslkdd/                   # NSL-KDD KDDTrain+.txt / KDDTest+.txt
│   ├── processed/
│   │   ├── binary/                   # CICIDS2017 binary-mode arrays
│   │   └── multiclass/               # CICIDS2017 multiclass-mode arrays
│   └── processed_nslkdd/
│       ├── binary/
│       └── multiclass/
├── models/
│   ├── binary/                       # RF, XGBoost, SVM, MLP (CICIDS2017 binary)
│   ├── multiclass/                   # RF, XGBoost, SVM, MLP (CICIDS2017 multiclass)
│   └── cascade/                      # Stage-1, Stage-2, threshold, label map
├── models_nslkdd/
│   ├── binary/
│   ├── multiclass/
│   └── cascade/
├── src/
│   ├── preprocess.py                 # CICIDS2017 preprocessing
│   └── train_models.py               # Trains RF/XGBoost/SVM/MLP baselines
├── evaluation/
│   ├── evaluate.py                   # Baseline evaluation (weighted + macro metrics)
│   ├── check_feature_importance.py   # Random Forest feature importance diagnostic
│   ├── preprocess_nslkdd.py          # NSL-KDD preprocessing
│   ├── train_cnn_baseline.py         # 1D-CNN baseline (5th candidate)
│   ├── cascade_train.py              # CasNID Algorithm 1: cascade training
│   ├── cascade_evaluate_end_to_end.py # End-to-end cascade evaluation
│   ├── significance_test.py          # McNemar's test + uniform bootstrap CI
│   ├── stratified_bootstrap.py       # Class-stratified bootstrap CI
│   └── results/                      # Confusion matrices, classification reports, CSVs
│       ├── binary/
│       ├── multiclass/
│       ├── cascade/
│       ├── cnn/
│       └── significance/
├── evaluation_nslkdd/
│   └── results_nslkdd/               # NSL-KDD equivalent outputs
├── paper/
│   ├── CasNID_paper.docx             # Full manuscript (Elsevier format)
│   ├── casnid_tables_equations.docx  # Standalone tables + equations
│   ├── casnid_equations_native.docx  # Native OMML equation objects
│   └── figures/
│       ├── framework_diagram.png     # Fig. 1: CasNID architecture
│       ├── workflow_diagram.png      # Fig. 2: Training/deployment workflow
│       └── graphical_abstract.png    # Elsevier graphical abstract
├── requirements.txt
└── README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pip install tensorflow          # required only for the 1D-CNN baseline
```

**`requirements.txt`:**

```text
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0
matplotlib>=3.7.0
seaborn>=0.12.0
scapy>=2.5.0
joblib>=1.3.0
imbalanced-learn>=0.11.0
tensorflow>=2.15.0
```

## Datasets

| Dataset | Purpose | Source |
|---|---|---|
| **CICIDS2017** | Primary benchmark | Official UNB source, or a current mirror if unavailable. Download `MachineLearningCSV.zip`, place all CSVs in `data/raw/` |
| **NSL-KDD** | Cross-dataset validation | Official UNB source is currently unavailable — use [Kaggle mirror](https://www.kaggle.com/datasets/hassan06/nslkdd) or a GitHub mirror. Place `KDDTrain+.txt` and `KDDTest+.txt` in `data/raw_nslkdd/` |

> [!NOTE]
> Neither dataset is included in this repository due to size and licensing. Both steps above must be completed manually before running the pipeline.

---

## Full Pipeline — CICIDS2017

### 1. Preprocess

```bash
python src/preprocess.py --input_dir data/raw --output_dir data/processed --mode binary
python src/preprocess.py --input_dir data/raw --output_dir data/processed --mode multiclass
```

### 2. Train baseline models (RF, XGBoost, SVM, MLP)

```bash
python src/train_models.py --data_dir data/processed --output_dir models --mode binary
python src/train_models.py --data_dir data/processed --output_dir models --mode multiclass
```

### 3. Train the 1D-CNN baseline (5th candidate)

```bash
python evaluation/train_cnn_baseline.py --data_dir data/processed --model_dir models --mode binary
python evaluation/train_cnn_baseline.py --data_dir data/processed --model_dir models --mode multiclass
```

### 4. Evaluate all baselines

```bash
python evaluation/evaluate.py --data_dir data/processed --model_dir models --output_dir evaluation/results --mode binary
python evaluation/evaluate.py --data_dir data/processed --model_dir models --output_dir evaluation/results --mode multiclass
```

### 5. Feature importance diagnostic

```bash
python evaluation/check_feature_importance.py --mode binary
```

### 6. Train CasNID (Algorithm 1: cascade + rebalancing + macro-F1-guided selection)

```bash
python evaluation/cascade_train.py --data_dir data/processed --model_dir models
```

Trains Stage 1 on the multiclass-mode split, applies stratified-floor rebalancing (floor=50, budget=50,000) to the attack-only subset, trains all four Stage-2 candidates, selects the best by end-to-end validation macro-F1, then sweeps the Stage-1 threshold scored by the same end-to-end criterion.

### 7. Evaluate CasNID end-to-end

```bash
python evaluation/cascade_evaluate_end_to_end.py --data_dir data/processed --model_dir models --output_dir evaluation/results/cascade
```

Routes test data through the actual trained Stage-1 classifier (not ground-truth routing), producing the honest, deployable-system macro-F1 reported in the paper.

### 8. Statistical significance testing

```bash
python evaluation/significance_test.py --data_dir data/processed --model_dir models
python evaluation/stratified_bootstrap.py --data_dir data/processed --model_dir models
```

`significance_test.py` runs McNemar's test and a uniform bootstrap. `stratified_bootstrap.py` resamples within each class to remove rare-class sampling noise from the confidence interval — this is the number reported in the paper (95% CI excludes zero).

---

## Full Pipeline — NSL-KDD (cross-dataset validation)

```bash
python evaluation/preprocess_nslkdd.py --input_dir data/raw_nslkdd --output_dir data/processed_nslkdd --mode binary
python evaluation/preprocess_nslkdd.py --input_dir data/raw_nslkdd --output_dir data/processed_nslkdd --mode multiclass

python src/train_models.py --data_dir data/processed_nslkdd --output_dir models_nslkdd --mode binary
python src/train_models.py --data_dir data/processed_nslkdd --output_dir models_nslkdd --mode multiclass

python evaluation/evaluate.py --data_dir data/processed_nslkdd --model_dir models_nslkdd --output_dir evaluation/results_nslkdd --mode binary
python evaluation/evaluate.py --data_dir data/processed_nslkdd --model_dir models_nslkdd --output_dir evaluation/results_nslkdd --mode multiclass

python evaluation/cascade_train.py --data_dir data/processed_nslkdd --model_dir models_nslkdd
python evaluation/cascade_evaluate_end_to_end.py --data_dir data/processed_nslkdd --model_dir models_nslkdd --output_dir evaluation/results_nslkdd/cascade
```

> [!WARNING]
> CasNID's benefit does **not** transfer on NSL-KDD (cascade macro-F1 ≈ flat baseline macro-F1, both ≈ 0.57). NSL-KDD's official test partition deliberately includes attack-pattern variants absent from training, and CasNID's validation-based selection has no way to anticipate this distribution shift. This is reported and analyzed as a boundary condition in the paper (Section 5.3.5), not hidden.

---

## Key Results Summary

| System | CICIDS2017 Macro F1 | NSL-KDD Macro F1 |
|---|:---:|:---:|
| Flat XGBoost baseline | 0.87 | 0.57 |
| **CasNID (end-to-end)** | **0.9048** | 0.5715 |

| Algorithm | CICIDS2017 Weighted F1 | CICIDS2017 Macro F1 | Latency (ms/sample) |
|---|:---:|:---:|:---:|
| XGBoost | 1.00 | 0.87 | 0.001 |
| Random Forest | 0.99 | 0.78 | 0.037 |
| MLP | 1.00 | 0.75 | 0.007 |
| 1D-CNN | 0.87 | 0.40 | 0.052 |
| SVM | 0.97 | 0.38 | 0.002 |

Full per-class breakdowns, confusion matrices, and significance test output are in `evaluation/results/`.

## Paper

The full manuscript, formatted for Elsevier submission (*Computers & Security*), is in [`paper/CasNID_paper.docx`](paper/CasNID_paper.docx), including Highlights, Graphical Abstract, CRediT statement, Data Availability statement, and AI-assistance disclosure. Figures are in [`paper/figures/`](paper/figures/).

## Known Limitations

*(see paper Section 6 for full discussion)*

- [ ] Single primary benchmark (CICIDS2017); NSL-KDD used for cross-dataset validation only
- [ ] Stratified-floor rebalancing is sample-preserving, not synthetic (no SMOTE comparison run)
- [ ] CasNID's benefit does not transfer under NSL-KDD's distribution-shifted test condition
- [ ] No formal comparison against deep sequence architectures on raw packet input (1D-CNN baseline uses the same tabular features as other candidates, by design, for a fair comparison)

## Author

**Ramzan Ali Sonnet**
School of Computer Science, Nanjing University of Posts and Telecommunications
