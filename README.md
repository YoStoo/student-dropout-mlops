# Student Dropout MLOps Pipeline

End-to-end MLOps pipeline for predicting university student dropout risk, built with **Git + DVC**, **MLflow**, **pytest**, **GitHub Actions**, and **Evidently**.

## Dataset

- **Source:** TripleTen Student Dropout Dataset (`student_dropout_dataset.csv`, 10,000 rows, 19 columns)
- **Task:** Binary classification (`Dropout`: `0` = retained, `1` = dropped out; 76.5% / 23.5% class split)
- **Features (17 total):**
  - **Numeric (10):** `Age`, `Family_Income`, `Study_Hours_per_Day`, `Attendance_Rate`, `Assignment_Delay_Days`, `Travel_Time_Minutes`, `Stress_Index`, `GPA`, `Semester_GPA`, `CGPA`
  - **Categorical (7):** `Gender`, `Internet_Access`, `Part_Time_Job`, `Scholarship`, `Semester`, `Department`, `Parental_Education`
- **Missing values:** ~5% natural missingness in `Family_Income`, `Study_Hours_per_Day`, `Stress_Index`, and `Parental_Education`, handled inside the scikit-learn preprocessing pipeline (median imputation for numeric, most-frequent imputation for categorical).

## Project Structure

```
.
├── .github/workflows/ml_pipeline.yml  # CI/CD pipeline (test -> train quality gate)
├── configs/
│   ├── config.yaml                    # Production training & monitoring config
│   ├── exp1_logreg.yaml               # Experiment 1: LogisticRegression (balanced)
│   ├── exp2_logreg_l2.yaml            # Experiment 2: LogisticRegression (C=0.1)
│   ├── exp3_rf_shallow.yaml           # Experiment 3: RandomForest (max_depth=6)
│   ├── exp4_rf_deep.yaml              # Experiment 4: RandomForest (max_depth=12)
│   └── exp5_gboost.yaml               # Experiment 5: GradientBoosting (lr=0.05)
├── data/raw/
│   └── student_dropout.csv.dvc        # DVC pointer file (raw CSV is gitignored)
├── reports/
│   └── drift_report.html              # Evidently data drift report
├── src/
│   ├── preprocess.py                  # Validation, splitting, ColumnTransformer pipeline
│   ├── train.py                       # Config-driven training + MLflow logging + quality gate
│   ├── evaluate.py                    # Overall + Department subgroup evaluation
│   ├── compare_experiments.py         # MLflow run comparison via mlflow.search_runs()
│   └── monitor_drift.py               # Evidently DataDriftPreset check + threshold alert
├── tests/
│   ├── test_preprocess.py             # 7 unit tests (imputation, encoding, immutability, errors)
│   ├── test_data.py                   # 4 data validation tests on tracked dataset
│   ├── test_model.py                  # 3 model behavior & minimum performance tests
│   ├── test_training.py               # 5 tests (per-experiment model files, quality gate before saving)
│   └── test_monitoring.py             # 2 tests (drift report uses configured 0.25 threshold)
├── MONITORING.md                      # Written drift analysis and action plan
├── pytest.ini
└── requirements.txt                   # Pinned Python 3.11 dependencies
```

## Setup

```bash
git clone https://github.com/YoStoo/student-dropout-mlops.git
cd student-dropout-mlops

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pull Data with DVC

The raw dataset is tracked with DVC (`data/raw/student_dropout.csv.dvc`) and excluded from Git via `.gitignore`. The default DVC remote (`storage` in `.dvc/config`) is external, public, read-only HTTPS storage hosted on Cloudflare Workers, completely outside this Git repository, so `dvc pull` works right after cloning with no credentials:

```
https://student-dropout-dvc.bitaxeradar.workers.dev
```


```bash
dvc pull
```

## Training & MLflow Experiment Tracking

Run the default production config (reads all paths, hyperparameters, and quality gate threshold from YAML):

```bash
python src/train.py --config configs/config.yaml
```

Run all 5 experiments and compare them with `mlflow.search_runs()`:

```bash
for cfg in configs/exp*.yaml; do
  python src/train.py --config "$cfg"
done

python src/compare_experiments.py --config configs/config.yaml
```

### Experiment Results (DVC data version `b91e26cb4ae707c6afa146257f30fcb5`)

| Run Name | Model | ROC-AUC | F1 | Accuracy | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `exp1_logreg_balanced` | LogisticRegression (`C=1.0`, balanced) | **0.8204** | **0.5821** | 0.7430 | 0.4717 | **0.7601** |
| `exp2_logreg_c01` | LogisticRegression (`C=0.1`) | **0.8204** | 0.5067 | **0.8150** | **0.6810** | 0.4034 |
| `exp5_gboost_lr005` | GradientBoosting (`lr=0.05`, depth 4) | 0.8128 | 0.4781 | 0.8035 | 0.6383 | 0.3822 |
| `exp4_rf_depth12` | RandomForest (200 trees, depth 12) | 0.8107 | 0.4642 | 0.8015 | 0.6370 | 0.3652 |
| `exp3_rf_depth6` | RandomForest (100 trees, depth 6, balanced) | 0.8086 | 0.5667 | 0.7370 | 0.4630 | 0.7304 |

**Selected production model:** `exp1_logreg_balanced` (configured in `configs/config.yaml`). It ties for the highest ROC-AUC (`0.8204`) while achieving the best F1 (`0.5821`) and recall (`0.7601`), catching 76% of at-risk students instead of missing ~60% with unbalanced defaults.

Each experiment config writes its model to its own file (`models/exp1_logreg.joblib`, `models/exp2_logreg_l2.joblib`, ...), so experiments never overwrite each other; the production config saves `models/dropout_model.joblib`. The quality gate (`roc_auc >= min_performance_threshold`) runs **before** the model is saved: if it fails, no model file is written and training exits with code `1`.

Evaluate the saved model overall and across `Department` subgroups:

```bash
python src/evaluate.py --config configs/config.yaml
```

## Running Tests

```bash
pytest tests/ -v
```

All 21 tests cover preprocessing unit behavior (7), dataset schema/ranges (4), model output/threshold checks (3), per-experiment model saving and the quality gate (5), and the drift monitoring threshold (2).

## CI/CD (GitHub Actions)

`.github/workflows/ml_pipeline.yml` runs automatically on every `push` and `pull_request` targeting `main`:

1. **`test` job:** Sets up Python 3.11, installs pinned dependencies, pulls the dataset, and runs `pytest tests/ -v`.
2. **`train` job (`needs: test`):** Only runs if all tests pass. Pulls the dataset, trains the configured model via `src/train.py`, and fails the workflow if `roc_auc` drops below `min_performance_threshold` (`0.75`).

## Drift Monitoring (Evidently)

```bash
python src/monitor_drift.py --config configs/config.yaml
```

Compares the training reference split against a simulated production batch using Evidently `DataDriftPreset(drift_share=...)` with the configured `0.25` threshold, writes an interactive HTML report to `reports/drift_report.html`, prints drifted features and drift share, and exits with code `1` when drift share exceeds `monitoring.drift_share_threshold` (`0.25`). See [MONITORING.md](MONITORING.md) for the full drift analysis.
