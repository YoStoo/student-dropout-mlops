# Production Data Drift Monitoring & Analysis

This document summarizes the Evidently `DataDriftPreset` check implemented in `src/monitor_drift.py` and saved to `reports/drift_report.html`.

## Drift Detection Summary

- **Reference data:** Training split of `data/raw/student_dropout.csv` (8,000 rows, 17 features)
- **Current (simulated production) data:** Held-out split (2,000 rows) with deterministic semester-stress shifts
- **Overall drift share:** **35.29%** (6 of 17 features drifted)
- **Alert threshold:** `25.00%` (`monitoring.drift_share_threshold: 0.25` in `configs/config.yaml`)
- **Alert status:** **TRIGGERED** (`src/monitor_drift.py` exits with status code `1`)
- **Evidently report threshold:** `0.25`, passed explicitly via `DataDriftPreset(drift_share=0.25)`, so the HTML report reads "Dataset Drift is detected. Dataset drift detection threshold is 0.25"

## 1. Which Features Drifted and Why

| Feature | Test Used | Drift Score | Observed Shift |
| :--- | :--- | :---: | :--- |
| `Attendance_Rate` | Wasserstein distance (normed) | `1.4738` | Mean attendance dropped by ~12 percentage points |
| `Assignment_Delay_Days` | Wasserstein distance (normed) | `1.1618` | Submissions delayed by an extra 1–2 days on average |
| `Stress_Index` | Wasserstein distance (normed) | `0.9539` | Student stress shifted upward by ~1.8 points (1–10 scale) |
| `Study_Hours_per_Day` | Wasserstein distance (normed) | `0.8445` | Daily study time dropped by ~1.1 hours |
| `Family_Income` | Wasserstein distance (normed) | `0.2717` | Reported household income fell by ~15% |
| `Part_Time_Job` | Jensen-Shannon distance | `0.1462` | Share of students working part-time rose sharply |

The remaining 11 features (including `Age`, `Gender`, `Department`, `Semester`, `GPA`, `Semester_GPA`, and `CGPA`) stayed within expected statistical bounds.

**Why this happens in practice:** This pattern reflects a realistic midterm economic/workload squeeze—when household income tightens, more students take on part-time jobs, which leaves fewer hours for studying and attending class, drives up stress, and pushes back assignment submissions. (In a real deployment, a sudden single-week jump of this magnitude could also signal an upstream LMS/SIS logging change, such as attendance tracking switching from voluntary check-ins to mandatory scans.)

## 2. Is This Drift Likely to Hurt Model Performance?

**Yes — high likelihood of performance degradation and miscalibration.**

Inspecting the production `LogisticRegression` model's standardized feature weights shows that **four of the six drifted features are among the top six predictors** in the entire model (right behind `GPA` at `-1.1705`):

- `Stress_Index`: `+0.3054` (#2 overall)
- `Attendance_Rate`: `-0.2532` (#3 overall)
- `Assignment_Delay_Days`: `+0.2360` (#4 overall)
- `Part_Time_Job`: `-0.1490` (#6 overall)

Because all four high-weight behavioral and financial risk signals moved simultaneously in the "higher dropout risk" direction while `GPA` has not yet updated mid-semester, the model will:
1. **Over-flag students** (spike in predicted dropout probabilities / lower precision), potentially overwhelming academic advising teams.
2. **Lose calibration** if the underlying relationship between part-time work/attendance and actual end-of-term dropout shifted (concept drift) rather than just the input distribution (covariate shift).

## 3. Recommended Action Plan

**Primary recommendation: Investigate first, then schedule a gated retrain once ground-truth labels arrive.**

1. **Investigate data pipelines immediately (before retraining):**
   - Verify with the SIS/LMS engineering team that `Attendance_Rate`, `Assignment_Delay_Days`, and `Stress_Index` survey scales did not change upstream. Never retrain on broken telemetry.
2. **Check prediction distribution and subgroup stability:**
   - Monitor predicted dropout rate overall and by `Department` (especially `Science`, which already had the lowest baseline F1 at `0.5547`) to see whether advising queues are spiking disproportionately in specific cohorts.
3. **Collect fresh end-of-semester dropout labels and retrain with human approval:**
   - Because true `Dropout` outcomes lag by weeks or a full term, hold off on automatic retraining until verified labels from the drifted cohort are available.
   - Once labeled data is versioned in DVC, run a new MLflow experiment comparing the retrained candidate against the current production model (`roc_auc >= 0.75` quality gate + subgroup F1 check) and require a human sign-off before promoting to production.
