# Paisabazaar Banking Fraud Analysis — Credit Score Classification

End-to-end Exploratory Data Analysis (EDA), statistical hypothesis testing, and multiclass Machine Learning classification to predict customer credit score tiers (`Poor`, `Standard`, and `Good`) for **Paisabazaar Banking Fraud Analysis**.

## Project Contents

| File | Description |
|---|---|
| `Paisabazaar_Banking_Fraud_Analysis_ML.ipynb` | Executed capstone notebook (178 cells: 54 code, 124 markdown, 0 errors) covering data profiling, wrangling, 15 UBM-structured EDA charts, 3 hypothesis tests, feature engineering, 3 tuned ML models, SHAP explainability, and deployment sanity check. |
| `best_paisabazaar_credit_model.joblib` | Serialized deployment bundle containing the selected `XGB_Tuned` sklearn pipeline, label mappings, input schema, and evaluation metrics. |
| `metrics_summary.json` | Saved quantitative summary of dataset stats, hypothesis tests, leakage audit, model metrics, and top features. |
| `docs/Paisabazaar.pptx` | Original project brief and evaluation rubric slides. |
| `requirements.txt` | Python dependencies required to reproduce the analysis. |

## Dataset

The dataset (`dataset-2.csv`, ~29.3 MB, 100,000 rows × 28 columns — 12,500 customers tracked across 8 months) is excluded from Git to keep the repository lightweight.

- **Google Drive folder:** <https://drive.google.com/drive/folders/12YvDNZRpHSf6tgpgYu8r37r_yMjr2y5w>
- **Direct file download:** The notebook's `load_paisabazaar_dataset()` function checks for a local `dataset-2.csv` first and automatically falls back to downloading it from Google Drive if missing.

## Key Highlights

- **Target Distribution:** `Standard` **53.17%**, `Poor` **29.00%**, `Good` **17.83%**.
- **Data Quality & Panel Structure:** 0 explicit `NaN` values and 0 exact duplicates, but implicit missingness placeholders were detected and preserved explicitly (`'NM'` in `Payment_of_Min_Amount`: 12.0%, `'No Data'`: 11.4% and `'Not Specified'`: 39.6% in `Type_of_Loan`).
- **Leakage Audit:** Because **58.1%** of customers switch credit score tiers over the 8-month window, a naive random split inflates LightGBM performance by **+8.21% Accuracy** (`0.7874` vs `0.7053`) and **+9.83% Macro F1** (`0.7773` vs `0.6790`). All reported models use a strictly leak-free **80/20 Customer-Grouped Split** (`GroupShuffleSplit` + `StratifiedGroupKFold` on `Customer_ID`).
- **Hypothesis Tests (all *p* < 0.001, verified at both record level `n = 100,000` and customer level `n = 12,500`):**
  1. Chi-Square (`Credit_Mix` vs `Credit_Score`): Cramér's V = **0.4499** (customer-level **0.5203**).
  2. Kruskal-Wallis (`Delay_from_due_date` across tiers): medians **27.0 / 18.0 / 10.0 days**, ε² = **0.1945** (customer-level **0.2420**).
  3. One-tailed Mann-Whitney U (`Outstanding_Debt`: `MinPay Yes > No`): medians **1,642.51 vs 725.53**, rank-biserial *r* = **0.5995** (customer-level **0.6004**).
- **Top SHAP Drivers:** `Credit_Mix_Ord`, `Outstanding_Debt`, `Month`, `Interest_Rate`, and engineered `Risk_Composite_Index`.

## Model Comparison (Unseen-Customer Holdout)

| Model | Train Acc | Test Acc | Macro F1 | Weighted F1 | ROC-AUC (OvR) | Recall (`Poor` / `Std` / `Good`) |
|---|---:|---:|---:|---:|---:|---:|
| **`XGB_Tuned` *(Selected)*** | **0.7270** | **0.7141** | **0.6941** | **0.7149** | **0.8662** | 0.666 / 0.752 / 0.680 |
| `RF_Tuned` | 0.7589 | 0.7100 | 0.6928 | 0.7121 | 0.8601 | 0.671 / 0.728 / 0.721 |
| `RF_Baseline` | 0.8797 | 0.7130 | 0.6910 | 0.7143 | 0.8629 | 0.670 / 0.751 / 0.670 |
| `XGB_Baseline` | 0.8114 | 0.7048 | 0.6818 | 0.7048 | 0.8640 | 0.678 / 0.749 / 0.617 |
| `LR_Tuned` *(balanced)* | 0.6576 | 0.6583 | 0.6519 | 0.6618 | 0.8149 | 0.686 / 0.591 / 0.815 |
| `LR_Baseline` | 0.6650 | 0.6670 | 0.6373 | 0.6640 | 0.8172 | 0.545 / 0.759 / 0.592 |

Severe default-risk error (`Actual Poor → Predicted Good`) for `XGB_Tuned`: **6.86%** (399 / 5,813).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Place dataset-2.csv in the repo root (or let the notebook auto-download it)
jupyter notebook Paisabazaar_Banking_Fraud_Analysis_ML.ipynb
```

### Loading the Saved Model

```python
import joblib

bundle = joblib.load("best_paisabazaar_credit_model.joblib")
pipe = bundle["pipeline"]
inv_map = bundle["inv_target_map"]
# pred = [inv_map[p] for p in pipe.predict(df_features)]
```
