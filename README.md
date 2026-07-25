# Home Credit Default Risk Prediction

End-to-end machine learning solution for the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) Kaggle competition — predicting the probability that a loan applicant will default, using seven relational data sources spanning application data, credit bureau history, and past loan behavior.

**Final result:** rank-blended 5-model ensemble scoring **0.8023 OOF ROC-AUC** on 307,511 training applicants.

---

## 1. Problem Statement

Home Credit serves clients with little or no credit history. The goal is to predict `TARGET` (1 = client had payment difficulties) for each `SK_ID_CURR`, using not just the current application but the applicant's entire credit footprint across multiple linked tables. The evaluation metric is ROC-AUC.

## 2. Data

Seven relational tables, joined on `SK_ID_CURR` / `SK_ID_PREV` / `SK_ID_BUREAU`:

| Table | Rows (train side) | Content |
|---|---|---|
| `application_train/test` | 307,511 / 48,744 | Core application: income, credit amount, demographics, external credit scores |
| `bureau` + `bureau_balance` | ~306K applicants | Credit history reported by other institutions, with monthly balance snapshots |
| `previous_application` | ~339K applicants | Applicant's prior loan applications with Home Credit |
| `POS_CASH_balance` | ~337K applicants | Monthly snapshots of previous POS/cash loans |
| `credit_card_balance` | ~104K applicants | Monthly credit card balance snapshots |
| `installments_payments` | ~340K applicants | Repayment history for previous credits |

## 3. Pipeline Overview

The notebook (`HomeCreditRisk.ipynb`) implements a single linear pipeline, organized into 18 stages:

```
Raw tables (7 CSVs)
   │
   ├─ 1. Utility functions: time-weighted aggregation, linear trend, time-window
   │     aggregation, frequency encoding, groupby-ratio features, OOF target encoding
   │
   ├─ 2. Application-level features (~140 engineered features)
   ├─ 3. Bureau + bureau_balance aggregation
   ├─ 4. Previous_application aggregation
   ├─ 5. POS-CASH / credit card / installments aggregation
   ├─ 6. Sub-model features: LGBM trained directly on each raw table's rows,
   │     out-of-fold predictions rolled up to SK_ID_CURR as meta-features
   │
   ├─ 7. Merge all feature blocks on SK_ID_CURR
   ├─ 8. Frequency, groupby-ratio, and out-of-fold target encoding on categoricals
   ├─ 9. KNN target features (k=200, k=500) on scaled EXT_SOURCE + credit ratio space
   │
   ├─ 10. Encoding, correlation filtering (drop >0.985 corr), feature selection
   ├─ 11. Null-importance feature selection (5 shuffled runs vs. real importance)
   ├─ 12. Feature subsets for ensemble diversity (ALL / TOP-400 / NO-GP)
   │
   ├─ 13-17. Five models: LightGBM (2 configs) + LightGBM seed-averaged (3 seeds)
   │          + XGBoost + CatBoost — all 5-fold stratified CV
   │
   └─ 18. Ensemble: logistic-regression stacker + weight-optimized rank blend
         → final predictions
```

## 4. Feature Engineering

~1,650 raw engineered features before selection, across several families:

- **Ratio/interaction features** on the application table: credit-to-income, annuity-to-credit, EXT_SOURCE products/powers/cross-terms, age & employment ratios, document/flag counts (~140 features)
- **Aggregations per table** (`min/max/mean/sum/var`) grouped by `SK_ID_CURR`, for bureau, previous applications, POS-CASH, credit card, and installments
- **Time-weighted means** (exponential decay) and **linear trend** (slope of value vs. time) per applicant, capturing recency and trajectory rather than flat averages
- **Time-window aggregates** (last 3/6/12/24 months or 6M/1Y/2Y) to isolate recent behavior
- **"Last-K" installment aggregates** (last 3/5/10/30 payments) — high-signal recency features
- **Per-loan aggregation** (aggregate within `SK_ID_PREV`, then aggregate those across a client's loans) to capture behavior consistency across multiple credit lines
- **Sub-model meta-features**: a LightGBM model trained directly on `previous_application`, `bureau`, and `installments_payments` rows (grouped 5-fold CV), whose out-of-fold predictions are aggregated (mean/max/min/std/high-risk count) back to the applicant level
- **KNN target features**: k-NN classifiers (k=200, k=500) on standardized `EXT_SOURCE_*` + credit-ratio space, used as smoothed neighborhood-risk features (OOF AUC 0.716 / 0.707 standalone)
- **Frequency encoding, groupby mean/median/std/diff/ratio, and out-of-fold smoothed target encoding** on categorical columns (education, occupation, organization type, etc.)

## 5. Feature Selection

Two-stage reduction from ~1,656 → 810 features:

1. **Correlation filter**: drop one of any pair with |correlation| > 0.985 (431 features dropped)
2. **Null-importance selection**: compute real LightGBM feature importance, then compute importance under 5 runs with the target shuffled. Keep a feature only if `real_importance / 80th-percentile(null_importance)` ≥ 1.0 — i.e. it beats noise (415 more features dropped, leaving 810)

From the 810 selected features, three overlapping subsets are built for ensemble diversity: **ALL** (810), **TOP-400** (by importance), and **NO-GP** (drops the hand-crafted `GP*` interaction terms).

## 6. Models & Results

All models use 5-fold stratified cross-validation (`SEED=42`), early stopping, and out-of-fold (OOF) predictions for honest validation.

| Model | Features used | OOF ROC-AUC |
|---|---|---|
| LightGBM — Config A | ALL (810) | 0.8002 |
| LightGBM — Config B | TOP-400 | 0.8002 |
| LightGBM — 3-seed average | NO-GP (801) | 0.8012 |
| XGBoost | ALL | 0.8007 |
| CatBoost (native categoricals) | ALL | 0.8000 |
| Logistic-regression stacker (level 2) | 5 model outputs + raw signal cols | 0.7985 |
| **Rank-blend (SLSQP/Powell-optimized weights)** | **all 6 sources above** | **0.8023 (final)** |

Pairwise rank correlation between base models is high (0.968–0.993), so the ensemble gain over the best single model is modest but real — the optimizer assigns most weight to CatBoost (0.326), the seed-averaged LightGBM (0.313), and LightGBM Config B (0.221), with XGBoost and Config A contributing smaller corrective weight.

Sub-model meta-features (trained on raw child tables directly) scored 0.606 (bureau), 0.604 (previous_application), and 0.573 (installments) standalone — meaningfully above random, confirming they carry usable signal into the main model.

## 7. Tech Stack

| Purpose | Library |
|---|---|
| Data manipulation | pandas, NumPy |
| Gradient boosting | LightGBM, XGBoost, CatBoost |
| Classical ML / CV / metrics | scikit-learn (`StratifiedKFold`, `GroupKFold`, `KNeighborsClassifier`, `LogisticRegression`, `roc_auc_score`) |
| Ensemble weight optimization | SciPy (`scipy.optimize.minimize`, SLSQP & Powell) |
| Memory management | Downcasting to `float32`/`int32`, explicit `gc.collect()` between stages |

## 8. Repository Contents

```
.
└── HomeCreditRisk.ipynb   # Full pipeline: data → features → selection → models → ensemble → submission
```

## 9. Possible Extensions

This notebook is a complete modeling solution. A natural next step — not yet implemented here — would be productionizing it: modular `src/` package, Hydra-managed configs, MLflow experiment tracking, a FastAPI scoring service, Docker packaging, and a CI/CD pipeline for retraining and deployment.

## Author

**Omar Shamakh** — [github.com/Omar-Shamakh](https://github.com/Omar-Shamakh)
