# Project Report: Customer Churn Prediction

| Metadata | Information |
|---|---|
| **Project Title** | Project 13 — Customer Churn Prediction |
| **Intern Name** | Anushri Sawant |
| **Intern ID** | CIS1699 |
| **Internship Program** | CODTECH Data Science & Analytics Internship |
| **Duration** | 4 Weeks |
| **Repository** | `sawantanushri894-ai/customer-churn-prediction` |
| **Primary Tools** | Python, Pandas, Scikit-Learn, XGBoost, Imbalanced-Learn (SMOTE), SHAP, Plotly, Streamlit |

---

## 1. Executive Summary

Acquiring a new telecom or subscription customer generally costs more than retaining an existing one. This project implements an end-to-end supervised machine learning workflow to flag at-risk accounts early, explain *why* each prediction occurred, and expose real-time scoring through an interactive **Streamlit** dashboard.

After generating and cleaning a synthetic telecom/subscription dataset of `7,043` unique customers (`[UPDATE: overall churn rate %]` churn rate), five classification pipelines were evaluated using **class weighting** and **SMOTE**. The top model was **`[UPDATE: Best Model Name]`**, reaching a test **ROC-AUC of `[UPDATE]`**, **PR-AUC of `[UPDATE]`**, **Recall of `[UPDATE]`**, and **F1-score of `[UPDATE]`**.

---

## 2. Problem Statement & Objectives

- **Problem:** Subscription businesses lose recurring revenue quietly when price-sensitive or unsupported customers fail to renew. Because churners form the minority class, accuracy-only models typically miss a large share of at-risk accounts.
- **Objectives:**
  1. Audit and clean raw customer data containing duplicates, missing values, blank strings, and formatting noise.
  2. Identify behavioral, contract, and billing churn drivers through EDA and publication-grade `.png` charts.
  3. Compare Scikit-Learn and XGBoost classifiers using leakage-free class-imbalance handling.
  4. Provide global and individual churn explanations using **SHAP**.
  5. Deliver a live **Streamlit** dashboard with adjustable alert thresholds, retention advice, and a downloadable high-risk watchlist.

---

## 3. Dataset Overview

Generated reproducibly via `src/generate_data.py` (`seed = 42`), with `21` columns (`customerID`, `19` predictive features, and target `Churn`):

- **Demographics:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`
- **Account & Contract:** `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`
- **Subscribed Services:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`
- **Billing & Target:** `MonthlyCharges`, `TotalCharges`, `Churn` (`Yes` / `No`)

Controlled raw-data imperfections were injected to simulate real exports: `18` duplicate rows, `14` blank-string (`" "`) entries in `TotalCharges` for `tenure = 0` signups, `20` missing `TotalCharges` values, `15` missing `MonthlyCharges` values, and minor casing/whitespace inconsistencies in `gender` and `Contract`.

---

## 4. Data Cleaning & Quality Audit

Executed via `src/eda_and_cleaning.py` → outputs `data/customer_churn_clean.csv` and `outputs/eda_summary.txt`:

| Cleaning Check | Action Taken | Result (`outputs/eda_summary.txt`) |
|---|---|---|
| Whitespace & Casing | Stripped text fields; standardized `gender` (title case) & `Contract` (capitalize) | `[UPDATE]` values fixed |
| Duplicates | Removed exact row duplicates and enforced unique `customerID` | `[UPDATE]` rows removed |
| Blank `TotalCharges` (`" "`) | Converted via `pd.to_numeric(..., errors="coerce")` | `[UPDATE]` converted to `NaN` |
| Missing `MonthlyCharges` | Imputed via `(InternetService, PhoneService)` median (fallback global median) | `[UPDATE]` imputed |
| Missing `TotalCharges` | `0.00` for `tenure == 0`, else `MonthlyCharges × tenure` | `[UPDATE]` imputed |
| Final Clean Dataset | Verified zero nulls and zero duplicates | `7,043 rows × 21 cols` (`0` nulls / `0` dups) |

---

## 5. Exploratory Data Analysis Findings

Six saved EDA plots live inside `outputs/charts/` (`01_` through `06_`):

1. **`01_churn_distribution.png`** — Class balance: `[UPDATE %]` churned (`Yes`) vs `[UPDATE %]` retained (`No`).
2. **`02_churn_by_contract_and_payment.png`** — Month-to-month: `[UPDATE %]`, One year: `[UPDATE %]`, Two year: `[UPDATE %]`; Electronic check: `[UPDATE %]` vs autopay methods: `[UPDATE %]`.
3. **`03_churn_by_internet_and_addons.png`** — Churn rates across Fiber optic (`[UPDATE %]`), DSL (`[UPDATE %]`), and No internet (`[UPDATE %]`), plus protection/support add-on stickiness.
4. **`04_tenure_monthly_distributions.png`** — Retained median tenure (`[UPDATE]` mo) vs churned median tenure (`[UPDATE]` mo) and billing distributions.
5. **`05_churn_by_demographics.png`** — Segment breakdown across Senior Citizen, Partner, Dependents, and Paperless Billing.
6. **`06_correlation_heatmap.png`** — Pearson correlation matrix of numeric fields and key behavioral indicators.

---

## 6. Modeling Strategy & Imbalance Handling

Executed via `src/train_model.py`:

- **Split:** Stratified `80/20` train/test split (`5,634` train / `1,409` test, `random_state=42`).
- **Preprocessing (`ColumnTransformer`):** `StandardScaler` on numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`), passthrough on `SeniorCitizen`, and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` on the 15 categorical columns.
- **Leakage Prevention:** `SMOTE` runs inside `imblearn.pipeline.Pipeline`, so oversampling touches only training folds during 5-fold Stratified Cross-Validation and final training—never validation or test sets. At export time, only `(preprocessor, classifier)` is serialized into `outputs/models/best_churn_model.joblib`.
- **Models Compared:** `LogReg (Baseline)`, `LogReg (Balanced)`, `Random Forest (SMOTE)`, `XGBoost (Class Weight)`, and `XGBoost (SMOTE)`.

---

## 7. Evaluation Results

*(Copy exact rows from `outputs/model_summary.txt` or `outputs/models/model_comparison.csv`.)*

| Model | CV ROC-AUC | CV F1 | CV Recall | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogReg (Baseline) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| LogReg (Balanced) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| Random Forest (SMOTE) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| XGBoost (Class Weight) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| XGBoost (SMOTE) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |

- **Selection Criterion:** Best test **ROC-AUC** (tie-broken by **F1**).
- **Saved Plots:** `07_model_comparison.png`, `08_roc_pr_curves.png`, `09_confusion_matrix_best_model.png`.

---

## 8. SHAP Explainability

- **Explainer Used:** `[UPDATE from outputs/model_summary.txt]` on `[UPDATE: rows_used]` test samples.
- **Top 5 Global Churn Drivers (`10_shap_summary_beeswarm.png`, `11_shap_feature_importance_bar.png`):**
  1. `[UPDATE #1 & mean |SHAP|]`
  2. `[UPDATE #2 & mean |SHAP|]`
  3. `[UPDATE #3 & mean |SHAP|]`
  4. `[UPDATE #4 & mean |SHAP|]`
  5. `[UPDATE #5 & mean |SHAP|]`
- **Local High-Risk Waterfall (`12_shap_waterfall_high_risk.png`):** Explains `[UPDATE: example_high_risk_customer]` (predicted churn risk: `[UPDATE %]`).

---

## 9. Interactive Streamlit Dashboard

Implemented in `dashboard/app.py` with custom theme `.streamlit/config.toml`:

1. **Executive Overview (`outputs/screenshots/01_overview.png`):** KPI strip, churn donut, contract rate bars, sidebar filters, and downloadable Top 10 Highest-Risk Active Customers CSV.
2. **Interactive EDA (`outputs/screenshots/02_eda.png`):** Filtered Plotly charts for payment method, add-on stickiness, tenure, and monthly charges, plus saved Step 2 charts.
3. **Live Churn Predictor (`outputs/screenshots/03_live_predictor_high_risk.png`):** Preset customer profiles, dependency checks, adjustable threshold slider, Plotly risk gauge, tailored retention tips, and real-time local SHAP driver chart.
4. **Model Performance & SHAP (`outputs/screenshots/04_model_performance.png`):** Winning model KPIs, highlighted comparison table, grouped metric chart, and tabbed gallery of Step 3 plots.

---

## 10. Actionable Retention Strategy

1. **Convert Month-to-Month Contracts:** Offer targeted 10–15% loyalty discounts to shift high-risk customers onto 1-year or 2-year plans.
2. **Incentivize Autopay:** Provide a modest monthly credit to move Electronic check users to automatic bank or card billing.
3. **Bundle Support & Security:** Offer short trial bundles of Tech Support and Online Security to Fiber optic subscribers lacking add-ons.
4. **Early-Lifecycle Onboarding:** Focus proactive check-ins during months 0–12, when early churn sensitivity tends to peak.
5. **Plan Right-Sizing:** Audit high-billing accounts for unused add-ons to reduce bill shock before renewal dates.

---

## 11. Limitations & Future Scope

- **Synthetic Data:** Generated for reproducible portfolio/internship demonstration; production deployment requires retraining on real CRM/billing history.
- **Cost-Sensitive Thresholding:** Offline metrics use a fixed `0.50` threshold; live campaigns should tune the threshold against retention-offer cost vs customer lifetime value (CLV).
- **Next Steps:** Probability calibration (`CalibratedClassifierCV`), survival/time-to-churn modeling, drift monitoring, and optional deployment on Streamlit Community Cloud.

---

## 12. Conclusion

This project delivers a reproducible customer churn prediction workflow—covering raw data generation, quality auditing, imbalance-aware Scikit-Learn/XGBoost modeling, SHAP explainability, and an interactive Streamlit dashboard—ready for review and deployment.
