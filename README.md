# Customer Churn Prediction 📊

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-EB5424)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-6D28D9)
![Streamlit](https://img.shields.io/badge/Streamlit-Interactive%20App-FF4B4B?logo=streamlit&logoColor=white)

An end-to-end machine learning project that cleans telecom/subscription customer data, uncovers churn drivers through exploratory data analysis, trains imbalance-aware **Scikit-Learn** and **XGBoost** classifiers (**class weighting** and **SMOTE**), explains predictions with **SHAP**, and serves live churn risk scoring in an interactive **Streamlit** dashboard.

---

## Internship Details

| Field | Details |
|---|---|
| **Full Name** | Anushri Sawant |
| **Intern ID** | CIS1699 |
| **Organization** | CODTECH |
| **Domain** | Data Science & Analytics Internship |
| **Duration** | 4 Weeks |
| **Project Name** | Project 13 — Customer Churn Prediction |
| **Repository** | `customer-churn-prediction` |

---

## Key Features

- **Reproducible Dataset Generator (`src/generate_data.py`):** Builds a synthetic telecom/subscription dataset (`7,043` unique customers + `18` intentional duplicates = `7,061` raw rows, `21` columns) with realistic churn signals and controlled raw-data noise for cleaning demonstration.
- **Automated Cleaning & EDA (`src/eda_and_cleaning.py`):** Standardizes text casing/whitespace, drops duplicates, parses blank-string `TotalCharges`, imputes missing values using service-tier medians and tenure logic, exports `data/customer_churn_clean.csv`, and saves **6 EDA `.png` charts** plus `outputs/eda_summary.txt`.
- **Leakage-Free ML Pipeline & Imbalance Handling (`src/train_model.py`):** Compares 5 candidate models using 5-fold Stratified Cross-Validation and an 80/20 stratified hold-out split—running `SMOTE` inside `imblearn` training folds only—exports the best pure `scikit-learn` inference pipeline, and saves **6 evaluation & SHAP `.png` charts**.
- **Interactive Streamlit Dashboard (`dashboard/app.py`):** Four-page web app with Executive Overview KPIs & high-risk CSV watchlist export, Interactive EDA filters, Live Churn Risk Predictor (presets, alert threshold slider, retention recommendations, live local SHAP bar chart), and Model Performance & SHAP gallery.

---

## Project Structure

```text
customer-churn-prediction/
├── .gitignore
├── .streamlit/
│   └── config.toml
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
├── data/
│   ├── customer_churn_raw.csv
│   └── customer_churn_clean.csv
├── src/
│   ├── generate_data.py
│   ├── eda_and_cleaning.py
│   └── train_model.py
├── outputs/
│   ├── charts/
│   │   ├── 01_churn_distribution.png
│   │   ├── 02_churn_by_contract_and_payment.png
│   │   ├── 03_churn_by_internet_and_addons.png
│   │   ├── 04_tenure_monthly_distributions.png
│   │   ├── 05_churn_by_demographics.png
│   │   ├── 06_correlation_heatmap.png
│   │   ├── 07_model_comparison.png
│   │   ├── 08_roc_pr_curves.png
│   │   ├── 09_confusion_matrix_best_model.png
│   │   ├── 10_shap_summary_beeswarm.png
│   │   ├── 11_shap_feature_importance_bar.png
│   │   └── 12_shap_waterfall_high_risk.png
│   ├── models/
│   │   ├── best_churn_model.joblib
│   │   ├── model_comparison.csv
│   │   ├── model_metadata.json
│   │   └── shap_background.joblib
│   ├── screenshots/
│   │   ├── 01_overview.png
│   │   ├── 02_eda.png
│   │   ├── 03_live_predictor_high_risk.png
│   │   └── 04_model_performance.png
│   ├── eda_summary.txt
│   └── model_summary.txt
└── dashboard/
    └── app.py
```

---

## Results Summary

*(Replace bracketed values with exact numbers from `outputs/eda_summary.txt` and `outputs/model_summary.txt`.)*

- **Clean Dataset:** `7,043` unique customers × `21` columns (`0` nulls / `0` duplicates)
- **Overall Churn Rate:** `[UPDATE FROM outputs/eda_summary.txt]%`
- **Monthly Revenue at Risk (Churned):** `$[UPDATE FROM outputs/eda_summary.txt]`
- **Selected Best Model:** `[UPDATE FROM outputs/model_summary.txt]`
- **SHAP Explainer Used:** `[UPDATE FROM outputs/model_summary.txt]`

| Model | CV ROC-AUC | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| LogReg (Baseline) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| LogReg (Balanced) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| Random Forest (SMOTE) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| XGBoost (Class Weight) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| XGBoost (SMOTE) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |

---

## Visual Highlights

### Exploratory Data Analysis
| Overall Churn Distribution | Contract & Payment Drivers |
|---|---|
| ![Churn Distribution](outputs/charts/01_churn_distribution.png) | ![Contract and Payment](outputs/charts/02_churn_by_contract_and_payment.png) |

| Internet & Add-on Stickiness | Tenure & Billing Distributions |
|---|---|
| ![Internet and Add-ons](outputs/charts/03_churn_by_internet_and_addons.png) | ![Tenure and Monthly Charges](outputs/charts/04_tenure_monthly_distributions.png) |

### Model Evaluation & SHAP Explainability
| ROC & Precision-Recall Curves | Confusion Matrix (Best Model) |
|---|---|
| ![ROC and PR Curves](outputs/charts/08_roc_pr_curves.png) | ![Confusion Matrix](outputs/charts/09_confusion_matrix_best_model.png) |

| Global SHAP Beeswarm Summary | Top 15 Global Churn Drivers |
|---|---|
| ![SHAP Beeswarm](outputs/charts/10_shap_summary_beeswarm.png) | ![SHAP Importance](outputs/charts/11_shap_feature_importance_bar.png) |

### Streamlit Dashboard Screenshots
| Executive Overview | Live Churn Risk Predictor |
|---|---|
| ![Overview](outputs/screenshots/01_overview.png) | ![Live Predictor](outputs/screenshots/03_live_predictor_high_risk.png) |

| Interactive EDA | Model Performance & SHAP |
|---|---|
| ![Interactive EDA](outputs/screenshots/02_eda.png) | ![Model Performance](outputs/screenshots/04_model_performance.png) |

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/sawantanushri894-ai/customer-churn-prediction.git](https://github.com/sawantanushri894-ai/customer-churn-prediction.git)
cd customer-churn-prediction

# 2. Create & activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the pipeline (optional — generated outputs are included)
python src/generate_data.py
python src/eda_and_cleaning.py
python src/train_model.py

# 5. Launch the Streamlit dashboard
python -m streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

---

## Tech Stack

- **Data Manipulation:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`, `plotly`
- **Machine Learning & Imbalance:** `scikit-learn`, `xgboost`, `imbalanced-learn` (`SMOTE`)
- **Explainability:** `shap`
- **Dashboard & Model Persistence:** `streamlit`, `joblib`

---

## Full Project Report

See [`PROJECT_REPORT.md`](PROJECT_REPORT.md) for the complete cleaning audit, modeling methodology, SHAP breakdown, retention strategy, and limitations.

---

## Author

**Anushri Sawant**  
GitHub: [@sawantanushri894-ai](https://github.com/sawantanushri894-ai)  
LinkedIn: [linkedin.com/in/anushri-sawant](https://www.linkedin.com/in/anushri-sawant)
