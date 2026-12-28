"""
Step 3: Supervised Classification, Imbalance Handling, Evaluation & SHAP
Project: Customer Churn Prediction (CODTECH Data Science & Analytics Internship)
Author: Anushri Sawant (Intern ID: CIS1699)

Inputs:
    data/customer_churn_clean.csv

Outputs:
    outputs/models/best_churn_model.joblib
    outputs/models/model_metadata.json
    outputs/models/model_comparison.csv
    outputs/models/shap_background.joblib
    outputs/model_summary.txt
    outputs/charts/07_model_comparison.png
    outputs/charts/08_roc_pr_curves.png
    outputs/charts/09_confusion_matrix_best_model.png
    outputs/charts/10_shap_summary_beeswarm.png
    outputs/charts/11_shap_feature_importance_bar.png
    outputs/charts/12_shap_waterfall_high_risk.png
"""

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

# Non-interactive backend so plots save cleanly from VS Code terminal
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="shap")

# Visual palette aligned with Step 2 EDA charts
COLOR_NO = "#2A9D8F"
COLOR_YES = "#E76F51"
COLOR_PRIMARY = "#264653"
COLOR_ACCENT = "#F4A261"
COLOR_MUTED = "#457B9D"

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Feature schema matching data/customer_churn_clean.csv (19 predictive columns)
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY_INT_COLS = ["SeniorCitizen"]
CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLS = NUMERIC_COLS + BINARY_INT_COLS + CATEGORICAL_COLS


def setup_plot_style() -> None:
    """Apply consistent styling matching Step 2 charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CCCCCC",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "font.family": "DejaVu Sans",
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for numeric, binary, and categorical inputs."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("bin", "passthrough", BINARY_INT_COLS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )


def get_clean_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Strip transformer prefixes ('num__', 'bin__', 'cat__') for cleaner SHAP labels."""
    clean_names = []
    for name in preprocessor.get_feature_names_out():
        for prefix in ("num__", "bin__", "cat__"):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        clean_names.append(name)
    return clean_names


def build_model_candidates(scale_pos_weight: float) -> dict[str, ImbPipeline]:
    """Define baseline vs imbalance-aware candidate pipelines."""
    return {
        "LogReg (Baseline)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "LogReg (Balanced)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest (SMOTE)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=12,
                        min_samples_leaf=4,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost (Class Weight)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.80,
                        colsample_bytree=0.80,
                        reg_lambda=1.5,
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "XGBoost (SMOTE)": ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.80,
                        colsample_bytree=0.80,
                        reg_lambda=1.5,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def extract_positive_shap(shap_vals) -> np.ndarray:
    """Normalize SHAP output across versions into a 2D array for class 1 (Churn=Yes)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=float)
    arr = np.asarray(
        shap_vals.values if hasattr(shap_vals, "values") else shap_vals,
        dtype=float,
    )
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def extract_expected_value(explainer, fallback: float = 0.0) -> float:
    """Extract scalar base value for class 1 safely across SHAP explainers."""
    ev = getattr(explainer, "expected_value", None)
    if ev is None:
        return float(fallback)
    arr = np.asarray(ev).ravel()
    if len(arr) == 0:
        return float(fallback)
    return float(arr[1] if len(arr) > 1 else arr[0])


def compute_shap_values(
    classifier,
    X_train_t: np.ndarray,
    X_sample_t: np.ndarray,
    feature_names: list[str],
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, float, int, str]:
    """
    Compute global & local SHAP values with safe version-proof fallbacks.
    Returns: (shap_matrix, base_value, rows_used, method_label)
    """
    rng = np.random.default_rng(random_state)
    bg_size = min(100, len(X_train_t))
    bg_idx = rng.choice(len(X_train_t), size=bg_size, replace=False)
    X_bg = X_train_t[bg_idx]

    X_bg_df = pd.DataFrame(X_bg, columns=feature_names)
    X_sample_df = pd.DataFrame(X_sample_t, columns=feature_names)

    # 1. Tree-based explainer (fast for RandomForest & XGBoost)
    if isinstance(classifier, (RandomForestClassifier, XGBClassifier)):
        try:
            explainer = shap.TreeExplainer(classifier)
            raw_shap = explainer.shap_values(X_sample_df)
            shap_pos = extract_positive_shap(raw_shap)
            base_val = extract_expected_value(explainer)
            return shap_pos, base_val, len(X_sample_df), "TreeExplainer"
        except Exception as exc:
            print(f"[Info] TreeExplainer fallback triggered ({exc}). Using general Explainer...")

    # 2. Linear explainer (fast for LogisticRegression)
    if isinstance(classifier, LogisticRegression):
        try:
            explainer = shap.LinearExplainer(classifier, X_bg_df)
            raw_shap = explainer.shap_values(X_sample_df)
            shap_pos = extract_positive_shap(raw_shap)
            base_val = extract_expected_value(explainer)
            return shap_pos, base_val, len(X_sample_df), "LinearExplainer"
        except Exception as exc:
            print(f"[Info] LinearExplainer fallback triggered ({exc}). Using general Explainer...")

    # 3. Model-agnostic fallback (trimmed sample to stay fast)
    small_n = min(100, len(X_sample_df))
    X_small_df = X_sample_df.iloc[:small_n]
    explainer = shap.Explainer(classifier.predict_proba, X_bg_df.iloc[:50])
    explanation = explainer(X_small_df)
    shap_pos = extract_positive_shap(explanation)
    base_raw = getattr(explanation, "base_values", None)
    if base_raw is not None:
        arr = np.asarray(base_raw)
        base_val = float(arr[0, 1] if arr.ndim == 2 and arr.shape[1] > 1 else arr.ravel()[0])
    else:
        base_val = float(classifier.predict_proba(X_bg_df)[:, 1].mean())
    return shap_pos, base_val, small_n, "Model-Agnostic Explainer"


def save_model_comparison_chart(results_df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 7: Grouped bar chart comparing classification metrics across models."""
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    plot_df = results_df.set_index("Model")[metrics]

    x = np.arange(len(plot_df.index))
    width = 0.16
    colors = [COLOR_PRIMARY, COLOR_MUTED, COLOR_YES, COLOR_ACCENT, COLOR_NO]

    fig, ax = plt.subplots(figsize=(13.2, 5.8))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        offset = (i - (len(metrics) - 1) / 2) * width
        bars = ax.bar(x + offset, plot_df[metric].values, width, label=metric, color=color)
        for bar, val in zip(bars, plot_df[metric].values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df.index, rotation=12, ha="right", fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Performance Comparison (Held-Out Test Set, Threshold = 0.50)")
    ax.legend(ncol=5, loc="upper center", frameon=True)
    fig.tight_layout()
    fig.savefig(charts_dir / "07_model_comparison.png")
    plt.close(fig)


def save_roc_pr_curves_chart(
    curve_data: dict[str, dict],
    y_test: np.ndarray,
    charts_dir: Path,
) -> None:
    """Chart 8: Side-by-side ROC Curves and Precision-Recall Curves."""
    palette = [COLOR_MUTED, COLOR_ACCENT, COLOR_NO, COLOR_PRIMARY, COLOR_YES]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6))

    for (name, data), color in zip(curve_data.items(), palette):
        y_prob = data["y_prob"]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = data["roc_auc"]
        axes[0].plot(
            fpr,
            tpr,
            lw=2.1,
            color=color,
            label=f"{name} (AUC = {roc_auc:.3f})",
        )

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = data["pr_auc"]
        axes[1].plot(
            rec,
            prec,
            lw=2.1,
            color=color,
            label=f"{name} (AP = {pr_auc:.3f})",
        )

    # Reference baselines
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#888888", lw=1.2, label="Random (0.500)")
    axes[0].set_title("ROC Curves (All Models)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.8)

    pos_rate = float(np.mean(y_test))
    axes[1].axhline(pos_rate, linestyle="--", color="#888888", lw=1.2, label=f"No-Skill ({pos_rate:.3f})")
    axes[1].set_title("Precision-Recall Curves (Imbalance Focus)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.8)

    fig.suptitle(
        "Discrimination Curves: ROC-AUC & Precision-Recall",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "08_roc_pr_curves.png")
    plt.close(fig)


def save_confusion_matrix_chart(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    best_name: str,
    charts_dir: Path,
) -> None:
    """Chart 9: Confusion Matrix for the best model (raw counts + row percentages)."""
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

    labels = np.array(
        [
            [f"{cm[r, c]:,}\n({cm_pct[r, c]:.1f}%)" for c in range(2)]
            for r in range(2)
        ]
    )

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    sns.heatmap(
        cm,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=False,
        linewidths=1.2,
        linecolor="white",
        xticklabels=["Predicted: No", "Predicted: Yes"],
        yticklabels=["Actual: No", "Actual: Yes"],
        annot_kws={"size": 12, "fontweight": "bold"},
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_name}\n(Test Set, Threshold = 0.50)")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    fig.tight_layout()
    fig.savefig(charts_dir / "09_confusion_matrix_best_model.png")
    plt.close(fig)


def save_shap_charts(
    shap_pos: np.ndarray,
    base_value: float,
    X_sample_t: np.ndarray,
    X_sample_raw: pd.DataFrame,
    sample_ids: pd.Series,
    sample_probs: np.ndarray,
    feature_names: list[str],
    best_name: str,
    charts_dir: Path,
) -> tuple[str, float]:
    """Generate global beeswarm, global mean |SHAP| bar, and local high-risk waterfall."""
    X_shap_df = pd.DataFrame(X_sample_t, columns=feature_names)

    # Chart 10: Global SHAP Beeswarm Summary
    plt.figure(figsize=(10.8, 6.8))
    shap.summary_plot(shap_pos, X_shap_df, max_display=15, show=False)
    plt.title(
        f"SHAP Global Impact Summary — {best_name}\n(Positive = pushes prediction toward Churn)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    plt.tight_layout()
    plt.savefig(charts_dir / "10_shap_summary_beeswarm.png", dpi=160, bbox_inches="tight")
    plt.close("all")

    # Chart 11: Mean |SHAP| Importance Bar Chart
    mean_abs = np.abs(shap_pos).mean(axis=0)
    imp_series = (
        pd.Series(mean_abs, index=feature_names).sort_values(ascending=True).tail(15)
    )

    fig, ax = plt.subplots(figsize=(10.4, 6.4))
    bars = ax.barh(imp_series.index, imp_series.values, color=COLOR_PRIMARY, height=0.68)
    ax.set_title(f"Top 15 Churn Drivers by Mean |SHAP Value| — {best_name}")
    ax.set_xlabel("Mean Absolute SHAP Impact")
    ax.set_xlim(0, imp_series.max() * 1.18)
    for bar, val in zip(bars, imp_series.values):
        ax.text(
            val + imp_series.max() * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            ha="left",
            fontsize=9.2,
            fontweight="bold",
            color=COLOR_PRIMARY,
        )
    fig.tight_layout()
    fig.savefig(charts_dir / "11_shap_feature_importance_bar.png")
    plt.close(fig)

    # Chart 12: Local Waterfall Explanation for the highest-risk customer in sample
    top_idx = int(np.argmax(sample_probs))
    top_cust_id = str(sample_ids.iloc[top_idx])
    top_prob = float(sample_probs[top_idx])

    # Swap scaled numeric values for readable raw values inside the waterfall display
    display_row = X_sample_t[top_idx].copy()
    raw_num_vals = X_sample_raw.iloc[top_idx][NUMERIC_COLS].to_numpy(dtype=float)
    display_row[: len(NUMERIC_COLS)] = np.round(raw_num_vals, 2)

    explanation = shap.Explanation(
        values=shap_pos[top_idx],
        base_values=base_value,
        data=display_row,
        feature_names=feature_names,
    )

    plt.figure(figsize=(10.8, 6.2))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    plt.title(
        f"Local SHAP Breakdown — {top_cust_id} (Predicted Churn Risk: {top_prob:.1%})",
        fontsize=12.5,
        fontweight="bold",
        pad=16,
    )
    plt.savefig(
        charts_dir / "12_shap_waterfall_high_risk.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close("all")

    return top_cust_id, top_prob


def main() -> None:
    setup_plot_style()

    project_root = Path(__file__).resolve().parent.parent
    clean_path = project_root / "data" / "customer_churn_clean.csv"
    charts_dir = project_root / "outputs" / "charts"
    models_dir = project_root / "outputs" / "models"
    summary_path = project_root / "outputs" / "model_summary.txt"

    if not clean_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {clean_path}. Run Step 2 first: python src/eda_and_cleaning.py"
        )

    charts_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load cleaned dataset
    df = pd.read_csv(clean_path)
    X = df[FEATURE_COLS].copy()
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    cust_ids = df["customerID"].copy()

    # Stratified train/test split keeps churn class ratio identical across splits
    X_train, X_test, y_train, y_test, _, ids_test = train_test_split(
        X,
        y,
        cust_ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    print("=" * 64)
    print("STEP 3: TRAINING MODELS WITH CLASS IMBALANCE HANDLING")
    print("=" * 64)
    print(f"Train samples    : {len(X_train):,} (Churn=Yes: {pos_count:,} | {pos_count/len(y_train)*100:.2f}%)")
    print(f"Test samples     : {len(X_test):,} (Churn=Yes: {int(y_test.sum()):,} | {y_test.mean()*100:.2f}%)")
    print(f"scale_pos_weight : {scale_pos_weight:.3f}")
    print("-" * 64)

    # 2. Cross-validate and evaluate all 5 candidates
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_model_candidates(scale_pos_weight)

    results_rows = []
    fitted_pipelines: dict[str, ImbPipeline] = {}
    curve_data: dict[str, dict] = {}

    for name, pipe in candidates.items():
        print(f"Training & cross-validating: {name} ...")
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["roc_auc", "f1", "recall"],
            n_jobs=1,
        )

        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)

        metrics = {
            "Model": name,
            "CV_ROC_AUC": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "CV_F1": round(float(cv_scores["test_f1"].mean()), 4),
            "CV_Recall": round(float(cv_scores["test_recall"].mean()), 4),
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "PR_AUC": round(float(average_precision_score(y_test, y_prob)), 4),
        }
        results_rows.append(metrics)
        fitted_pipelines[name] = pipe
        curve_data[name] = {
            "y_prob": y_prob,
            "y_pred": y_pred,
            "roc_auc": metrics["ROC_AUC"],
            "pr_auc": metrics["PR_AUC"],
        }

    results_df = (
        pd.DataFrame(results_rows)
        .sort_values(by=["ROC_AUC", "F1"], ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(models_dir / "model_comparison.csv", index=False)

    # 3. Select winner & extract a pure scikit-learn inference pipeline (no SMOTE at inference)
    best_name = str(results_df.iloc[0]["Model"])
    best_metrics = results_df.iloc[0].to_dict()
    best_imb_pipe = fitted_pipelines[best_name]
    fitted_preprocessor = best_imb_pipe.named_steps["preprocessor"]
    fitted_classifier = best_imb_pipe.named_steps["classifier"]

    inference_pipeline = SkPipeline(
        steps=[
            ("preprocessor", fitted_preprocessor),
            ("classifier", fitted_classifier),
        ]
    )

    y_test_pred = curve_data[best_name]["y_pred"]
    best_report = classification_report(
        y_test,
        y_test_pred,
        target_names=["Retained (No)", "Churned (Yes)"],
        digits=4,
    )

    # 4. Compute SHAP values & plots on a stratified/random test sample
    print("-" * 64)
    print(f"Best model selected : {best_name} (Test ROC-AUC = {best_metrics['ROC_AUC']:.4f})")
    print("Computing SHAP explainability plots...")

    feature_names = get_clean_feature_names(fitted_preprocessor)
    X_train_t = fitted_preprocessor.transform(X_train)
    X_test_t = fitted_preprocessor.transform(X_test)

    rng = np.random.default_rng(RANDOM_STATE)
    sample_size = min(400, len(X_test))
    sample_pos = rng.choice(len(X_test), size=sample_size, replace=False)

    X_sample_raw = X_test.iloc[sample_pos].reset_index(drop=True)
    ids_sample = ids_test.iloc[sample_pos].reset_index(drop=True)
    X_sample_t = X_test_t[sample_pos]

    shap_pos, base_val, rows_used, shap_method = compute_shap_values(
        fitted_classifier,
        X_train_t,
        X_sample_t,
        feature_names,
    )

    # Align arrays in case model-agnostic fallback trimmed sample count
    X_sample_t_used = X_sample_t[:rows_used]
    X_sample_raw_used = X_sample_raw.iloc[:rows_used].reset_index(drop=True)
    ids_sample_used = ids_sample.iloc[:rows_used].reset_index(drop=True)
    sample_probs_used = inference_pipeline.predict_proba(X_sample_raw_used)[:, 1]

    # Top 10 global drivers by mean |SHAP|
    mean_abs_shap = np.abs(shap_pos).mean(axis=0)
    top_drivers = (
        pd.Series(mean_abs_shap, index=feature_names)
        .sort_values(ascending=False)
        .head(10)
    )

    # 5. Save charts 07–12
    save_model_comparison_chart(results_df, charts_dir)
    save_roc_pr_curves_chart(curve_data, y_test, charts_dir)
    save_confusion_matrix_chart(y_test, y_test_pred, best_name, charts_dir)
    top_cust_id, top_cust_prob = save_shap_charts(
        shap_pos=shap_pos,
        base_value=base_val,
        X_sample_t=X_sample_t_used,
        X_sample_raw=X_sample_raw_used,
        sample_ids=ids_sample_used,
        sample_probs=sample_probs_used,
        feature_names=feature_names,
        best_name=best_name,
        charts_dir=charts_dir,
    )

    # 6. Save model artifacts & metadata for Step 4 Streamlit dashboard
    joblib.dump(inference_pipeline, models_dir / "best_churn_model.joblib")

    bg_n = min(100, len(X_train_t))
    bg_idx = rng.choice(len(X_train_t), size=bg_n, replace=False)
    shap_background = pd.DataFrame(X_train_t[bg_idx], columns=feature_names)
    joblib.dump(shap_background, models_dir / "shap_background.joblib")

    cat_options = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_COLS
    }
    metadata = {
        "best_model_name": best_name,
        "shap_method": shap_method,
        "best_model_metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in best_metrics.items()
        },
        "all_models_metrics": results_df.to_dict(orient="records"),
        "feature_columns": FEATURE_COLS,
        "numeric_columns": NUMERIC_COLS,
        "binary_int_columns": BINARY_INT_COLS,
        "categorical_columns": CATEGORICAL_COLS,
        "categorical_options": cat_options,
        "transformed_feature_names": feature_names,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "overall_churn_rate_pct": round(float(y.mean() * 100), 2),
        "tenure_min": int(df["tenure"].min()),
        "tenure_max": int(df["tenure"].max()),
        "monthly_charges_min": round(float(df["MonthlyCharges"].min()), 2),
        "monthly_charges_max": round(float(df["MonthlyCharges"].max()), 2),
        "example_high_risk_customer": top_cust_id,
        "example_high_risk_prob": round(top_cust_prob, 4),
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    # 7. Save and print summary report
    lines = [
        "=" * 64,
        "STEP 3 COMPLETE: MODELING, IMBALANCE HANDLING & SHAP SUMMARY",
        "=" * 64,
        f"Best Model Selected  : {best_name}",
        f"SHAP Explainer Used  : {shap_method} ({rows_used} test samples)",
        f"High-Risk Waterfall  : {top_cust_id} (pred. churn risk = {top_cust_prob:.1%})",
        "",
        "TEST SET MODEL COMPARISON (sorted by ROC-AUC, threshold = 0.50)",
        results_df.to_string(index=False),
        "",
        f"CLASSIFICATION REPORT — {best_name}",
        best_report.rstrip(),
        "",
        "TOP 10 GLOBAL CHURN DRIVERS (Mean |SHAP|)",
    ]
    for feat, score in top_drivers.items():
        lines.append(f"  {feat:<34}: {score:.4f}")

    lines.extend(
        [
            "",
            "SAVED MODEL ARTIFACTS",
            "  outputs/models/best_churn_model.joblib",
            "  outputs/models/model_metadata.json",
            "  outputs/models/model_comparison.csv",
            "  outputs/models/shap_background.joblib",
            "",
            "SAVED CHARTS (07–12)",
            "  outputs/charts/07_model_comparison.png",
            "  outputs/charts/08_roc_pr_curves.png",
            "  outputs/charts/09_confusion_matrix_best_model.png",
            "  outputs/charts/10_shap_summary_beeswarm.png",
            "  outputs/charts/11_shap_feature_importance_bar.png",
            "  outputs/charts/12_shap_waterfall_high_risk.png",
            "=" * 64,
        ]
    )
    summary_text = "\n".join(lines)
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()