"""
Step 4: Interactive Customer Churn Prediction Dashboard (Streamlit)
Project: Customer Churn Prediction (CODTECH Data Science & Analytics Internship)
Author: Anushri Sawant (Intern ID: CIS1699)

Run from project root:
    streamlit run dashboard/app.py

Reads:
    data/customer_churn_clean.csv
    outputs/models/best_churn_model.joblib
    outputs/models/model_metadata.json
    outputs/models/model_comparison.csv
    outputs/models/shap_background.joblib
    outputs/charts/01_*.png ... 12_*.png
"""

import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Must be the first Streamlit command
st.set_page_config(
    page_title="Customer Churn Prediction | Anushri Sawant",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Color palette matching Steps 2 & 3 charts
COLOR_NO = "#2A9D8F"       # Retained (Low risk)
COLOR_YES = "#E76F51"      # Churned (High risk)
COLOR_PRIMARY = "#264653"  # Primary dark slate
COLOR_ACCENT = "#F4A261"   # Medium risk / highlight
COLOR_MUTED = "#457B9D"    # Secondary accent

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "customer_churn_clean.csv"
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"

MODEL_PATH = MODELS_DIR / "best_churn_model.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
COMP_PATH = MODELS_DIR / "model_comparison.csv"
SHAP_BG_PATH = MODELS_DIR / "shap_background.joblib"

PROTECTION_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]
ALL_INTERNET_ADDONS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Quick-load presets for live demos and dashboard screenshots
PROFILE_PRESETS = {
    "Custom Input": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 79.50,
    },
    "High-Risk Profile": {
        "gender": "Male",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 96.40,
    },
    "Low-Risk Loyal Profile": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 58,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "Yes",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 69.80,
    },
}


# ---------------------------------------------------------------------------
# Data & Artifact Loaders (Cached)
# ---------------------------------------------------------------------------
@st.cache_data
def load_clean_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)
    return df


@st.cache_data
def load_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_comparison(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_resource
def load_model(path: Path):
    return joblib.load(path)


@st.cache_resource
def load_shap_background(path: Path) -> pd.DataFrame:
    return joblib.load(path)


@st.cache_data
def score_customers(df: pd.DataFrame, _model, feature_cols: list[str]) -> pd.DataFrame:
    """Compute live churn probability and risk tier for every customer row."""
    scored = df.copy()
    probs = _model.predict_proba(scored[feature_cols])[:, 1]
    scored["ChurnProbability"] = probs
    scored["RiskTier"] = np.select(
        [probs >= 0.65, probs >= 0.35],
        ["High", "Medium"],
        default="Low",
    )
    return scored


@st.cache_resource
def build_single_explainer(_classifier, _bg_array: np.ndarray):
    """Build a cached SHAP explainer matching the winning classifier type."""
    cls_name = type(_classifier).__name__
    if "XGB" in cls_name or "RandomForest" in cls_name:
        try:
            return shap.TreeExplainer(_classifier), "TreeExplainer (log-odds)"
        except Exception:
            pass
    if "LogisticRegression" in cls_name:
        try:
            return shap.LinearExplainer(_classifier, _bg_array), "LinearExplainer (log-odds)"
        except Exception:
            pass
    return (
        shap.Explainer(_classifier.predict_proba, _bg_array[:40]),
        "Model-Agnostic Explainer (probability)",
    )


def extract_single_shap_vector(raw_vals) -> np.ndarray:
    """Normalize SHAP output across versions into a 1D vector for class 1 (Churn=Yes)."""
    if isinstance(raw_vals, list):
        arr = np.asarray(raw_vals[1], dtype=float)
        return arr[0] if arr.ndim == 2 else arr.ravel()
    arr = np.asarray(
        raw_vals.values if hasattr(raw_vals, "values") else raw_vals,
        dtype=float,
    )
    if arr.ndim == 3:
        return arr[0, :, 1]
    if arr.ndim == 2:
        return arr[0, :]
    return arr.ravel()


def check_required_artifacts() -> None:
    """Stop cleanly with a helpful message if prior steps haven't been run."""
    missing = [
        str(p.relative_to(PROJECT_ROOT))
        for p in (DATA_PATH, MODEL_PATH, META_PATH, COMP_PATH, SHAP_BG_PATH)
        if not p.exists()
    ]
    if missing:
        st.error(
            "Required project files are missing:\n\n"
            + "\n".join(f"- `{m}`" for m in missing)
            + "\n\nPlease run `python src/eda_and_cleaning.py` and `python src/train_model.py` first."
        )
        st.stop()


def classify_risk(prob: float) -> tuple[str, str]:
    """Return human-readable risk label and hex color."""
    if prob >= 0.65:
        return "High Risk", COLOR_YES
    if prob >= 0.35:
        return "Medium Risk", COLOR_ACCENT
    return "Low Risk", COLOR_NO


def build_retention_recommendations(profile: dict, prob: float) -> list[str]:
    """Generate actionable, profile-specific retention suggestions."""
    tips: list[str] = []
    if profile["Contract"] == "Month-to-month":
        tips.append(
            "**Contract Upgrade Offer:** Offer a 10–15% loyalty discount to migrate from Month-to-month to a 1-year or 2-year plan."
        )
    if profile["PaymentMethod"] == "Electronic check":
        tips.append(
            "**Autopay Incentive:** Provide a small monthly bill credit (e.g., $5/month) for switching from Electronic check to automatic bank or card billing."
        )
    if profile["InternetService"] == "Fiber optic" and profile["TechSupport"] == "No":
        tips.append(
            "**Proactive Tech Support Bundle:** High-tier Fiber optic subscribers without Tech Support show elevated churn—offer a free 3-month support trial."
        )
    if profile["InternetService"] != "No" and profile["OnlineSecurity"] == "No":
        tips.append(
            "**Security Add-on Pitch:** Bundle Online Security at a discounted rate to increase service stickiness and perceived value."
        )
    if profile["tenure"] <= 12:
        tips.append(
            "**Early-Lifecycle Check-in:** New customers in their first 12 months are most sensitive to service friction—schedule an onboarding call or satisfaction survey."
        )
    if profile["MonthlyCharges"] >= 85.0:
        tips.append(
            "**Plan Right-Sizing Review:** Audit unused add-ons (such as streaming packages) and present a better-fit bundle to reduce bill shock."
        )

    if not tips:
        if prob >= 0.35:
            tips.append(
                "**Targeted Check-in:** Schedule a routine account health review and share personalized loyalty perks before renewal."
            )
        else:
            tips.append(
                "**Maintain Loyalty:** This account displays strong retention signals—enroll in referral rewards or low-friction appreciation offers."
            )
    return tips


def make_plotly_gauge(prob: float, threshold: float) -> go.Figure:
    """Create a sleek Plotly gauge chart showing churn probability vs threshold."""
    risk_label, bar_color = classify_risk(prob)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 38, "color": COLOR_PRIMARY}},
            title={"text": f"Predicted Churn Risk ({risk_label})", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color, "thickness": 0.32},
                "bgcolor": "#F4F6F8",
                "borderwidth": 1,
                "bordercolor": "#E0E0E0",
                "steps": [
                    {"range": [0, 35], "color": "rgba(42, 157, 143, 0.22)"},
                    {"range": [35, 65], "color": "rgba(244, 162, 97, 0.25)"},
                    {"range": [65, 100], "color": "rgba(231, 111, 81, 0.25)"},
                ],
                "threshold": {
                    "line": {"color": COLOR_PRIMARY, "width": 4},
                    "thickness": 0.80,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=20))
    return fig


def render_saved_chart(filename: str, caption: str) -> None:
    """Display a saved Matplotlib/Seaborn PNG chart if it exists."""
    chart_path = CHARTS_DIR / filename
    if chart_path.exists():
        st.image(str(chart_path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Chart not found: `outputs/charts/{filename}`")


# ---------------------------------------------------------------------------
# Page Renderers
# ---------------------------------------------------------------------------
def page_overview(filtered_df: pd.DataFrame, model, feature_cols: list[str]) -> None:
    st.title("Customer Churn Prediction — Executive Overview")
    st.caption(
        "Interactive analytics view powered by the cleaned telecom/subscription dataset and trained ML pipeline."
    )

    if filtered_df.empty:
        st.warning("No customers match the selected sidebar filters. Broaden at least one filter.")
        return

    scored_df = score_customers(filtered_df, model, feature_cols)
    total_customers = len(scored_df)
    churned_count = int(scored_df["Churn_Flag"].sum())
    churn_rate = scored_df["Churn_Flag"].mean() * 100
    monthly_rev_risk = float(scored_df.loc[scored_df["Churn_Flag"] == 1, "MonthlyCharges"].sum())
    high_risk_active = int(
        ((scored_df["Churn"] == "No") & (scored_df["RiskTier"] == "High")).sum()
    )

    # Top KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{total_customers:,}")
    c2.metric("Churned Customers", f"{churned_count:,}")
    c3.metric("Churn Rate", f"{churn_rate:.1f}%")
    c4.metric("Monthly Rev. at Risk", f"${monthly_rev_risk:,.0f}")
    c5.metric("Active High-Risk Flags", f"{high_risk_active:,}")

    st.divider()

    # Side-by-side overview charts
    left, right = st.columns(2)
    with left:
        counts = scored_df["Churn"].value_counts().reindex(["No", "Yes"], fill_value=0)
        fig_donut = px.pie(
            names=["Retained (No)", "Churned (Yes)"],
            values=counts.values,
            hole=0.52,
            color=["Retained (No)", "Churned (Yes)"],
            color_discrete_map={
                "Retained (No)": COLOR_NO,
                "Churned (Yes)": COLOR_YES,
            },
            title="Churn Share in Filtered Segment",
        )
        fig_donut.update_traces(textinfo="percent+label", textfont_size=12)
        fig_donut.update_layout(height=360, showlegend=False, margin=dict(t=50, b=20))
        st.plotly_chart(fig_donut, use_container_width=True)

    with right:
        contract_order = ["Month-to-month", "One year", "Two year"]
        grp = (
            scored_df.groupby("Contract")["Churn_Flag"]
            .agg(count="count", rate="mean")
            .reindex([c for c in contract_order if c in scored_df["Contract"].unique()])
            .reset_index()
        )
        grp["rate_pct"] = grp["rate"] * 100
        fig_bar = px.bar(
            grp,
            x="Contract",
            y="rate_pct",
            color="Contract",
            text=grp["rate_pct"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={
                "Month-to-month": COLOR_YES,
                "One year": COLOR_ACCENT,
                "Two year": COLOR_NO,
            },
            labels={"rate_pct": "Churn Rate (%)"},
            title="Churn Rate by Contract Type",
            hover_data={"count": True, "rate_pct": ":.2f"},
        )
        fig_bar.update_traces(textposition="outside")
        fig_bar.update_layout(
            height=360,
            showlegend=False,
            yaxis_range=[0, max(grp["rate_pct"].max() * 1.25, 10)],
            margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()

    # High-risk watchlist table
    st.subheader("Top 10 Highest-Risk Active Customers (Model Watchlist)")
    active_df = scored_df[scored_df["Churn"] == "No"].sort_values(
        by="ChurnProbability", ascending=False
    )
    watchlist_cols = [
        "customerID",
        "Contract",
        "tenure",
        "InternetService",
        "PaymentMethod",
        "MonthlyCharges",
        "ChurnProbability",
        "RiskTier",
    ]
    if active_df.empty:
        st.info("No active (Churn = No) customers inside the current filter selection.")
    else:
        top10 = active_df.head(10)[watchlist_cols].copy()
        st.dataframe(
            top10.style.format(
                {"MonthlyCharges": "${:,.2f}", "ChurnProbability": "{:.1%}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        csv_bytes = active_df[watchlist_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Scored Active Customers (CSV)",
            data=csv_bytes,
            file_name="scored_active_customers_watchlist.csv",
            mime="text/csv",
        )


def page_eda(filtered_df: pd.DataFrame) -> None:
    st.title("Interactive Exploratory Data Analysis (EDA)")
    st.caption("Slice churn patterns dynamically using the sidebar filters.")

    if filtered_df.empty:
        st.warning("No customers match the selected sidebar filters.")
        return

    col1, col2 = st.columns(2)
    with col1:
        pay_grp = (
            filtered_df.groupby("PaymentMethod")["Churn_Flag"]
            .mean()
            .mul(100)
            .sort_values(ascending=True)
            .reset_index()
        )
        fig_pay = px.bar(
            pay_grp,
            x="Churn_Flag",
            y="PaymentMethod",
            orientation="h",
            text=pay_grp["Churn_Flag"].map(lambda v: f"{v:.1f}%"),
            color="PaymentMethod",
            color_discrete_map={"Electronic check": COLOR_YES},
            labels={"Churn_Flag": "Churn Rate (%)", "PaymentMethod": ""},
            title="Churn Rate by Payment Method",
        )
        fig_pay.update_traces(
            marker_color=[
                COLOR_YES if m == "Electronic check" else COLOR_PRIMARY
                for m in pay_grp["PaymentMethod"]
            ],
            textposition="outside",
        )
        fig_pay.update_layout(
            height=360,
            showlegend=False,
            xaxis_range=[0, max(pay_grp["Churn_Flag"].max() * 1.25, 10)],
        )
        st.plotly_chart(fig_pay, use_container_width=True)

    with col2:
        net_df = filtered_df[filtered_df["InternetService"] != "No"].copy()
        if not net_df.empty:
            net_df["AddonCount"] = (net_df[PROTECTION_ADDONS] == "Yes").sum(axis=1)
            addon_grp = (
                net_df.groupby("AddonCount")["Churn_Flag"].mean().mul(100).reset_index()
            )
            addon_grp["Label"] = addon_grp["AddonCount"].map(
                lambda k: "1 Add-on" if k == 1 else f"{int(k)} Add-ons"
            )
            fig_addon = px.bar(
                addon_grp,
                x="Label",
                y="Churn_Flag",
                text=addon_grp["Churn_Flag"].map(lambda v: f"{v:.1f}%"),
                labels={"Churn_Flag": "Churn Rate (%)", "Label": "Protection/Support Add-ons"},
                title="Add-on Stickiness (Internet Subscribers)",
            )
            fig_addon.update_traces(marker_color=COLOR_PRIMARY, textposition="outside")
            fig_addon.update_layout(
                height=360,
                yaxis_range=[0, max(addon_grp["Churn_Flag"].max() * 1.25, 10)],
            )
            st.plotly_chart(fig_addon, use_container_width=True)
        else:
            st.info("Select DSL or Fiber optic in the sidebar to inspect add-on stickiness.")

    st.divider()

    col3, col4 = st.columns(2)
    with col3:
        fig_tenure = px.histogram(
            filtered_df,
            x="tenure",
            color="Churn",
            nbins=24,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map={"No": COLOR_NO, "Yes": COLOR_YES},
            labels={"tenure": "Tenure (Months)"},
            title="Tenure Distribution by Churn",
        )
        fig_tenure.update_layout(height=360)
        st.plotly_chart(fig_tenure, use_container_width=True)

    with col4:
        fig_charges = px.histogram(
            filtered_df,
            x="MonthlyCharges",
            color="Churn",
            nbins=24,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map={"No": COLOR_NO, "Yes": COLOR_YES},
            labels={"MonthlyCharges": "Monthly Charges ($)"},
            title="Monthly Charges Distribution by Churn",
        )
        fig_charges.update_layout(height=360)
        st.plotly_chart(fig_charges, use_container_width=True)

    with st.expander("View Saved Static EDA Charts (Step 2 Deliverables: 01–06)"):
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            render_saved_chart("01_churn_distribution.png", "01 — Overall Churn Distribution")
            render_saved_chart("03_churn_by_internet_and_addons.png", "03 — Internet & Add-on Analysis")
            render_saved_chart("05_churn_by_demographics.png", "05 — Demographic Segments")
        with r1c2:
            render_saved_chart("02_churn_by_contract_and_payment.png", "02 — Contract & Payment Drivers")
            render_saved_chart("04_tenure_monthly_distributions.png", "04 — Lifecycle & Billing")
            render_saved_chart("06_correlation_heatmap.png", "06 — Feature Correlation Matrix")


def page_live_predictor(model, metadata: dict, shap_bg_df: pd.DataFrame) -> None:
    st.title("Live Customer Churn Risk Predictor")
    st.caption(
        f"Powered by **{metadata['best_model_name']}** "
        f"(Test ROC-AUC: {metadata['best_model_metrics']['ROC_AUC']:.3f} | "
        f"Test Recall: {metadata['best_model_metrics']['Recall']:.3f})."
    )

    # Preset selector outside form so switching presets updates defaults cleanly
    ctrl_col1, ctrl_col2 = st.columns([1.2, 1.0])
    with ctrl_col1:
        preset_name = st.selectbox(
            "Load Example Customer Profile",
            list(PROFILE_PRESETS.keys()),
            help="Quickly test a High-Risk or Low-Risk profile, or customize every input below.",
        )
    with ctrl_col2:
        threshold = st.slider(
            "Alert Threshold (Churn Flag)",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.05,
            help="Customers with predicted churn probability at or above this threshold are flagged.",
        )

    defaults = PROFILE_PRESETS[preset_name]
    k_prefix = preset_name.replace(" ", "_").lower()
    cat_opts = metadata["categorical_options"]

    with st.form("churn_prediction_form"):
        st.subheader("Enter Customer Details")
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**Demographics & Account**")
            gender = st.selectbox(
                "Gender",
                cat_opts["gender"],
                index=cat_opts["gender"].index(defaults["gender"]),
                key=f"{k_prefix}_gender",
            )
            senior_choice = st.selectbox(
                "Senior Citizen",
                ["No (0)", "Yes (1)"],
                index=defaults["SeniorCitizen"],
                key=f"{k_prefix}_senior",
            )
            partner = st.selectbox(
                "Partner",
                cat_opts["Partner"],
                index=cat_opts["Partner"].index(defaults["Partner"]),
                key=f"{k_prefix}_partner",
            )
            dependents = st.selectbox(
                "Dependents",
                cat_opts["Dependents"],
                index=cat_opts["Dependents"].index(defaults["Dependents"]),
                key=f"{k_prefix}_dep",
            )
            tenure = st.slider(
                "Tenure (Months)",
                min_value=int(metadata["tenure_min"]),
                max_value=int(metadata["tenure_max"]),
                value=int(defaults["tenure"]),
                key=f"{k_prefix}_tenure",
            )
            contract = st.selectbox(
                "Contract Type",
                cat_opts["Contract"],
                index=cat_opts["Contract"].index(defaults["Contract"]),
                key=f"{k_prefix}_contract",
            )

        with col_b:
            st.markdown("**Core Services & Billing**")
            phone_service = st.selectbox(
                "Phone Service",
                cat_opts["PhoneService"],
                index=cat_opts["PhoneService"].index(defaults["PhoneService"]),
                key=f"{k_prefix}_phone",
            )
            multiple_lines = st.selectbox(
                "Multiple Lines",
                cat_opts["MultipleLines"],
                index=cat_opts["MultipleLines"].index(defaults["MultipleLines"]),
                key=f"{k_prefix}_multi",
            )
            internet_service = st.selectbox(
                "Internet Service",
                cat_opts["InternetService"],
                index=cat_opts["InternetService"].index(defaults["InternetService"]),
                key=f"{k_prefix}_net",
            )
            paperless_billing = st.selectbox(
                "Paperless Billing",
                cat_opts["PaperlessBilling"],
                index=cat_opts["PaperlessBilling"].index(defaults["PaperlessBilling"]),
                key=f"{k_prefix}_paperless",
            )
            payment_method = st.selectbox(
                "Payment Method",
                cat_opts["PaymentMethod"],
                index=cat_opts["PaymentMethod"].index(defaults["PaymentMethod"]),
                key=f"{k_prefix}_pay",
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=float(metadata["monthly_charges_min"]),
                max_value=float(metadata["monthly_charges_max"]),
                value=float(defaults["MonthlyCharges"]),
                step=0.50,
                key=f"{k_prefix}_monthly",
            )

        with col_c:
            st.markdown("**Internet Add-ons & Total**")
            online_security = st.selectbox(
                "Online Security",
                cat_opts["OnlineSecurity"],
                index=cat_opts["OnlineSecurity"].index(defaults["OnlineSecurity"]),
                key=f"{k_prefix}_sec",
            )
            online_backup = st.selectbox(
                "Online Backup",
                cat_opts["OnlineBackup"],
                index=cat_opts["OnlineBackup"].index(defaults["OnlineBackup"]),
                key=f"{k_prefix}_bkp",
            )
            device_protection = st.selectbox(
                "Device Protection",
                cat_opts["DeviceProtection"],
                index=cat_opts["DeviceProtection"].index(defaults["DeviceProtection"]),
                key=f"{k_prefix}_dev",
            )
            tech_support = st.selectbox(
                "Tech Support",
                cat_opts["TechSupport"],
                index=cat_opts["TechSupport"].index(defaults["TechSupport"]),
                key=f"{k_prefix}_tech",
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                cat_opts["StreamingTV"],
                index=cat_opts["StreamingTV"].index(defaults["StreamingTV"]),
                key=f"{k_prefix}_tv",
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                cat_opts["StreamingMovies"],
                index=cat_opts["StreamingMovies"].index(defaults["StreamingMovies"]),
                key=f"{k_prefix}_mov",
            )

        tc_col1, tc_col2 = st.columns([1.0, 1.5])
        with tc_col1:
            auto_total = st.checkbox(
                "Auto-estimate Total Charges (Monthly × Tenure)",
                value=True,
                key=f"{k_prefix}_autototal",
            )
        with tc_col2:
            manual_total = st.number_input(
                "Manual Total Charges ($) — used only if unchecked",
                min_value=0.0,
                max_value=15000.0,
                value=round(float(defaults["MonthlyCharges"]) * float(defaults["tenure"]), 2),
                step=10.0,
                key=f"{k_prefix}_manualtotal",
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary")

    # Enforce logical service dependencies so impossible combinations aren't scored
    notes: list[str] = []
    if phone_service == "No" and multiple_lines != "No phone service":
        multiple_lines = "No phone service"
        notes.append("Phone Service is 'No', so Multiple Lines was normalized to 'No phone service'.")

    if internet_service == "No":
        addon_vars = {
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
        }
        if any(val != "No internet service" for val in addon_vars.values()):
            online_security = online_backup = device_protection = "No internet service"
            tech_support = streaming_tv = streaming_movies = "No internet service"
            notes.append(
                "Internet Service is 'No', so all internet add-ons were normalized to 'No internet service'."
            )

    total_charges = round(monthly_charges * tenure, 2) if auto_total else round(manual_total, 2)

    customer_profile = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_choice.startswith("Yes") else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": round(float(monthly_charges), 2),
        "TotalCharges": float(total_charges),
    }

    input_df = pd.DataFrame([customer_profile])[metadata["feature_columns"]]

    if notes:
        for n in notes:
            st.info(n)

    # Always score immediately on load or form submit so UI feels live
    prob = float(model.predict_proba(input_df)[0, 1])
    risk_label, _ = classify_risk(prob)
    flagged = prob >= threshold

    st.divider()
    res_left, res_right = st.columns([1.05, 1.15])

    with res_left:
        st.plotly_chart(make_plotly_gauge(prob, threshold), use_container_width=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Tier", risk_label)
        m2.metric("Decision", "Flagged: Churn" if flagged else "Retained")
        m3.metric("Annual Value at Risk", f"${monthly_charges * 12:,.0f}")
        st.caption(
            f"Dark marker on gauge = alert threshold ({threshold:.0%}). "
            f"{'Submitted live profile updated.' if submitted else 'Showing live prediction for the selected profile.'}"
        )

    with res_right:
        st.subheader("Recommended Retention Actions")
        for tip in build_retention_recommendations(customer_profile, prob):
            st.markdown(f"- {tip}")

    st.divider()

    # Local SHAP explanation for this single customer
    st.subheader("Why Did the Model Give This Score? (Local SHAP Drivers)")
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = metadata["transformed_feature_names"]

    X_row_t = preprocessor.transform(input_df)
    explainer, explainer_label = build_single_explainer(classifier, shap_bg_df.to_numpy())
    raw_shap = explainer.shap_values(X_row_t) if hasattr(explainer, "shap_values") else explainer(X_row_t)
    shap_vec = extract_single_shap_vector(raw_shap)

    shap_df = pd.DataFrame({"Feature": feature_names, "SHAP": shap_vec})
    shap_df["AbsSHAP"] = shap_df["SHAP"].abs()
    top_shap = shap_df.sort_values("AbsSHAP", ascending=False).head(10).sort_values("SHAP")
    top_shap["Direction"] = np.where(
        top_shap["SHAP"] >= 0, "Increases Churn Risk", "Reduces Churn Risk"
    )

    fig_shap = px.bar(
        top_shap,
        x="SHAP",
        y="Feature",
        orientation="h",
        color="Direction",
        color_discrete_map={
            "Increases Churn Risk": COLOR_YES,
            "Reduces Churn Risk": COLOR_NO,
        },
        text=top_shap["SHAP"].map(lambda v: f"{v:+.3f}"),
        title=f"Top 10 Feature Contributions — {explainer_label}",
        labels={"SHAP": "SHAP Impact (positive pushes toward Churn)", "Feature": ""},
    )
    fig_shap.update_traces(textposition="outside")
    fig_shap.update_layout(height=420, legend_title_text="")
    st.plotly_chart(fig_shap, use_container_width=True)

    with st.expander("Inspect Exact Feature Vector Sent to the Model"):
        st.dataframe(input_df, use_container_width=True, hide_index=True)


def page_model_performance(comp_df: pd.DataFrame, metadata: dict) -> None:
    st.title("Model Evaluation, Imbalance Handling & SHAP")
    best_m = metadata["best_model_metrics"]

    st.success(
        f"**Selected Production Model:** {metadata['best_model_name']} "
        f"(SHAP Engine: `{metadata['shap_method']}` | "
        f"Train: {metadata['train_size']:,} rows | Test: {metadata['test_size']:,} rows)"
    )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("ROC-AUC", f"{best_m['ROC_AUC']:.4f}")
    k2.metric("PR-AUC", f"{best_m['PR_AUC']:.4f}")
    k3.metric("Recall", f"{best_m['Recall']:.4f}")
    k4.metric("F1 Score", f"{best_m['F1']:.4f}")
    k5.metric("Precision", f"{best_m['Precision']:.4f}")
    k6.metric("Accuracy", f"{best_m['Accuracy']:.4f}")

    st.divider()

    st.subheader("All Candidate Models (5-Fold CV + Held-Out Test Set)")
    metric_cols = [
        "CV_ROC_AUC",
        "CV_F1",
        "CV_Recall",
        "Accuracy",
        "Precision",
        "Recall",
        "F1",
        "ROC_AUC",
        "PR_AUC",
    ]
    available_metrics = [c for c in metric_cols if c in comp_df.columns]
    st.dataframe(
        comp_df.style.format({c: "{:.4f}" for c in available_metrics}).highlight_max(
            subset=available_metrics, color="rgba(42, 157, 143, 0.28)"
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Interactive metric comparison chart
    plot_metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]
    melted = comp_df.melt(
        id_vars="Model",
        value_vars=[c for c in plot_metrics if c in comp_df.columns],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            COLOR_PRIMARY,
            COLOR_MUTED,
            COLOR_YES,
            COLOR_ACCENT,
            COLOR_NO,
            "#6D597A",
        ],
        title="Model Comparison Across Key Classification Metrics (Test Set, Threshold = 0.50)",
    )
    fig_comp.update_layout(height=420, yaxis_range=[0, 1.05])
    st.plotly_chart(fig_comp, use_container_width=True)

    st.divider()

    tab_eval, tab_shap = st.tabs(
        ["Evaluation Curves & Confusion Matrix", "Global & Local SHAP Explainability"]
    )
    with tab_eval:
        e1, e2 = st.columns(2)
        with e1:
            render_saved_chart("08_roc_pr_curves.png", "08 — ROC & Precision-Recall Curves")
        with e2:
            render_saved_chart(
                "09_confusion_matrix_best_model.png",
                f"09 — Confusion Matrix ({metadata['best_model_name']})",
            )
        render_saved_chart("07_model_comparison.png", "07 — Static Test-Set Comparison Chart")

    with tab_shap:
        s1, s2 = st.columns(2)
        with s1:
            render_saved_chart(
                "10_shap_summary_beeswarm.png", "10 — Global SHAP Beeswarm Summary"
            )
        with s2:
            render_saved_chart(
                "11_shap_feature_importance_bar.png", "11 — Top 15 Global Churn Drivers"
            )
        render_saved_chart(
            "12_shap_waterfall_high_risk.png",
            f"12 — Local Waterfall ({metadata['example_high_risk_customer']} | Risk: {metadata['example_high_risk_prob']:.1%})",
        )


# ---------------------------------------------------------------------------
# Main App Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    check_required_artifacts()

    df = load_clean_data(DATA_PATH)
    metadata = load_metadata(META_PATH)
    comp_df = load_comparison(COMP_PATH)
    model = load_model(MODEL_PATH)
    shap_bg_df = load_shap_background(SHAP_BG_PATH)

    # Sidebar Navigation & Metadata
    with st.sidebar:
        st.markdown("## 📊 Churn Analytics")
        st.markdown(
            "**Project 13:** Customer Churn Prediction  \n"
            "**Intern:** Anushri Sawant (`CIS1699`)  \n"
            "**Program:** CODTECH Data Science (4 Weeks)"
        )
        st.divider()

        page = st.radio(
            "Navigate Dashboard",
            [
                "Executive Overview",
                "Interactive EDA",
                "Live Churn Predictor",
                "Model Performance & SHAP",
            ],
        )

        st.divider()
        st.markdown("### Segment Filters")
        st.caption("Filters apply to Executive Overview & Interactive EDA.")

        contract_options = sorted(df["Contract"].unique().tolist())
        sel_contracts = st.multiselect("Contract Type", contract_options, default=contract_options)

        internet_options = sorted(df["InternetService"].unique().tolist())
        sel_internet = st.multiselect("Internet Service", internet_options, default=internet_options)

        payment_options = sorted(df["PaymentMethod"].unique().tolist())
        sel_payment = st.multiselect("Payment Method", payment_options, default=payment_options)

        st.divider()
        st.markdown(
            f"**Best Model:** `{metadata['best_model_name']}`  \n"
            f"**Test ROC-AUC:** `{metadata['best_model_metrics']['ROC_AUC']:.4f}`  \n"
            f"**Test Recall:** `{metadata['best_model_metrics']['Recall']:.4f}`"
        )

    # Apply sidebar filters for analytical pages
    filtered_df = df[
        df["Contract"].isin(sel_contracts)
        & df["InternetService"].isin(sel_internet)
        & df["PaymentMethod"].isin(sel_payment)
    ].copy()

    if page == "Executive Overview":
        page_overview(filtered_df, model, metadata["feature_columns"])
    elif page == "Interactive EDA":
        page_eda(filtered_df)
    elif page == "Live Churn Predictor":
        page_live_predictor(model, metadata, shap_bg_df)
    else:
        page_model_performance(comp_df, metadata)


if __name__ == "__main__":
    main()