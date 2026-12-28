"""
Step 2: Data Cleaning, Exploratory Data Analysis (EDA) & Visualization
Project: Customer Churn Prediction (CODTECH Data Science & Analytics Internship)
Author: Anushri Sawant (Intern ID: CIS1699)

Inputs:
    data/customer_churn_raw.csv

Outputs:
    data/customer_churn_clean.csv
    outputs/eda_summary.txt
    outputs/charts/01_churn_distribution.png
    outputs/charts/02_churn_by_contract_and_payment.png
    outputs/charts/03_churn_by_internet_and_addons.png
    outputs/charts/04_tenure_monthly_distributions.png
    outputs/charts/05_churn_by_demographics.png
    outputs/charts/06_correlation_heatmap.png
"""

from pathlib import Path
import matplotlib

# Non-interactive backend so charts save cleanly from VS Code terminal
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Visual styling palette (colorblind-friendly teal/coral contrast)
COLOR_NO = "#2A9D8F"   # Retained (Churn = No)
COLOR_YES = "#E76F51"  # Churned (Churn = Yes)
COLOR_PRIMARY = "#264653"
COLOR_ACCENT = "#F4A261"

ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
]


def setup_plot_style() -> None:
    """Apply consistent, clean styling across all saved charts."""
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


def clean_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Clean raw churn data and track before/after audit statistics."""
    df = raw_df.copy()
    audit: dict[str, int] = {}

    audit["raw_rows"] = len(df)
    audit["raw_cols"] = df.shape[1]

    # 1. Strip whitespace from all object/text columns
    text_cols = df.select_dtypes(include="object").columns.tolist()
    # Keep TotalCharges aside for dedicated numeric coercion below
    text_cols_clean = [c for c in text_cols if c != "TotalCharges"]

    dirty_gender = (~df["gender"].isin(["Male", "Female"])).sum()
    dirty_contract = (
        ~df["Contract"].isin(["Month-to-month", "One year", "Two year"])
    ).sum()
    audit["dirty_text_values"] = int(dirty_gender + dirty_contract)

    for col in text_cols_clean:
        df[col] = df[col].astype(str).str.strip()

    # Standardize casing on columns with known casing inconsistencies
    df["gender"] = df["gender"].str.title()
    df["Contract"] = df["Contract"].str.capitalize()

    # 2. Remove exact duplicates and enforce unique customerID
    dup_before = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    id_dups = int(df.duplicated(subset=["customerID"]).sum())
    if id_dups > 0:
        df = df.drop_duplicates(subset=["customerID"], keep="first").reset_index(
            drop=True
        )
    audit["duplicates_removed"] = dup_before + id_dups

    # 3. Convert TotalCharges to numeric (turns blank ' ' strings into NaN)
    blank_total = int(df["TotalCharges"].astype(str).str.strip().eq("").sum())
    audit["blank_total_charges"] = blank_total
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Ensure MonthlyCharges is numeric
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")

    # 4. Impute missing MonthlyCharges using service-tier group medians
    missing_monthly = int(df["MonthlyCharges"].isna().sum())
    audit["nan_monthly_imputed"] = missing_monthly
    if missing_monthly > 0:
        group_medians = df.groupby(["InternetService", "PhoneService"])[
            "MonthlyCharges"
        ].transform("median")
        df["MonthlyCharges"] = df["MonthlyCharges"].fillna(group_medians)
        df["MonthlyCharges"] = df["MonthlyCharges"].fillna(
            df["MonthlyCharges"].median()
        )
    df["MonthlyCharges"] = df["MonthlyCharges"].round(2)

    # 5. Impute missing TotalCharges using domain logic
    #    - Brand-new customers (tenure == 0): billed $0.00 so far
    #    - Existing customers (tenure > 0): estimate MonthlyCharges * tenure
    total_missing_before = int(df["TotalCharges"].isna().sum())
    audit["nan_total_imputed"] = total_missing_before

    new_signup_mask = (df["tenure"] == 0) & (df["TotalCharges"].isna())
    df.loc[new_signup_mask, "TotalCharges"] = 0.0

    existing_missing_mask = (df["tenure"] > 0) & (df["TotalCharges"].isna())
    df.loc[existing_missing_mask, "TotalCharges"] = (
        df.loc[existing_missing_mask, "MonthlyCharges"]
        * df.loc[existing_missing_mask, "tenure"]
    ).round(2)

    # 6. Final type validation
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    df["tenure"] = df["tenure"].astype(int)
    df["TotalCharges"] = df["TotalCharges"].round(2)

    audit["clean_rows"] = len(df)
    audit["clean_cols"] = df.shape[1]
    audit["remaining_nulls"] = int(df.isna().sum().sum())
    audit["remaining_duplicates"] = int(df.duplicated().sum())

    return df, audit


def save_churn_distribution_chart(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 1: Overall Churn Count and Class Balance Donut Chart."""
    counts = df["Churn"].value_counts().reindex(["No", "Yes"])
    pcts = counts / counts.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    # Left: Bar counts
    bars = axes[0].bar(
        ["Retained (No)", "Churned (Yes)"],
        counts.values,
        color=[COLOR_NO, COLOR_YES],
        width=0.58,
        edgecolor="white",
        linewidth=1.5,
    )
    axes[0].set_title("Customer Count by Churn Status")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_ylim(0, counts.max() * 1.18)
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + counts.max() * 0.025,
            f"{count:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=COLOR_PRIMARY,
        )

    # Right: Donut chart
    wedges, texts, autotexts = axes[1].pie(
        counts.values,
        labels=["Retained (No)", "Churned (Yes)"],
        autopct="%1.1f%%",
        startangle=90,
        colors=[COLOR_NO, COLOR_YES],
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10.5, "fontweight": "bold"},
    )
    for autotext in autotexts:
        autotext.set_color("white")
    axes[1].text(
        0,
        0,
        f"Total\n{counts.sum():,}",
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=COLOR_PRIMARY,
    )
    axes[1].set_title("Target Class Imbalance Share")

    fig.suptitle(
        "Overall Customer Churn Distribution",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "01_churn_distribution.png")
    plt.close(fig)


def save_contract_payment_chart(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 2: Churn Rate (%) by Contract Type and Payment Method."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Contract Type
    contract_order = ["Month-to-month", "One year", "Two year"]
    contract_rates = (
        df.groupby("Contract")["Churn_Flag"].mean().reindex(contract_order) * 100
    )
    bars1 = axes[0].bar(
        contract_rates.index,
        contract_rates.values,
        color=[COLOR_YES, COLOR_ACCENT, COLOR_NO],
        width=0.58,
    )
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, max(contract_rates.values) * 1.22)
    for bar, val in zip(bars1, contract_rates.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
        )

    # Right: Payment Method (sorted ascending for horizontal bars)
    pay_rates = (df.groupby("PaymentMethod")["Churn_Flag"].mean() * 100).sort_values(
        ascending=True
    )
    pay_colors = [
        COLOR_YES if method == "Electronic check" else COLOR_PRIMARY
        for method in pay_rates.index
    ]
    bars2 = axes[1].barh(
        pay_rates.index,
        pay_rates.values,
        color=pay_colors,
        height=0.58,
    )
    axes[1].set_title("Churn Rate by Payment Method")
    axes[1].set_xlabel("Churn Rate (%)")
    axes[1].set_xlim(0, max(pay_rates.values) * 1.22)
    for bar, val in zip(bars2, pay_rates.values):
        axes[1].text(
            val + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=10,
        )

    fig.suptitle(
        "Actionable Contract & Billing Drivers of Churn",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "02_churn_by_contract_and_payment.png")
    plt.close(fig)


def save_internet_addons_chart(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 3: Churn Rate by Internet Service & Number of Protection Add-ons."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Internet Service
    net_rates = (df.groupby("InternetService")["Churn_Flag"].mean() * 100).sort_values(
        ascending=False
    )
    net_colors = [
        COLOR_YES if svc == "Fiber optic" else (COLOR_ACCENT if svc == "DSL" else COLOR_NO)
        for svc in net_rates.index
    ]
    bars1 = axes[0].bar(
        net_rates.index,
        net_rates.values,
        color=net_colors,
        width=0.58,
    )
    axes[0].set_title("Churn Rate by Internet Service")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_ylim(0, max(net_rates.values) * 1.22)
    for bar, val in zip(bars1, net_rates.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
        )

    # Right: Protection/Support Add-ons (only for customers with internet service)
    internet_df = df[df["InternetService"] != "No"].copy()
    internet_df["AddonCount"] = (internet_df[ADDON_COLS] == "Yes").sum(axis=1)
    addon_rates = internet_df.groupby("AddonCount")["Churn_Flag"].mean() * 100
    addon_labels = [f"{int(k)} Add-ons" if k != 1 else "1 Add-on" for k in addon_rates.index]

    bars2 = axes[1].bar(
        addon_labels,
        addon_rates.values,
        color=COLOR_PRIMARY,
        width=0.62,
    )
    axes[1].set_title("Churn Rate by Security/Support Add-ons\n(Internet Subscribers Only)")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_ylim(0, max(addon_rates.values) * 1.22)
    for bar, val in zip(bars2, addon_rates.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.0,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
        )

    fig.suptitle(
        "Service Tier & Add-On Stickiness Analysis",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "03_churn_by_internet_and_addons.png")
    plt.close(fig)


def save_numeric_distributions_chart(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 4: Tenure, Monthly Charges & Tenure Bucket Churn Rate."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9))
    palette = {"No": COLOR_NO, "Yes": COLOR_YES}

    # Left: Tenure distribution by Churn
    sns.histplot(
        data=df,
        x="tenure",
        hue="Churn",
        hue_order=["No", "Yes"],
        palette=palette,
        bins=24,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.42,
        ax=axes[0],
    )
    axes[0].set_title("Tenure Distribution by Churn")
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Density")

    # Middle: Monthly Charges distribution by Churn
    sns.histplot(
        data=df,
        x="MonthlyCharges",
        hue="Churn",
        hue_order=["No", "Yes"],
        palette=palette,
        bins=24,
        kde=True,
        stat="density",
        common_norm=False,
        alpha=0.42,
        ax=axes[1],
    )
    axes[1].set_title("Monthly Charges by Churn")
    axes[1].set_xlabel("Monthly Charges ($)")
    axes[1].set_ylabel("Density")

    # Right: Churn Rate across Tenure Buckets
    df_tmp = df.copy()
    df_tmp["TenureGroup"] = pd.cut(
        df_tmp["tenure"],
        bins=[-1, 12, 24, 36, 48, 60, 72],
        labels=["0-12m", "13-24m", "25-36m", "37-48m", "49-60m", "61-72m"],
    )
    bucket_rates = (
        df_tmp.groupby("TenureGroup", observed=False)["Churn_Flag"].mean() * 100
    )
    bars = axes[2].bar(
        bucket_rates.index.astype(str),
        bucket_rates.values,
        color=COLOR_YES,
        alpha=0.88,
        width=0.65,
    )
    axes[2].set_title("Churn Rate by Tenure Group")
    axes[2].set_xlabel("Tenure Bucket")
    axes[2].set_ylabel("Churn Rate (%)")
    axes[2].set_ylim(0, max(bucket_rates.values) * 1.24)
    axes[2].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, bucket_rates.values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.8,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.suptitle(
        "Customer Lifecycle & Billing Distributions",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "04_tenure_monthly_distributions.png")
    plt.close(fig)


def save_demographics_chart(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 5: Churn Rate (%) across Key Demographic & Billing Flags."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    panels = [
        (axes[0, 0], "SeniorCitizen", {0: "Non-Senior (0)", 1: "Senior (1)"}, "Senior Citizen Status"),
        (axes[0, 1], "Partner", {"No": "No Partner", "Yes": "Has Partner"}, "Partner Status"),
        (axes[1, 0], "Dependents", {"No": "No Dependents", "Yes": "Has Dependents"}, "Dependents Status"),
        (axes[1, 1], "PaperlessBilling", {"No": "Paper Bill", "Yes": "Paperless Bill"}, "Paperless Billing"),
    ]

    for ax, col, label_map, title in panels:
        series = df[col].map(label_map)
        rates = df.groupby(series)["Churn_Flag"].mean() * 100
        rates = rates.reindex(list(label_map.values()))
        bars = ax.bar(
            rates.index,
            rates.values,
            color=[COLOR_NO, COLOR_YES],
            width=0.52,
        )
        ax.set_title(title)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, max(rates.values) * 1.25)
        for bar, val in zip(bars, rates.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.8,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=10.5,
            )

    fig.suptitle(
        "Churn Rate Across Demographic & Account Segments",
        fontsize=15,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(charts_dir / "05_churn_by_demographics.png")
    plt.close(fig)


def save_correlation_heatmap(df: pd.DataFrame, charts_dir: Path) -> None:
    """Chart 6: Correlation Heatmap of Numeric & Encoded Key Features."""
    corr_df = pd.DataFrame(
        {
            "SeniorCitizen": df["SeniorCitizen"],
            "Tenure": df["tenure"],
            "MonthlyCharges": df["MonthlyCharges"],
            "TotalCharges": df["TotalCharges"],
            "IsMonthToMonth": (df["Contract"] == "Month-to-month").astype(int),
            "IsFiberOptic": (df["InternetService"] == "Fiber optic").astype(int),
            "IsElectronicCheck": (df["PaymentMethod"] == "Electronic check").astype(int),
            "AddonCount": (df[ADDON_COLS] == "Yes").sum(axis=1),
            "PaperlessBilling": (df["PaperlessBilling"] == "Yes").astype(int),
            "Churn": df["Churn_Flag"],
        }
    )

    corr_matrix = corr_df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.82, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Numeric & Key Behavioral Indicators", pad=16)
    fig.tight_layout()
    fig.savefig(charts_dir / "06_correlation_heatmap.png")
    plt.close(fig)


def build_eda_summary(df: pd.DataFrame, audit: dict) -> str:
    """Generate a concise text summary of cleaning results and top EDA findings."""
    overall_churn = df["Churn_Flag"].mean() * 100
    churned_count = int(df["Churn_Flag"].sum())
    retained_count = int(len(df) - churned_count)

    contract_rates = df.groupby("Contract")["Churn_Flag"].mean() * 100
    pay_rates = df.groupby("PaymentMethod")["Churn_Flag"].mean() * 100
    net_rates = df.groupby("InternetService")["Churn_Flag"].mean() * 100

    tenure_retained = df.loc[df["Churn"] == "No", "tenure"].median()
    tenure_churned = df.loc[df["Churn"] == "Yes", "tenure"].median()
    charge_retained = df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()
    charge_churned = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()
    monthly_rev_at_risk = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].sum()

    lines = [
        "=" * 60,
        "STEP 2 COMPLETE: DATA CLEANING & EDA SUMMARY",
        "=" * 60,
        "DATA CLEANING AUDIT",
        f"  Raw dataset shape          : {audit['raw_rows']:,} rows x {audit['raw_cols']} cols",
        f"  Casing/whitespace fixed    : {audit['dirty_text_values']} values",
        f"  Duplicate rows removed     : {audit['duplicates_removed']}",
        f"  Blank TotalCharges (' ')   : {audit['blank_total_charges']} converted to NaN",
        f"  NaN MonthlyCharges imputed : {audit['nan_monthly_imputed']} (tier median)",
        f"  NaN TotalCharges imputed   : {audit['nan_total_imputed']} (0 for tenure=0, else monthly*tenure)",
        f"  Clean dataset shape        : {audit['clean_rows']:,} rows x {audit['clean_cols']} cols",
        f"  Remaining nulls / dups     : {audit['remaining_nulls']} / {audit['remaining_duplicates']}",
        "",
        "KEY BUSINESS & CHURN METRICS",
        f"  Overall churn rate         : {overall_churn:.2f}% ({churned_count:,} Yes / {retained_count:,} No)",
        f"  Monthly revenue at risk    : ${monthly_rev_at_risk:,.2f} (from churned customers)",
        f"  Median tenure (No vs Yes)  : {tenure_retained:.1f} mo vs {tenure_churned:.1f} mo",
        f"  Mean monthly charge (No/Y) : ${charge_retained:.2f} vs ${charge_churned:.2f}",
        "",
        "CHURN RATE BY CONTRACT TYPE",
    ]
    for k in ["Month-to-month", "One year", "Two year"]:
        lines.append(f"  {k:<26}: {contract_rates[k]:.2f}%")

    lines.append("")
    lines.append("CHURN RATE BY PAYMENT METHOD")
    for k, v in pay_rates.sort_values(ascending=False).items():
        lines.append(f"  {k:<26}: {v:.2f}%")

    lines.append("")
    lines.append("CHURN RATE BY INTERNET SERVICE")
    for k, v in net_rates.sort_values(ascending=False).items():
        lines.append(f"  {k:<26}: {v:.2f}%")

    lines.extend(
        [
            "",
            "SAVED OUTPUTS",
            "  data/customer_churn_clean.csv",
            "  outputs/eda_summary.txt",
            "  outputs/charts/01_churn_distribution.png",
            "  outputs/charts/02_churn_by_contract_and_payment.png",
            "  outputs/charts/03_churn_by_internet_and_addons.png",
            "  outputs/charts/04_tenure_monthly_distributions.png",
            "  outputs/charts/05_churn_by_demographics.png",
            "  outputs/charts/06_correlation_heatmap.png",
            "=" * 60,
        ]
    )
    return "\n".join(lines)


def main() -> None:
    setup_plot_style()

    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "customer_churn_raw.csv"
    clean_path = project_root / "data" / "customer_churn_clean.csv"
    charts_dir = project_root / "outputs" / "charts"
    summary_path = project_root / "outputs" / "eda_summary.txt"

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run Step 1 first: python src/generate_data.py"
        )

    charts_dir.mkdir(parents=True, exist_ok=True)

    # Load and clean
    raw_df = pd.read_csv(raw_path, dtype={"TotalCharges": object})
    clean_df, audit = clean_dataset(raw_df)
    clean_df.to_csv(clean_path, index=False)

    # Temporary helper flag used strictly for EDA aggregations/charts
    eda_df = clean_df.copy()
    eda_df["Churn_Flag"] = (eda_df["Churn"] == "Yes").astype(int)

    # Generate and save all 6 charts
    save_churn_distribution_chart(eda_df, charts_dir)
    save_contract_payment_chart(eda_df, charts_dir)
    save_internet_addons_chart(eda_df, charts_dir)
    save_numeric_distributions_chart(eda_df, charts_dir)
    save_demographics_chart(eda_df, charts_dir)
    save_correlation_heatmap(eda_df, charts_dir)

    # Save and display summary report
    summary_text = build_eda_summary(eda_df, audit)
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)


if __name__ == "__main__":
    main()