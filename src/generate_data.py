"""
Step 1: Generate a Realistic Telecom / Subscription Customer Churn Dataset
Project: Customer Churn Prediction (CODTECH Data Science & Analytics Internship)
Author: Anushri Sawant (Intern ID: CIS1699)

Creates:
    data/customer_churn_raw.csv

Includes realistic churn behavior (contract type, tenure, fiber optic pricing,
missing tech support / online security, payment method) plus controlled raw-data
imperfections (duplicates, blank strings, NaNs, casing/whitespace noise) for
demonstrating data cleaning in Step 2.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def add_internet_addon(
    internet_service: np.ndarray,
    rng: np.random.Generator,
    p_yes: float,
) -> np.ndarray:
    """Assign 'Yes'/'No' for internet add-ons, or 'No internet service' if none."""
    has_service = internet_service != "No"
    random_choice = np.where(rng.random(len(internet_service)) < p_yes, "Yes", "No")
    return np.where(has_service, random_choice, "No internet service")


def generate_churn_dataset(n_customers: int = 7043, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible telecom/subscription churn dataset."""
    rng = np.random.default_rng(seed)

    # --- 1. Customer Identifiers & Demographics ---
    customer_id = [f"CUST-{i:05d}" for i in range(1, n_customers + 1)]
    gender = rng.choice(["Male", "Female"], size=n_customers, p=[0.50, 0.50])
    senior_citizen = rng.choice([0, 1], size=n_customers, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_customers, p=[0.48, 0.52])

    # Customers with a partner are more likely to have dependents
    dep_prob = np.where(partner == "Yes", 0.45, 0.16)
    dependents = np.where(rng.random(n_customers) < dep_prob, "Yes", "No")

    # --- 2. Account & Contract Profile ---
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_customers,
        p=[0.55, 0.21, 0.24],
    )

    # Tenure (months) correlates realistically with contract length
    mtm_tenure = np.clip(rng.exponential(scale=18, size=n_customers).astype(int) + 1, 1, 72)
    one_yr_tenure = rng.integers(6, 65, size=n_customers)
    two_yr_tenure = rng.integers(18, 73, size=n_customers)

    tenure = np.select(
        [contract == "Month-to-month", contract == "One year"],
        [mtm_tenure, one_yr_tenure],
        default=two_yr_tenure,
    )

    # Inject 14 brand-new Month-to-month signups (tenure = 0 months)
    mtm_indices = np.where(contract == "Month-to-month")[0]
    new_signup_indices = rng.choice(mtm_indices, size=14, replace=False)
    tenure[new_signup_indices] = 0

    # --- 3. Subscribed Services ---
    phone_service = rng.choice(["Yes", "No"], size=n_customers, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "Yes",
        np.where(rng.random(n_customers) < 0.46, "Yes", "No"),
        "No phone service",
    )

    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"],
        size=n_customers,
        p=[0.44, 0.34, 0.22],
    )

    online_security = add_internet_addon(internet_service, rng, p_yes=0.36)
    online_backup = add_internet_addon(internet_service, rng, p_yes=0.44)
    device_protection = add_internet_addon(internet_service, rng, p_yes=0.43)
    tech_support = add_internet_addon(internet_service, rng, p_yes=0.37)
    streaming_tv = add_internet_addon(internet_service, rng, p_yes=0.49)
    streaming_movies = add_internet_addon(internet_service, rng, p_yes=0.49)

    paperless_billing = rng.choice(["Yes", "No"], size=n_customers, p=[0.60, 0.40])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_customers,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # --- 4. Billing Charges (Derived from Subscribed Services) ---
    base_monthly = (
        np.where(phone_service == "Yes", 20.0, 0.0)
        + np.where(multiple_lines == "Yes", 5.5, 0.0)
        + np.select(
            [internet_service == "Fiber optic", internet_service == "DSL"],
            [50.0, 25.0],
            default=0.0,
        )
        + np.where(online_security == "Yes", 5.0, 0.0)
        + np.where(online_backup == "Yes", 5.0, 0.0)
        + np.where(device_protection == "Yes", 5.0, 0.0)
        + np.where(tech_support == "Yes", 5.0, 0.0)
        + np.where(streaming_tv == "Yes", 10.0, 0.0)
        + np.where(streaming_movies == "Yes", 10.0, 0.0)
        + rng.normal(0.0, 2.5, size=n_customers)
    )
    monthly_charges = np.round(np.clip(base_monthly, 18.25, 118.75), 2)

    # Total charges grow with tenure plus minor billing noise
    noise = rng.normal(0.0, 1.0, size=n_customers) * np.sqrt(tenure) * 3.0
    raw_total = monthly_charges * tenure + noise
    total_charges = np.where(
        tenure == 0,
        0.0,
        np.round(np.maximum(raw_total, monthly_charges), 2),
    )

    # --- 5. Churn Probability Model (Log-Odds -> Sigmoid) ---
    # Realistic drivers give strong signal for Scikit-Learn, XGBoost, and SHAP
    logit = (
        -1.05
        + np.select(
            [contract == "Month-to-month", contract == "One year"],
            [1.25, -0.25],
            default=-1.15,
        )
        - 0.04 * tenure
        + np.select(
            [internet_service == "Fiber optic", internet_service == "DSL"],
            [0.65, 0.0],
            default=-0.85,
        )
        + np.where(tech_support == "No", 0.45, 0.0)
        + np.where(online_security == "No", 0.40, 0.0)
        + np.where(payment_method == "Electronic check", 0.50, 0.0)
        + np.where(paperless_billing == "Yes", 0.25, 0.0)
        + np.where(senior_citizen == 1, 0.30, 0.0)
        + np.where(partner == "Yes", -0.20, 0.0)
        + np.where(dependents == "Yes", -0.25, 0.0)
        + 0.012 * (monthly_charges - 65.0)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_customers) < churn_prob, "Yes", "No")

    # --- 6. Assemble DataFrame ---
    df = pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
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
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )

    # --- 7. Inject Controlled Raw-Data Issues (for Step 2 Cleaning) ---
    # Convert TotalCharges to object dtype before inserting blank strings
    df["TotalCharges"] = df["TotalCharges"].astype(object)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # Classic blank-string bug

    nonzero_idx = df.index[df["tenure"] > 0].to_numpy()
    nan_total_idx = rng.choice(nonzero_idx, size=20, replace=False)
    df.loc[nan_total_idx, "TotalCharges"] = np.nan

    nan_monthly_idx = rng.choice(df.index.to_numpy(), size=15, replace=False)
    df.loc[nan_monthly_idx, "MonthlyCharges"] = np.nan

    # Minor casing & trailing/leading whitespace inconsistencies
    messy_gender_idx = rng.choice(df.index.to_numpy(), size=12, replace=False)
    df.loc[messy_gender_idx[:6], "gender"] = " male "
    df.loc[messy_gender_idx[6:], "gender"] = "FEMALE"

    messy_contract_idx = rng.choice(
        df.index[df["Contract"] == "Month-to-month"].to_numpy(),
        size=10,
        replace=False,
    )
    df.loc[messy_contract_idx, "Contract"] = "month-to-month "

    # Append 18 exact duplicate rows and shuffle row order
    dup_rows = df.sample(n=18, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    output_path = data_dir / "customer_churn_raw.csv"
    df = generate_churn_dataset(n_customers=7043, seed=42)
    df.to_csv(output_path, index=False)

    # Terminal verification summary
    blank_total = (df["TotalCharges"].astype(str).str.strip() == "").sum()
    missing_total = df["TotalCharges"].isna().sum()
    missing_monthly = df["MonthlyCharges"].isna().sum()
    dup_count = df.duplicated().sum()
    churn_dist = df["Churn"].value_counts(normalize=True) * 100

    print("=" * 55)
    print("STEP 1 COMPLETE: Raw Dataset Generated Successfully")
    print("=" * 55)
    print(f"Saved to         : {output_path}")
    print(f"Shape            : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows   : {dup_count}")
    print(f"Blank TotalCharges (' '): {blank_total}")
    print(f"NaN TotalCharges : {missing_total}")
    print(f"NaN MonthlyCharges: {missing_monthly}")
    print(f"Churn = No       : {churn_dist['No']:.2f}%")
    print(f"Churn = Yes      : {churn_dist['Yes']:.2f}%")
    print("-" * 55)
    print("Preview (first 3 rows):")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()