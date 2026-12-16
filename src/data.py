from pathlib import Path
import pandas as pd


# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Define the raw data directory
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def read_orders():
    """
    Read the raw orders dataset.

    Returns:
        pandas.DataFrame: Raw orders data.
    """

    orders_path = RAW_DATA_DIR / "orders.csv"

    orders = pd.read_csv(orders_path)

    return orders

def read_tickets():
    """
    Read the raw customer support tickets dataset.

    Returns:
        pandas.DataFrame: Raw tickets data.
    """

    tickets_path = RAW_DATA_DIR / "tickets.csv"

    tickets = pd.read_csv(tickets_path)

    return tickets

def audit_orders(orders):
    """
    Audit the raw orders dataset.

    Args:
        orders (pd.DataFrame): Raw orders DataFrame.

    Returns:
        dict: Summary of data quality and statistics.
    """

    audit = {
        "total_rows": len(orders),

        "total_columns": len(orders.columns),

        "missing_values": orders.isna().sum().to_dict(),

        "duplicate_rows": int(orders.duplicated().sum()),

        "unique_order_ids": int(orders["order_id"].nunique()),

        "duplicate_order_ids": int(
            orders["order_id"].duplicated().sum()
        ),

        "data_types": orders.dtypes.astype(str).to_dict(),

        "numerical_summary": orders.describe().to_dict()
    }

    return audit

def clean_orders(orders):
    """
    Clean the raw orders dataset.

    Operations:
        1. Remove duplicate rows.
        2. Convert order_date to datetime.
        3. Fill missing numerical values.
        4. Flag high-value outliers using IQR.

    Args:
        orders (pd.DataFrame): Raw orders DataFrame.

    Returns:
        pd.DataFrame: Cleaned orders DataFrame.
    """

    # Step 1: Create a copy to protect the original data
    cleaned = orders.copy()

    # Step 2: Remove duplicate rows
    cleaned = cleaned.drop_duplicates(keep="first")

    # Step 3: Convert order_date into datetime
    cleaned["order_date"] = pd.to_datetime(
        cleaned["order_date"],
        format="%d-%m-%Y"
    )

    # Step 4: Fill missing restaurant ratings
    rating_median = cleaned["restaurant_rating"].median()

    cleaned["restaurant_rating"] = cleaned[
        "restaurant_rating"
    ].fillna(rating_median)

    # Step 5: Fill missing customer ages
    age_median = cleaned["customer_age"].median()

    cleaned["customer_age"] = cleaned[
        "customer_age"
    ].fillna(age_median)

    # Step 6: Calculate IQR for order values
    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)

    iqr = q3 - q1

    upper_fence = q3 + (1.5 * iqr)

    # Step 7: Flag high-value orders
    cleaned["is_high_value_order"] = (
        cleaned["order_value_inr"] > upper_fence
    )

    # Step 8: Validate the cleaned dataset
    if cleaned.isna().sum().sum() != 0:
        raise ValueError("Missing values remain in the cleaned dataset.")

    if not cleaned["order_id"].is_unique:
        raise ValueError("Duplicate order IDs remain in the cleaned dataset.")

    return cleaned