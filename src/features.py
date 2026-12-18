import pandas as pd


def build_features(df):
    """
    Create machine-learning features from cleaned order data.

    Args:
        df (pd.DataFrame): Cleaned orders DataFrame.

    Returns:
        pd.DataFrame: Feature-engineered DataFrame.
    """

    # Step 1: Copy the original DataFrame
    features = df.copy()

    # Step 2: Extract date-time features
    features["order_month"] = features["order_date"].dt.month

    features["order_dayofweek"] = (
        features["order_date"].dt.dayofweek
    )

    features["is_weekend"] = (
        features["order_dayofweek"].isin([5, 6])
    )

    # Step 3: Create derived features
    features["delay_min"] = (
        features["actual_delivery_min"]
        - features["promised_eta_min"]
    )

    features["delay_ratio"] = (
        features["delay_min"]
        / features["promised_eta_min"]
    )

    features["value_per_item"] = (
        features["order_value_inr"]
        / features["items_count"]
    )

    # Step 4: Create distance bands
    distance_bins = [0, 2, 5, 10, 15]

    distance_labels = [
        "Near",
        "Short",
        "Medium",
        "Long"
    ]

    features["distance_band"] = pd.cut(
        features["delivery_distance_km"],
        bins=distance_bins,
        labels=distance_labels,
        include_lowest=True
    )

    # Step 5: Encode membership levels
    membership_mapping = {
        "Basic": 0,
        "Silver": 1,
        "Gold": 2
    }

    features["membership_level_code"] = (
        features["membership_level"].map(membership_mapping)
    )

    # Step 6: Validate categorical transformations
    if features["distance_band"].isna().any():
        raise ValueError("Some delivery distances were not assigned a band.")

    if features["membership_level_code"].isna().any():
        raise ValueError("Unknown membership level found.")

    # Step 7: Apply one-hot encoding
    nominal_columns = [
        "city_tier",
        "cuisine_category",
        "payment_mode",
        "weather"
    ]

    features = pd.get_dummies(
        features,
        columns=nominal_columns,
        dtype=int
    )

    return features