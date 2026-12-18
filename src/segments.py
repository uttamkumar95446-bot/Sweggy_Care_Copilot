
import joblib
from pathlib import Path
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


def build_customer_features(orders):
    """
    Convert order-level data into customer-level features.

    Each customer will have exactly one row.

    Args:
        orders: Feature-engineered order DataFrame.

    Returns:
        DataFrame containing one row per customer.
    """

    customer_features = (
        orders.groupby("customer_id")
        .agg(
            order_count=("order_id", "count"),

            avg_order_value=("order_value_inr", "mean"),
            median_order_value=("order_value_inr", "median"),

            avg_items_count=("items_count", "mean"),
            avg_delivery_distance=("delivery_distance_km", "mean"),

            avg_promised_eta=("promised_eta_min", "mean"),
            avg_actual_delivery=("actual_delivery_min", "mean"),
            avg_delay=("delay_min", "mean"),
            avg_delay_ratio=("delay_ratio", "mean"),

            avg_restaurant_rating=("restaurant_rating", "mean"),

            customer_age=("customer_age", "mean"),
            customer_tenure_days=("customer_tenure_days", "mean"),
            orders_last_90d=("orders_last_90d", "mean"),
            avg_customer_order_value=("avg_order_value_inr", "mean"),

            membership_level_code=("membership_level_code", "mean"),

            high_value_order_rate=("is_high_value_order", "mean")
        )
        .reset_index()
    )

    # Basic validation
    if customer_features["customer_id"].duplicated().any():
        raise ValueError("Duplicate customers found.")

    if customer_features.isna().sum().sum() > 0:
        raise ValueError("Missing values found in customer features.")

    return customer_features

def evaluate_clusters(customer_features):
    """
    Evaluate KMeans clustering for K = 2 to 6.

    StandardScaler is fitted on customer-level numerical
    features before clustering.

    Returns:
        results: DataFrame containing inertia and silhouette scores.
        best_pipeline: Pipeline with the best silhouette score.
    """

    from sklearn.pipeline import Pipeline

    # Exclude customer ID from clustering.
    feature_columns = [
        column
        for column in customer_features.columns
        if column != "customer_id"
    ]

    X = customer_features[feature_columns].copy()

    # Scale features because KMeans uses distances.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    results = []
    best_score = float("-inf")
    best_pipeline = None

    for k in range(2, 7):

        kmeans = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = kmeans.fit_predict(X_scaled)

        inertia = kmeans.inertia_

        silhouette = silhouette_score(
            X_scaled,
            labels
        )

        results.append({
            "k": k,
            "inertia": inertia,
            "silhouette_score": silhouette
        })

        print(
            f"K={k} | "
            f"Inertia={inertia:.2f} | "
            f"Silhouette={silhouette:.4f}"
        )

        if silhouette > best_score:
            best_score = silhouette

            best_pipeline = Pipeline([
                ("scaler", scaler),
                ("kmeans", kmeans)
            ])

    results_df = pd.DataFrame(results)

    return results_df, best_pipeline

def save_segmenter(model):
    """
    Save the selected customer segmentation model.
    """

    project_root = Path(__file__).resolve().parents[1]
    model_path = project_root / "models" / "segmenter.pkl"

    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)

    print(f"Segmenter saved to: {model_path}")

def assign_customer_segments(customer_features, model):
    """
    Assign a cluster number to every customer.
    """

    feature_columns = [
        column
        for column in customer_features.columns
        if column != "customer_id"
    ]

    X = customer_features[feature_columns]

    labels = model.predict(X)

    segmented_customers = customer_features.copy()
    segmented_customers["segment"] = labels

    return segmented_customers

def profile_segments(segmented_customers):
    """
    Calculate average customer characteristics
    for each cluster.
    """

    profile = (
        segmented_customers
        .groupby("segment")
        .mean(numeric_only=True)
        .round(2)
    )

    return profile
