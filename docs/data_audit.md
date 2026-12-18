# Data Audit and Preparation Report

## 1. Dataset Overview

The raw dataset was generated using the provided project data generator.

| Metric | Result |
|---|---:|
| Raw rows | 4,080 |
| Raw columns | 21 |
| Duplicate rows | 80 |
| Duplicate order IDs | 80 |
| Unique order IDs after cleaning | 4,000 |
| Cleaned rows | 4,000 |
| Cleaned columns | 22 |
| Missing values after cleaning | 0 |

The raw dataset contained 80 duplicate records. These were removed using `drop_duplicates(keep="first")`.

## 2. Missing Value Analysis

The following missing values were identified in the raw dataset:

| Column | Missing values |
|---|---:|
| restaurant_rating | 169 |
| customer_age | 195 |
| All other columns | 0 |

### Imputation Strategy

Median imputation was selected for both columns.

| Column | Imputation value |
|---|---:|
| restaurant_rating | 4.1 |
| customer_age | 41.0 |

The median is less sensitive to extreme values than the mean. This makes it a suitable choice for these numerical columns.

After imputation, the cleaned dataset contained zero missing values.

## 3. Duplicate Removal

Duplicate records were identified using Pandas `duplicated()`.

The dataset contained:
- 4,080 raw records.
- 80 duplicate records.
- 4,000 records after duplicate removal.

The first occurrence of each duplicate record was retained.

The cleaned dataset contains 4,000 unique order IDs.

## 4. Outlier Detection

The Interquartile Range (IQR) method was used to identify unusually high order values.

| Statistic | Value |
|---|---:|
| Q1 | ₹245 |
| Q3 | ₹429 |
| IQR | ₹184 |
| Upper fence | ₹705 |
| High-value orders | 410 |

The upper fence was calculated using:

`Upper Fence = Q3 + (1.5 × IQR)`

`Upper Fence = 429 + (1.5 × 184) = 705`

Orders exceeding ₹705 were flagged using the `is_high_value_order` column.

These records were not deleted because high-value orders may represent genuine customer purchases.

## 5. Date Conversion

The `order_date` column was originally stored as text.

It was converted into a Pandas datetime column using the explicit format:

`%d-%m-%Y`

This allows reliable date-based feature extraction.

## 6. Feature Engineering

The following features were created:

### Date-Time Features

- `order_month`: Month of the order.
- `order_dayofweek`: Day of the week.
- `is_weekend`: Indicates whether the order was placed on Saturday or Sunday.

### Derived Numerical Features

- `delay_min`: Actual delivery time minus promised delivery time.
- `delay_ratio`: Delivery delay divided by promised ETA.
- `value_per_item`: Order value divided by item count.

### Distance Bands

Delivery distance ranged from 0.4 km to 14.0 km.

The following manually selected boundaries were used:

| Distance range | Label |
|---|---|
| 0–2 km | Near |
| 2–5 km | Short |
| 5–10 km | Medium |
| 10–15 km | Long |

The resulting distribution was:

| Distance band | Orders |
|---|---:|
| Near | 758 |
| Short | 2,065 |
| Medium | 1,081 |
| Long | 96 |

### Membership Encoding

Membership levels were encoded using an explicit ordinal mapping:

| Membership | Encoded value |
|---|---:|
| Basic | 0 |
| Silver | 1 |
| Gold | 2 |

This preserves the natural membership order.

Alphabetical integer encoding would not reliably represent the actual membership hierarchy.

### One-Hot Encoding

One-hot encoding was applied to these nominal categorical columns:

- `city_tier`
- `cuisine_category`
- `payment_mode`
- `weather`

These columns do not have a meaningful numerical order, so one-hot encoding avoids introducing an artificial ranking.

The following columns were preserved:

- `customer_id`
- `order_id`
- `refund_requested`

The refund target is retained for subsequent prediction tasks.

## 7. Feature Scaling Strategy

Feature scaling was intentionally not performed during Part A.

Scaling will be implemented later inside the modelling pipeline and fitted using training data only.

This helps prevent data leakage from the test dataset into model training.

## 8. Known Limitations and Simplifications

The current preparation process calculates median imputation values and outlier thresholds using the complete dataset.

This is a simplification for this assignment. In a production machine-learning workflow, preprocessing statistics should generally be learned from training data and then applied to validation and test data.

The dataset is synthetic, so findings should not automatically be interpreted as real-world Swiggy customer behaviour.

## 9. Final Validation

The cleaned and feature-engineered datasets passed the following checks:

- Exactly 4,000 cleaned order records.
- No remaining missing values.
- No duplicate order IDs.
- All delivery distances assigned to a distance band.
- All membership levels successfully encoded.
- Refund target preserved.
- Feature-engineered dataset contains 4,000 rows and 40 columns.

**Output files:**

- `data/processed/orders_clean.csv`
- `data/processed/orders_features.csv`

**Status:** Data cleaning and feature engineering completed successfully.