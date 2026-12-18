# Exploratory Data Analysis (EDA) Findings

## 1. Introduction

Exploratory Data Analysis was performed on the cleaned order dataset containing 4,000 records.

The purpose was to understand numerical distributions, identify potential outliers, investigate correlations with refund requests, and examine refund rates across selected categorical variables.

## 2. Five-Number Summary

The five-number summary was calculated for four numerical features.

| Statistic | Order Value (INR) | Delivery Distance (km) | Actual Delivery (min) | Restaurant Rating |
|---|---:|---:|---:|---:|
| Minimum | 95.0 | 0.4 | 13.0 | 2.5 |
| Q1 (25%) | 245.0 | 2.4 | 39.0 | 3.8 |
| Median | 311.0 | 3.7 | 49.0 | 4.1 |
| Q3 (75%) | 429.0 | 5.4 | 59.0 | 4.4 |
| Maximum | 8874.0 | 14.0 | 290.0 | 5.0 |

### Observations

- The median order value is ₹311.
- Half of the delivery distances fall between 2.4 km and 5.4 km.
- The median actual delivery time is 49 minutes.
- Restaurant ratings have a median of 4.1.

## 3. Skewness Analysis

Skewness was calculated to understand the shape of numerical distributions.

| Feature | Skewness |
|---|---:|
| order_value_inr | 12.593882 |
| actual_delivery_min | 2.599167 |
| delivery_distance_km | 1.064878 |
| restaurant_rating | -0.143823 |

### Observations

**Order value:** Extremely positively skewed. A relatively small number of high-value orders extend the upper tail of the distribution.

**Actual delivery time:** Positively skewed. Some deliveries take considerably longer than typical deliveries.

**Delivery distance:** Moderately positively skewed, indicating that shorter delivery distances are more common.

**Restaurant rating:** Slightly negatively skewed and relatively close to a symmetric distribution.

## 4. Outlier Detection

The Interquartile Range (IQR) method was used to identify outliers.

The lower and upper boundaries were calculated as:

- Lower fence = Q1 - 1.5 × IQR
- Upper fence = Q3 + 1.5 × IQR

| Feature | Lower Fence | Upper Fence | Outlier Count |
|---|---:|---:|---:|
| order_value_inr | -31.00 | 705.00 | 410 |
| delivery_distance_km | -2.10 | 9.90 | 105 |
| actual_delivery_min | 9.00 | 89.00 | 105 |
| restaurant_rating | 2.90 | 5.30 | 23 |

### Observations

Order value has the largest number of detected outliers, with 410 observations above its upper fence.

Actual delivery time and delivery distance each have 105 detected outliers.

Restaurant rating has 23 detected outliers under the IQR rule.

These observations were not automatically deleted because statistical outliers may represent valid customer transactions or unusual delivery situations.

## 5. Correlation Analysis

Pearson correlation was calculated between numerical features and the binary `refund_requested` target.

Results are sorted by absolute correlation strength.

| Feature | Correlation with Refund |
|---|---:|
| actual_delivery_min | 0.332252 |
| restaurant_rating | -0.119980 |
| order_hour | 0.078369 |
| items_count | 0.050330 |
| avg_order_value_inr | 0.036616 |
| orders_last_90d | -0.036409 |
| customer_tenure_days | -0.017518 |
| delivery_distance_km | 0.016058 |
| promised_eta_min | 0.014324 |
| customer_age | -0.007210 |
| order_value_inr | 0.003169 |

### Key Findings

1. Actual delivery time has the strongest positive correlation with refund requests (0.332252).
2. Restaurant rating has a negative correlation (-0.119980).
3. Order value has a very weak correlation with refund requests (0.003169).
4. Most numerical features have relatively weak linear relationships with the refund target.

The positive association between actual delivery time and refund requests suggests that delivery duration may be a useful predictor.

Correlation does not establish causation, and these results do not prove that delivery time directly causes refund requests.

## 6. Refund Rate by City Tier

| City Tier | Refund Rate |
|---|---:|
| Metro | 10.05% |
| Tier-2 | 13.10% |

Tier-2 cities have a higher observed refund rate than Metro cities in this dataset.

## 7. Refund Rate by Payment Mode

| Payment Mode | Refund Rate |
|---|---:|
| Card | 10.77% |
| Cash on Delivery | 12.10% |
| UPI | 10.06% |
| Wallet | 11.33% |

Cash on Delivery has the highest observed refund rate among the four payment modes.

UPI has the lowest observed refund rate.

## 8. Refund Rate by Weather

| Weather | Refund Rate |
|---|---:|
| Clear | 9.72% |
| Rain | 14.68% |

Orders associated with rainy weather have a higher observed refund rate than orders associated with clear weather.

This may be useful for further investigation of delivery conditions and refund patterns.

## 9. Overall EDA Findings

The major findings are:

- Order value has an extremely right-skewed distribution.
- Actual delivery time is positively skewed.
- Actual delivery time has the strongest numerical correlation with refund requests.
- Restaurant rating has a weak negative correlation with refund requests.
- Tier-2 cities show a higher refund rate than Metro cities.
- Cash on Delivery has the highest refund rate among payment modes.
- Rainy weather has a higher refund rate than clear weather.
- Outliers are present in all four analyzed numerical features.

These findings will help guide feature selection, customer segmentation, and refund prediction in Part B.

## 10. Limitations

The analysis uses a synthetic dataset generated for this assignment.

The observed correlations and group refund rates describe this dataset only. They should not be interpreted as verified real-world Swiggy business patterns.

Correlation measures linear association and does not establish causation. Further validation using model evaluation and appropriate statistical analysis is required.

**Status:** Exploratory Data Analysis completed successfully.