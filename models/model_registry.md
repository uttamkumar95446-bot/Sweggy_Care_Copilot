# Model Registry

## model_v1.pkl

- Model: XGBoost Classifier
- Role: Champion refund-risk model
- Selection: Highest tuned 5-fold CV F1
- CV F1: 0.3506
- Test F1: 0.3347
- Test ROC-AUC: 0.7546
- Test Precision: 0.2562
- Test Recall: 0.4824
- Decision Threshold: 0.5
- Test Cost: Rs. 7065

## model_v2.pkl

- Model: Random Forest Classifier
- Role: Alternative comparison model
- CV F1: 0.2455
- Test F1: 0.3137
- Test ROC-AUC: 0.7718
- Test Precision: 0.9412
- Test Recall: 0.1882
- OOB Score: 0.9034

## Decision

XGBoost is selected as the champion because it achieved
the highest tuned cross-validation F1 score.

The threshold of 0.5 minimizes estimated cost among
the four thresholds evaluated using training
out-of-fold predictions.