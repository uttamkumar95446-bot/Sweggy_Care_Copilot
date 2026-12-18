
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    cross_val_predict,
    train_test_split
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "orders_features.csv"
)

MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
N_SPLITS = 5

FALSE_POSITIVE_COST = 15
FALSE_NEGATIVE_COST = 120

THRESHOLDS = [0.2, 0.3, 0.4, 0.5]


# ============================================================
# 2. LOAD DATASET
# ============================================================

def load_dataset():
    """Load prepared features and separate the target variable."""

    df = pd.read_csv(DATA_PATH)

    target = "refund_requested"

    excluded_columns = [
        "order_id",
        "customer_id",
        "order_date",
        target
    ]

    X = df.drop(columns=excluded_columns)
    y = df[target]

    return X, y


# ============================================================
# 3. BUILD PREPROCESSING PIPELINE
# ============================================================

def build_preprocessor(X):
    """Create preprocessing steps for numeric and categorical data."""

    categorical_columns = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    numeric_columns = X.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


# ============================================================
# 4. BUILD BASELINE MODELS
# ============================================================

def build_models(y_train):
    """Create Logistic Regression, Random Forest and XGBoost."""

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    models = {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        )
    }

    return models


# ============================================================
# 5. BASELINE MODEL EVALUATION
# ============================================================

def evaluate_models(X_train, y_train):
    """Compare baseline models using stratified five-fold CV."""

    preprocessor = build_preprocessor(X_train)
    models = build_models(y_train)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []

    for name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        results.append({
            "model": name,
            "precision": scores["test_precision"].mean(),
            "recall": scores["test_recall"].mean(),
            "f1": scores["test_f1"].mean(),
            "roc_auc": scores["test_roc_auc"].mean()
        })

        print(f"\n{name}")

        for metric in scoring:
            print(
                f"{metric}: "
                f"{scores[f'test_{metric}'].mean():.4f}"
            )

    return pd.DataFrame(results)


# ============================================================
# 6. HYPERPARAMETER TUNING
# ============================================================

def tune_models(X_train, y_train):
    """Tune Random Forest and XGBoost using cross-validation."""

    preprocessor = build_preprocessor(X_train)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    # --------------------------------------------------------
    # RANDOM FOREST: GRID SEARCH
    # --------------------------------------------------------

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),

        ("classifier", RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=1,
            oob_score=True
        ))
    ])

    rf_parameters = {
        "classifier__n_estimators": [200, 300, 500],
        "classifier__max_depth": [6, 8, 12],
        "classifier__min_samples_leaf": [2, 4, 6]
    }

    rf_search = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_parameters,
        scoring="f1",
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    # --------------------------------------------------------
    # XGBOOST: RANDOMIZED SEARCH
    # --------------------------------------------------------

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),

        ("classifier", XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            n_jobs=1
        ))
    ])

    xgb_parameters = {
        "classifier__n_estimators": [100, 200, 300, 400],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__reg_lambda": [1, 2, 5, 10]
    }

    xgb_search = RandomizedSearchCV(
        estimator=xgb_pipeline,
        param_distributions=xgb_parameters,
        n_iter=12,
        scoring="f1",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    # --------------------------------------------------------
    # FIT RANDOM FOREST
    # --------------------------------------------------------

    print("\n=== RANDOM FOREST GRID SEARCH ===")

    rf_search.fit(X_train, y_train)

    print("Grid combinations:", 27)
    print("Grid CV fits:", 135)
    print("Best RF CV F1:", rf_search.best_score_)
    print("Best RF parameters:", rf_search.best_params_)

    # --------------------------------------------------------
    # FIT XGBOOST
    # --------------------------------------------------------

    print("\n=== XGBOOST RANDOMIZED SEARCH ===")

    xgb_search.fit(X_train, y_train)

    print("Randomized configurations:", 12)
    print("Randomized CV fits:", 60)
    print("Best XGBoost CV F1:", xgb_search.best_score_)
    print("Best XGBoost parameters:", xgb_search.best_params_)

    best_models = {
        "Random Forest": rf_search.best_estimator_,
        "XGBoost": xgb_search.best_estimator_
    }

    return best_models, rf_search, xgb_search


# ============================================================
# 7. EVALUATE MODELS ON TEST DATA
# ============================================================

def evaluate_on_test(name, model, X_test, y_test):
    """Evaluate a fitted model using the untouched test dataset."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {name}: TEST RESULTS ===")

    print(
        "Precision:",
        round(precision_score(
            y_test, predictions, zero_division=0
        ), 4)
    )

    print(
        "Recall:",
        round(recall_score(
            y_test, predictions, zero_division=0
        ), 4)
    )

    print(
        "F1:",
        round(f1_score(
            y_test, predictions, zero_division=0
        ), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_test, probabilities), 4)
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))


# ============================================================
# 8. COST-BASED THRESHOLD SELECTION
# ============================================================

def select_cost_threshold(model, X_train, y_train):
    """Select a threshold using out-of-fold training probabilities."""

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            predictions,
            labels=[0, 1]
        ).ravel()

        total_cost = (
            fp * FALSE_POSITIVE_COST
            + fn * FALSE_NEGATIVE_COST
        )

        results.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "total_cost_inr": total_cost
        })

    results_df = pd.DataFrame(results)

    best_row = results_df.loc[
        results_df["total_cost_inr"].idxmin()
    ]

    best_threshold = float(best_row["threshold"])

    print("\n=== COST-BASED THRESHOLD COMPARISON ===")
    print(results_df.to_string(index=False))

    print("\nSelected threshold:", best_threshold)

    print(
        "Minimum training OOF cost: Rs.",
        best_row["total_cost_inr"]
    )

    return best_threshold, results_df


# ============================================================
# 9. FINAL CHAMPION EVALUATION
# ============================================================

def evaluate_with_threshold(model, X_test, y_test, threshold):
    """Evaluate the champion using the selected threshold."""

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fp * FALSE_POSITIVE_COST
        + fn * FALSE_NEGATIVE_COST
    )

    print("\n=== FINAL CHAMPION TEST RESULTS ===")

    print("Threshold:", threshold)

    print(
        "Precision:",
        precision_score(y_test, predictions, zero_division=0)
    )

    print(
        "Recall:",
        recall_score(y_test, predictions, zero_division=0)
    )

    print(
        "F1:",
        f1_score(y_test, predictions, zero_division=0)
    )

    print(
        "ROC-AUC:",
        roc_auc_score(y_test, probabilities)
    )

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nFalse positives:", fp)
    print("False negatives:", fn)

    print("Total test cost: Rs.", total_cost)

    return total_cost


# ============================================================
# 10. SAVE TRAINED MODELS
# ============================================================

def save_models(best_models, threshold):
    """Save trained models and the selected decision threshold."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # XGBoost champion model
    joblib.dump(
        best_models["XGBoost"],
        MODELS_DIR / "model_v1.pkl"
    )

    # Random Forest alternative model
    joblib.dump(
        best_models["Random Forest"],
        MODELS_DIR / "model_v2.pkl"
    )

    # Selected refund-risk threshold
    joblib.dump(
        threshold,
        MODELS_DIR / "refund_threshold.pkl"
    )

    print("\n=== MODEL SAVING COMPLETE ===")

    print("Champion: models/model_v1.pkl (XGBoost)")
    print("Alternative: models/model_v2.pkl (Random Forest)")
    print("Threshold: models/refund_threshold.pkl")


# ============================================================
# 11. MAIN EXECUTION
# ============================================================

def main():

    # Load dataset
    X, y = load_dataset()

    print("Dataset shape:", X.shape)

    # Split training and testing data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # --------------------------------------------------------
    # BASELINE MODEL COMPARISON
    # --------------------------------------------------------

    print("\n=== BASELINE MODEL COMPARISON ===")

    baseline_results = evaluate_models(
        X_train,
        y_train
    )

    print("\nBaseline results:")
    print(baseline_results.to_string(index=False))

    # --------------------------------------------------------
    # HYPERPARAMETER TUNING
    # --------------------------------------------------------

    best_models, rf_search, xgb_search = tune_models(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    for name, model in best_models.items():

        evaluate_on_test(
            name,
            model,
            X_test,
            y_test
        )

    # Random Forest OOB score
    rf = best_models["Random Forest"]

    print("\nRandom Forest OOB Score:")
    print(rf.named_steps["classifier"].oob_score_)

    # --------------------------------------------------------
    # CHAMPION MODEL SELECTION
    # --------------------------------------------------------

    champion = best_models["XGBoost"]

    print("\n=== CHAMPION MODEL ===")
    print("Selected model: XGBoost")
    print("Reason: Highest tuned cross-validation F1 score.")
    print("CV F1:", xgb_search.best_score_)

    # --------------------------------------------------------
    # THRESHOLD SELECTION
    # --------------------------------------------------------

    threshold, cost_results = select_cost_threshold(
        champion,
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # FINAL EVALUATION
    # --------------------------------------------------------

    evaluate_with_threshold(
        champion,
        X_test,
        y_test,
        threshold
    )

    # --------------------------------------------------------
    # SAVE MODELS
    # --------------------------------------------------------

    save_models(
        best_models,
        threshold
    )


if __name__ == "__main__":
    main()


    