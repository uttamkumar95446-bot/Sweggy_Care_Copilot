
from pathlib import Path
from scipy.stats import randint, uniform
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "orders_features.csv"


def load_dataset():
    """Load the prepared order features."""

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


def build_preprocessor(X):
    """Create preprocessing steps for numeric and categorical features."""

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


def build_models():
    """Create the three classification models."""

    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            scale_pos_weight=3573 / 427,
            eval_metric="logloss",
            random_state=42,
            n_jobs=1
        )
    }


def evaluate_models(X_train, y_train):
    """Compare models using stratified five-fold cross-validation."""

    preprocessor = build_preprocessor(X_train)
    models = build_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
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


def tune_models(X_train, y_train):

    preprocessor = build_preprocessor(X_train)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())

    scale_pos_weight = negative_count / positive_count

    # Random Forest: GridSearchCV
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            random_state=42,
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

    # XGBoost: RandomizedSearchCV
    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", XGBClassifier(
            random_state=42,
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
        random_state=42,
        n_jobs=-1,
        refit=True,
        verbose=1
    )

    print("\n=== RANDOM FOREST GRID SEARCH ===")

    rf_search.fit(X_train, y_train)

    print("Grid combinations:", 27)
    print("Grid CV fits:", 135)
    print("Best RF CV F1:", rf_search.best_score_)
    print("Best RF parameters:", rf_search.best_params_)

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

def evaluate_on_test(name, model, X_test, y_test):
    """
    Evaluate a fitted model on the untouched test set.
    """

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print(f"\n=== {name}: TEST RESULTS ===")

    print("Precision:", round(
        precision_score(y_test, predictions, zero_division=0), 4
    ))

    print("Recall:", round(
        recall_score(y_test, predictions, zero_division=0), 4
    ))

    print("F1:", round(
        f1_score(y_test, predictions, zero_division=0), 4
    ))

    print("ROC-AUC:", round(
        roc_auc_score(y_test, probabilities), 4
    ))

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

def main():

    X, y = load_dataset()

    print("Dataset shape:", X.shape)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Tune Random Forest and XGBoost.
    best_models, rf_search, xgb_search = tune_models(
    X_train,
    y_train
    )

    # Evaluate tuned models on the untouched test set.
    for name, model in best_models.items():
        evaluate_on_test(name, model, X_test, y_test)

    rf = best_models["Random Forest"]
    print("\nRandom Forest OOB Score:")
    print(rf.named_steps["classifier"].oob_score_)

if __name__ == "__main__":
    main()

