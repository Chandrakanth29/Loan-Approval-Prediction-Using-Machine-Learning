# -*- coding: utf-8 -*-
"""
Loan Approval Prediction Using Machine Learning

Leakage-safe Random Forest workflow:
- Split raw training features before fitting any preprocessing.
- Imputation and one-hot encoding live inside a Pipeline.
- Cross-validation evaluates the complete pipeline independently per fold.
- The final pipeline is refitted on all labeled training data for test predictions.
"""

import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

IMAGES_DIR = "images"
RANDOM_STATE = 42


def load_data(train_path="train.csv", test_path="test.csv"):
    """Load labeled training data and unlabeled test data."""
    return pd.read_csv(train_path), pd.read_csv(test_path)


def prepare_features(train_df, test_df):
    """Separate identifiers, target, and raw features without fitting transforms."""
    train_df = train_df.copy()
    test_df = test_df.copy()

    y = train_df["Loan_Status"].map({"Y": 1, "N": 0})
    if y.isna().any():
        raise ValueError("Loan_Status contains missing or unexpected target values.")

    train_ids = train_df["Loan_ID"].copy() if "Loan_ID" in train_df else None
    test_ids = test_df["Loan_ID"].copy() if "Loan_ID" in test_df else None

    X = train_df.drop(columns=["Loan_ID", "Loan_Status"], errors="ignore")
    X_test = test_df.drop(columns=["Loan_ID"], errors="ignore")

    # The source dataset represents Dependents as values such as '0', '1', '2', '3+'.
    # Convert it to numeric; invalid/missing values are imputed inside the pipeline.
    for frame in (X, X_test):
        if "Dependents" in frame.columns:
            frame["Dependents"] = frame["Dependents"].replace("3+", "3")
            frame["Dependents"] = pd.to_numeric(frame["Dependents"], errors="coerce")

    # Align inference columns to the training schema. Missing columns become NaN
    # and are handled by the fitted imputers; unexpected columns are excluded.
    X_test = X_test.reindex(columns=X.columns)
    return X, y.astype(int), X_test, train_ids, test_ids


def build_pipeline(X):
    """Build preprocessing + classifier; all learned transforms are fold-local."""
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ])
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
    ])


def evaluate_model(model, X_valid, y_valid):
    """Print holdout metrics for a model fitted only on the training split."""
    predictions = model.predict(X_valid)
    print("Validation accuracy:", accuracy_score(y_valid, predictions))
    print("Confusion matrix:\n", confusion_matrix(y_valid, predictions))
    print("Classification report:\n", classification_report(y_valid, predictions, zero_division=0))
    return predictions


def cross_validate_model(pipeline, X, y, cv=5):
    """Cross-validate the complete pipeline; preprocessing is refitted per fold."""
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(pipeline, X, y, cv=splitter, scoring="accuracy")
    print(f"{cv}-fold CV accuracy scores:", scores)
    print(f"Mean {cv}-fold CV accuracy: {scores.mean():.4f} (std: {scores.std():.4f})")
    return scores


def save_model(model, output_path="loan_approval_model.pkl"):
    """Persist the fitted end-to-end preprocessing/model pipeline."""
    joblib.dump(model, output_path)
    print(f"Model saved to {output_path}")


def predict_and_export(model, X_test, test_ids, output_path="Loan_Status_Predictions.csv"):
    """Predict test labels and export them with original identifiers when available."""
    predictions = model.predict(X_test)
    labels = ["Y" if value == 1 else "N" for value in predictions]
    output = pd.DataFrame({"Loan_Status": labels})
    if test_ids is not None:
        output.insert(0, "Loan_ID", test_ids.reset_index(drop=True))
    output.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return output


def run_eda_visualizations(train_df):
    """Create descriptive plots from raw training data; no model transforms are fitted."""
    os.makedirs(IMAGES_DIR, exist_ok=True)
    plot_df = train_df.copy()

    plt.figure(figsize=(6, 4))
    sns.countplot(x="Loan_Status", data=plot_df)
    plt.title("Loan Status Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES_DIR, "loan_status_distribution.png"), bbox_inches="tight")
    plt.show()

    for column, filename, title in [
        ("Gender", "gender_vs_loan_approval.png", "Loan Approval Status by Gender"),
        ("Education", "education_vs_loan_approval.png", "Loan Approval Status by Education"),
        ("Property_Area", "property_area_vs_loan_approval.png", "Loan Approval by Property Area"),
    ]:
        if column in plot_df.columns:
            plt.figure(figsize=(7, 4))
            sns.countplot(x=column, hue="Loan_Status", data=plot_df)
            plt.title(title)
            plt.tight_layout()
            plt.savefig(os.path.join(IMAGES_DIR, filename), bbox_inches="tight")
            plt.show()

    if {"ApplicantIncome", "Loan_Status"}.issubset(plot_df.columns):
        plt.figure(figsize=(7, 4))
        sns.boxplot(x="Loan_Status", y="ApplicantIncome", data=plot_df)
        plt.title("Applicant Income by Loan Status")
        plt.tight_layout()
        plt.savefig(os.path.join(IMAGES_DIR, "applicant_income_vs_loan_status.png"), bbox_inches="tight")
        plt.show()


def main():
    train_df, test_df = load_data()
    print("Training shape:", train_df.shape)
    print("Test shape:", test_df.shape)
    print("Training missing values:\n", train_df.isnull().sum())
    print("Test missing values:\n", test_df.isnull().sum())

    X, y, X_test, train_ids, test_ids = prepare_features(train_df, test_df)

    # Holdout split occurs before any imputer or encoder is fitted.
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    evaluation_pipeline = build_pipeline(X_train)
    evaluation_pipeline.fit(X_train, y_train)
    evaluate_model(evaluation_pipeline, X_valid, y_valid)

    # Each CV fold clones and fits the entire pipeline on that fold's training rows.
    cross_validate_model(build_pipeline(X), X, y, cv=5)

    # Refit the final pipeline on all labeled data before producing test predictions.
    final_model = build_pipeline(X)
    final_model.fit(X, y)
    save_model(final_model)
    predictions = predict_and_export(final_model, X_test, test_ids)
    print(predictions.head())

    run_eda_visualizations(train_df)


if __name__ == "__main__":
    main()
