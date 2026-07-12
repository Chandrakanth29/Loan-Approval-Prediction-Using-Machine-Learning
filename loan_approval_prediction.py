# -*- coding: utf-8 -*-
"""
Loan Approval Prediction Using Machine Learning
================================================

End-to-end project that predicts whether a loan application will be
approved or rejected, using a Random Forest Classifier trained on
historical applicant data.

Workflow:
    1. Load train/test data
    2. Handle missing values
    3. Encode categorical variables
    4. Split features/target
    5. Train/validation split
    6. Train Random Forest model
    7. Evaluate on validation set
    8. Run 5-fold cross validation for a more reliable accuracy estimate
    9. Save the trained model to disk
    10. Predict on test set and export results
    11. Plot and save feature importance
    12. Run and save exploratory data analysis (EDA) visualizations

Run with:
    python loan_approval_prediction.py
"""

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

IMAGES_DIR = "images"


# ---------------------------------------------------------------------------
# Step 1: Load data
# ---------------------------------------------------------------------------
def load_data(train_path="train.csv", test_path="test.csv"):
    """
    Load the training and test datasets from CSV files.

    Uses relative paths by default, so this works on any machine as long
    as train.csv and test.csv sit in the same folder as this script
    (or you pass in different paths).
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df


# ---------------------------------------------------------------------------
# Step 2: Handle missing values
# ---------------------------------------------------------------------------
def fill_missing_values(df):
    """
    Fill missing values so the model can train on clean data.

    Categorical columns are filled with the most frequent value (mode).
    Numeric columns are filled with the median, which is less sensitive
    to outliers than the mean.

    This same function is used for both train_df and test_df, so the
    logic can't accidentally drift between the two.
    """
    df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
    df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
    df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
    df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())
    df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mode()[0])
    df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])
    return df


# ---------------------------------------------------------------------------
# Step 3: Encode categorical variables
# ---------------------------------------------------------------------------
def encode_features(train_df, test_df):
    """
    Convert text/categorical columns into numbers, since machine learning
    models require numeric input.

    - '3+' in Dependents is treated as the number 3.
    - Gender, Married, Education, Self_Employed, and Property_Area are
      label-encoded (fit on train, applied to test, so both use the
      same encoding).
    - The target column Loan_Status is mapped to 1 (approved) / 0 (rejected).
    """
    # Replace '3+' with 3 and convert Dependents to an integer column
    train_df['Dependents'] = train_df['Dependents'].replace('3+', 3)
    test_df['Dependents'] = test_df['Dependents'].replace('3+', 3)
    train_df['Dependents'] = train_df['Dependents'].astype(int)
    test_df['Dependents'] = test_df['Dependents'].astype(int)

    # Label encode categorical columns
    cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
    le = LabelEncoder()
    for col in cols:
        train_df[col] = le.fit_transform(train_df[col])
        test_df[col] = le.transform(test_df[col])

    # Encode target variable: Y -> 1, N -> 0
    train_df['Loan_Status'] = train_df['Loan_Status'].map({'Y': 1, 'N': 0})

    return train_df, test_df


# ---------------------------------------------------------------------------
# Step 4: Feature/target split
# ---------------------------------------------------------------------------
def split_features_target(train_df):
    """Separate the input features (X) from the target column (y)."""
    X = train_df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = train_df['Loan_Status']
    return X, y


# ---------------------------------------------------------------------------
# Step 6: Train the model
# ---------------------------------------------------------------------------
def train_model(X_train, y_train, random_state=42):
    """
    Train a Random Forest Classifier.

    random_state=42 makes training reproducible -- running this script
    twice on the same data will always produce the same model and the
    same accuracy score.
    """
    model = RandomForestClassifier(random_state=random_state)
    model.fit(X_train, y_train)
    return model


# ---------------------------------------------------------------------------
# Step 7: Evaluate the model on the held-out validation split
# ---------------------------------------------------------------------------
def evaluate_model(model, X_valid, y_valid):
    """Print accuracy, confusion matrix, and classification report."""
    y_pred = model.predict(X_valid)
    print("Accuracy:", accuracy_score(y_valid, y_pred))
    print(confusion_matrix(y_valid, y_pred))
    print(classification_report(y_valid, y_pred))
    return y_pred


# ---------------------------------------------------------------------------
# Step 8: 5-Fold Cross Validation
# ---------------------------------------------------------------------------
def cross_validate_model(X, y, random_state=42, cv=5):
    """
    Run K-Fold Cross Validation on the full training data and print the
    accuracy for each fold plus the mean accuracy across folds.

    This gives a more reliable estimate of model performance than a
    single train/validation split, since it evaluates the model on
    several different slices of the data instead of just one.

    A fresh RandomForestClassifier (same settings as train_model) is
    used here -- cross_val_score fits and evaluates it separately on
    each fold internally, so this does not affect the model trained
    and saved earlier in the pipeline.
    """
    cv_model = RandomForestClassifier(random_state=random_state)
    scores = cross_val_score(cv_model, X, y, cv=cv, scoring='accuracy')
    print(f"Cross-validation accuracy scores ({cv}-fold): {scores}")
    print(f"Mean cross-validation accuracy: {scores.mean():.4f}")
    return scores


# ---------------------------------------------------------------------------
# Step 9: Save the trained model to disk
# ---------------------------------------------------------------------------
def save_model(model, output_path="loan_approval_model.pkl"):
    """
    Save the trained model to disk using joblib, so it can be reloaded
    later for predictions without retraining from scratch.
    """
    joblib.dump(model, output_path)
    print(f"Model saved to {output_path}")


# ---------------------------------------------------------------------------
# Step 10: Predict on test data and export results
# ---------------------------------------------------------------------------
def predict_and_export(model, test_df, output_path="Loan_Status_Predictions.csv"):
    """
    Predict loan approval status on the test set and save the results
    to a CSV file in the same 'Y'/'N' format as the original data.
    """
    X_test_final = test_df.drop('Loan_ID', axis=1)
    test_pred = model.predict(X_test_final)
    test_pred = ['Y' if val == 1 else 'N' for val in test_pred]

    submission = pd.DataFrame({
        'Loan_ID': test_df['Loan_ID'],
        'Loan_Status': test_pred
    })
    submission.to_csv(output_path, index=False)
    return submission


# ---------------------------------------------------------------------------
# Step 11: Feature importance plot
# ---------------------------------------------------------------------------
def plot_feature_importance(model, feature_names):
    """
    Plot a horizontal bar chart showing how important each feature was
    to the trained model's predictions, and save it to images/.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)

    feat_importance = pd.Series(model.feature_importances_, index=feature_names)
    feat_importance.sort_values().plot(kind='barh', title='Feature Importance')
    plt.savefig(os.path.join(IMAGES_DIR, "feature_importance.png"), bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Step 12: Exploratory data analysis (EDA) visualizations
# ---------------------------------------------------------------------------
def run_eda_visualizations(train_df):
    """
    Generate the full set of exploratory charts used to understand
    the dataset and the factors influencing loan approval. Every chart
    is saved as a PNG into images/ before it is displayed.
    """
    os.makedirs(IMAGES_DIR, exist_ok=True)

    # 1. Loan Status Count (target balance)
    sns.countplot(x='Loan_Status', data=train_df)
    plt.title('Loan Status Distribution')
    plt.xticks([0, 1], ['Rejected (N)', 'Approved (Y)'])
    plt.ylabel('Count')
    plt.savefig(os.path.join(IMAGES_DIR, "loan_status_distribution.png"), bbox_inches='tight')
    plt.show()

    # 2. Gender vs Loan Approval
    sns.countplot(x='Gender', hue='Loan_Status', data=train_df)
    plt.title('Loan Approval Status by Gender')
    plt.xticks([0, 1], ['Female', 'Male'])
    plt.ylabel('Count')
    plt.savefig(os.path.join(IMAGES_DIR, "gender_vs_loan_approval.png"), bbox_inches='tight')
    plt.show()

    # 3. Education vs Loan Approval
    sns.countplot(x='Education', hue='Loan_Status', data=train_df)
    plt.title('Loan Approval Status by Education')
    plt.xticks([0, 1], ['Graduate', 'Not Graduate'])
    plt.ylabel('Count')
    plt.savefig(os.path.join(IMAGES_DIR, "education_vs_loan_approval.png"), bbox_inches='tight')
    plt.show()

    # 4. Property Area vs Loan Approval
    sns.countplot(x='Property_Area', hue='Loan_Status', data=train_df)
    plt.title('Loan Approval by Property Area')
    plt.xticks([0, 1, 2], ['Rural', 'Semiurban', 'Urban'])
    plt.ylabel('Count')
    plt.savefig(os.path.join(IMAGES_DIR, "property_area_vs_loan_approval.png"), bbox_inches='tight')
    plt.show()

    # 5. Applicant Income vs Loan Status
    sns.boxplot(x='Loan_Status', y='ApplicantIncome', data=train_df)
    plt.title('Applicant Income by Loan Status')
    plt.xticks([0, 1], ['Rejected', 'Approved'])
    plt.savefig(os.path.join(IMAGES_DIR, "applicant_income_vs_loan_status.png"), bbox_inches='tight')
    plt.show()

    # 6. Correlation Heatmap
    plt.figure(figsize=(10, 6))
    corr_matrix = train_df.drop('Loan_ID', axis=1).corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Correlation Matrix')
    plt.savefig(os.path.join(IMAGES_DIR, "correlation_heatmap.png"), bbox_inches='tight')
    plt.show()

    # 7. Pair Plot
    pair_grid = sns.pairplot(
        train_df[['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                  'Loan_Amount_Term', 'Credit_History', 'Loan_Status']],
        hue='Loan_Status'
    )
    pair_grid.savefig(os.path.join(IMAGES_DIR, "pair_plot.png"), bbox_inches='tight')
    plt.show()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    """Run the full loan approval prediction pipeline, start to finish."""

    # Step 1: Load data
    train_df, test_df = load_data("train.csv", "test.csv")
    print(train_df.head())
    print(train_df.shape)
    print(train_df.info())
    print("Missing values in train_df:\n", train_df.isnull().sum())
    print("Missing values in test_df:\n", test_df.isnull().sum())

    # Step 2: Handle missing values
    train_df = fill_missing_values(train_df)
    test_df = fill_missing_values(test_df)

    # Step 3: Encode categorical variables
    train_df, test_df = encode_features(train_df, test_df)

    # Step 4: Feature/target split
    X, y = split_features_target(train_df)

    # Step 5: Train/validation split
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Step 6: Train the model
    model = train_model(X_train, y_train, random_state=42)

    # Step 7: Evaluate on the held-out validation split
    evaluate_model(model, X_valid, y_valid)

    # Step 8: 5-fold cross validation on the full training data
    cross_validate_model(X, y, random_state=42, cv=5)

    # Step 9: Save the trained model to disk
    save_model(model, "loan_approval_model.pkl")

    # Step 10: Predict on the final test set and export results
    submission = predict_and_export(model, test_df)
    print(submission.head())

    # Step 11: Feature importance plot (saved to images/)
    plot_feature_importance(model, X.columns)

    # Step 12: EDA visualizations (saved to images/)
    run_eda_visualizations(train_df)


if __name__ == "__main__":
    main()