# 🏦 Loan Approval Prediction Using Machine Learning

An end-to-end machine learning project that predicts whether a loan application will be approved or rejected, using a Random Forest Classifier trained on historical applicant data.

## 📌 Project Overview

Financial institutions need a reliable way to assess loan applications quickly and consistently. This project builds a supervised classification model that learns from historical loan data — applicant demographics, income, credit history, and property details — to predict loan approval outcomes on new applications.

The project covers the full pipeline: data cleaning, exploratory data analysis, feature encoding, model training, evaluation with cross-validation, and prediction export.

## 📊 Dataset

`train.csv` and `test.csv` contain historical loan application records with the following fields:

- **Applicant details:** Gender, Married, Dependents, Education, Self_Employed
- **Financials:** ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term
- **Credit & property:** Credit_History, Property_Area
- **Target (train only):** Loan_Status (Y = Approved, N = Rejected)

## 🛠️ Technologies Used

- **Python 3**
- **Pandas** — data manipulation
- **Seaborn / Matplotlib** — visualization
- **Scikit-learn** — preprocessing, model training, evaluation, cross-validation
- **Joblib** — model persistence

## 📈 Workflow

1. Load training and test datasets
2. Handle missing values (mode for categorical columns, median for numeric columns)
3. Encode categorical variables (label encoding + target mapping)
4. Split features (X) and target (y)
5. Train/validation split (80/20)
6. Train a Random Forest Classifier (`random_state=42` for reproducibility)
7. Evaluate on the held-out validation split
8. Run 5-fold cross-validation for a more reliable accuracy estimate
9. Save the trained model to disk
10. Predict on the test set and export results to CSV
11. Plot and save feature importance
12. Generate and save exploratory data analysis (EDA) visualizations

## 📁 Folder Structure

```
Loan-Approval-Prediction-Using-Machine-Learning/
├── images/
│   ├── loan_status_distribution.png
│   ├── gender_vs_loan_approval.png
│   ├── education_vs_loan_approval.png
│   ├── property_area_vs_loan_approval.png
│   ├── applicant_income_vs_loan_status.png
│   ├── correlation_heatmap.png
│   ├── pair_plot.png
│   └── feature_importance.png
├── train.csv
├── test.csv
├── loan_approval_prediction.py
├── requirements.txt
├── .gitignore
└── README.md
```

Note: running the script also generates `loan_approval_model.pkl` and `Loan_Status_Predictions.csv` locally. Both are excluded from version control via `.gitignore` since they're regenerable outputs, not source files.

## 📊 Visualizations

### Loan Status Distribution
![Loan Status Distribution](images/loan_status_distribution.png)
*Class balance between approved and rejected loan applications in the training data.*

### Loan Approval by Gender
![Gender vs Loan Approval](images/gender_vs_loan_approval.png)
*Approval outcomes compared between male and female applicants.*

### Loan Approval by Education
![Education vs Loan Approval](images/education_vs_loan_approval.png)
*Approval outcomes compared between graduate and non-graduate applicants.*

### Loan Approval by Property Area
![Property Area vs Loan Approval](images/property_area_vs_loan_approval.png)
*Approval rates across rural, semi-urban, and urban property areas.*

### Applicant Income by Loan Status
![Applicant Income vs Loan Status](images/applicant_income_vs_loan_status.png)
*Income distribution for approved vs. rejected applications.*

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)
*Pairwise correlation between numeric features in the dataset.*

### Pair Plot
![Pair Plot](images/pair_plot.png)
*Pairwise relationships between key numeric features, colored by loan status.*

### Feature Importance
![Feature Importance](images/feature_importance.png)
*Relative contribution of each feature to the trained Random Forest model's predictions.*

## ✅ Model Performance

| Metric | Score |
|---|---|
| Validation Accuracy (80/20 split) | 0.7561 |
| Mean 5-Fold Cross-Validation Accuracy | 0.7850 |

Both numbers come from a Random Forest Classifier with default hyperparameters and `random_state=42`. The 5-fold CV score is the more reliable estimate of the two, since it's averaged across five different train/test splits rather than a single one.

## 🚀 How to Run

```bash
pip install -r requirements.txt
python loan_approval_prediction.py
```

This will:
- Print data exploration and missing-value summaries to the console
- Print validation accuracy, confusion matrix, and classification report
- Print 5-fold cross-validation scores and mean accuracy
- Save the trained model as `loan_approval_model.pkl`
- Save predictions on the test set to `Loan_Status_Predictions.csv`
- Save all visualizations as PNGs in `images/`

## 🔧 Future Improvements

- Replace label encoding with one-hot encoding for nominal categorical features (Gender, Married, Education, Self_Employed, Property_Area), since label encoding currently implies an unintended ordinal relationship between categories
- Add hyperparameter tuning (GridSearchCV or RandomizedSearchCV) instead of default Random Forest parameters
- Handle unseen categorical values gracefully at inference time, since the current label encoding will raise an error if a new category appears in future data
- Report additional metrics (F1-score, recall) alongside accuracy, given the class imbalance visible in the Loan Status distribution chart
- Remove the unused NumPy import from the script, or put it to actual use

## 📄 License

This project is licensed under the MIT License. Add a `LICENSE` file to the repository root to make this official.

## 🧑‍💻 Author

**Chandrakanth Dahima**
Data Analyst | Hyderabad, India
[chandrakanthdahima@gmail.com](mailto:chandrakanthdahima@gmail.com)