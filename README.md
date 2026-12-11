# 🏦 Loan Approval Prediction Using Machine Learning

A Random Forest classification project for predicting loan approval outcomes from applicant information.

## Dataset
The repository includes `train.csv` (labeled records) and `test.csv` (unlabeled records). The target is `Loan_Status` (`Y` = approved, `N` = rejected).

## Technologies
- Python, Pandas
- Seaborn, Matplotlib
- Scikit-learn (Pipeline, ColumnTransformer, SimpleImputer, OneHotEncoder, RandomForestClassifier, cross-validation)
- Joblib

## Leakage-safe workflow
1. Load the labeled training and unlabeled test datasets.
2. Separate raw features and target without fitting preprocessing.
3. Split raw labeled features into training and validation partitions.
4. Fit a Scikit-learn Pipeline on the training partition. Numeric missing values are imputed with the median; categorical missing values are imputed with the most frequent value and encoded with one-hot encoding.
5. Evaluate the fitted pipeline on the untouched validation partition.
6. Run stratified 5-fold cross-validation on the complete pipeline. Each fold fits its own imputers and encoder using only that fold's training rows.
7. Refit a fresh pipeline on all labeled training data, save it, and generate predictions for `test.csv`.
8. Export predictions and create exploratory visualizations.

All learned preprocessing is inside the pipeline. No imputer or encoder is fitted on the full dataset before the validation split or cross-validation. `OneHotEncoder(handle_unknown="ignore")` allows inference to proceed when a previously unseen category appears.

## Run
```bash
pip install -r requirements.txt
python loan_approval_prediction.py
```

The script prints holdout metrics and cross-validation scores, saves the fitted end-to-end pipeline as `loan_approval_model.pkl`, exports `Loan_Status_Predictions.csv`, and saves EDA charts under `images/`.

## Performance reporting
Previously documented validation accuracy (0.7561) and mean cross-validation accuracy (0.7850) were produced by a workflow that fitted preprocessing before the holdout split and cross-validation. Those values are withdrawn and must not be presented as leakage-safe results. Run the corrected script to generate new metrics before reporting model performance.

## License
MIT License.

## Author
Chandrakanth Dahima
