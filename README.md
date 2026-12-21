# End-to-End Customer Churn Prediction & Retention Insights

An end-to-end machine learning solution that predicts customer churn for a subscription service provider and translates risk probabilities into actionable retention strategies.

## Project Structure
```text
├── data/
│   └── customer_churn_advanced_dataset.csv  # Raw dataset (1,200 rows, 20 columns)
├── 01_data_science_notebook.ipynb           # Full analysis, modeling, SHAP & simulation
├── 02_cleaned_dataset.csv                   # Processed dataset with engineered features
├── 03_model_artifact/
│   └── final_churn_model.joblib             # Saved tuned Pipeline (preprocessor + model)
├── 04_business_report.pdf                   # 5-8 page executive & technical report
├── 05_README.md                             # Project setup and execution guide
├── requirements.txt                         # Python package dependencies
└── .gitignore
```

## Setup & Execution Instructions
1. **Create and activate a virtual environment:**
   ```powershell
   py -m venv venv
   venv\Scripts\activate
   ```
2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Run the notebook:**
   Open `01_data_science_notebook.ipynb` in VS Code or Jupyter, select the `venv` kernel, and click **Run All**.

## Key Methodology & Assumptions
- **Data Audit & Leakage Prevention:** `customer_id` is excluded from modeling. No rows were silently dropped; missing values are handled inside the `ColumnTransformer` (`SimpleImputer` with median/most frequent).
- **Class Imbalance:** The target (`churn`) is imbalanced (~86.3% churn vs ~13.7% non-churn). Accuracy alone is insufficient; models use `class_weight='balanced'` and are evaluated using PR-AUC, ROC-AUC, F1, Precision, Recall, and a tuned operating threshold.
- **Reproducibility:** `RANDOM_STATE = 42` is used across splits, cross-validation, and models.
- **Retention Simulation Assumptions:** Contact cost = $10/customer, Retained customer value = $200, Retention success rate = 30%, Top 20% highest-risk customers targeted.

## Output Descriptions (Deliverables)
- `01_data_science_notebook.ipynb`: Complete executable workflow covering data audit, EDA, feature engineering, modeling, tuning, explainability, and simulation.
- `02_cleaned_dataset.csv`: Feature-engineered dataset (no target leakage).
- `03_model_artifact/final_churn_model.joblib`: Serialized scikit-learn pipeline (`ColumnTransformer` + tuned `HistGradientBoostingClassifier`).
- `04_business_report.pdf`: Professional 5–8 page business report with findings, assumptions, and retention recommendations.
- `05_README.md`: Documentation, assumptions, setup, and execution guide.