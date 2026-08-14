# Income Classification — Adult Census Income Dataset

A supervised binary classification project predicting whether a person's annual income exceeds $50K, based on the classic **UCI Adult (Census Income)** dataset. The notebook covers full preprocessing, class-imbalance handling, hyperparameter tuning, and comparison of multiple models.

## Dataset
[Adult / Census Income Dataset (UCI)](https://archive.ics.uci.edu/dataset/2/adult) — demographic and employment data used to predict income level (`<=50K` or `>50K`).

## Workflow

1. **Data Loading**
   - Combined `adult.data` and `adult.test` files
   - Parsed column names from `adult.names`

2. **Data Cleaning**
   - Replaced `?` with `NaN` and dropped invalid rows
   - Removed the redundant `education` column (kept `education-num`)
   - Removed duplicates

3. **Encoding**
   - Binary mapping for `sex` and `income`
   - One-Hot Encoding for categorical variables (`workclass`, `marital-status`, `relationship`, `race`)
   - **Target Encoding** for high-cardinality columns (`occupation`, `native-country`)

4. **Outlier Handling**
   - Boxplot inspection of numeric features
   - Quantile-based clipping (winsorizing) to reduce the effect of extreme values

5. **Class Imbalance**
   - Addressed with **SMOTE** oversampling (for the SVM pipeline)

6. **Scaling**
   - `RobustScaler` applied to numerical features

7. **Modeling**
   - **XGBoost Classifier** — tuned with `BayesSearchCV`, optimized for ROC-AUC
   - **SVM** (Linear & RBF kernels) — tuned with `BayesSearchCV`, optimized for F1-score

8. **Evaluation**
   - Classification reports (precision, recall, F1)
   - Confusion matrices
   - ROC curves and ROC-AUC comparison between models

## Tech Stack
- Python, pandas, NumPy
- scikit-learn
- XGBoost
- category_encoders (TargetEncoder)
- scikit-optimize (BayesSearchCV)
- imbalanced-learn (SMOTE)
- seaborn, matplotlib

## How to Run
```bash
pip install pandas numpy scikit-learn xgboost category_encoders scikit-optimize imbalanced-learn seaborn matplotlib
jupyter notebook income_classification.ipynb
```

Download the Adult dataset files (`adult.data`, `adult.test`, `adult.names`) from UCI and update the file paths in the notebook accordingly.
