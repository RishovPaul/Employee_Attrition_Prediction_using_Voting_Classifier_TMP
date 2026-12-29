# Employee Attrition Prediction using Voting Classifier

Predict which employees are likely to leave by combining the votes of three machine learning models.

## At a Glance

| Item | Detail |
|---|---|
| Problem | Binary classification: will an employee leave (Yes/No)? |
| Data | 1,470 employees, 35 columns, 16.1% attrition |
| Base models | Random Forest, Gradient Boosting, XGBoost |
| Best ensemble | Soft voting with simple average |
| Accuracy / ROC-AUC | 87.5% / 0.812 |
| Leavers (precision / recall) | 0.89 / 0.29 |

## Workflow

```text
HR data
   |
EDA and statistical tests
   |
Train/test split, encoding, SMOTE
   |
Tune four base models
   |
Stacking and nested stacking
   |
Feature engineering and model comparison
   |
Threshold tuning
   |
Explainability and business impact
   |
Risk scoring and what-if simulator
```

## Dataset

File: `HR_Employee_Attrition.csv`. It has no missing values.

| Group | Example columns |
|---|---|
| Personal | Age, Gender, MaritalStatus, DistanceFromHome |
| Job | JobRole, Department, JobLevel, OverTime, BusinessTravel |
| Pay | MonthlyIncome, PercentSalaryHike, StockOptionLevel |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance |
| Tenure | TotalWorkingYears, YearsAtCompany, YearsWithCurrManager |
| Target | Attrition |

## Data Preparation

- Split into 75% training (1,102) and 25% test (368), stratified by attrition.
- One-hot encode categorical columns, giving 55 features.
- Balance the training set with SMOTE (924 records per class). The test set is left unchanged.

## Voting Strategies

| Strategy | How the decision is made |
|---|---|
| Hard voting | Each model casts one vote and the majority wins |
| Weighted soft voting | Probabilities are averaged with weights 1 (RF), 1 (GB), 3 (XGBoost) |
| Simple soft voting | Probabilities are averaged equally |

Base models are tuned using randomized search with 5-fold cross-validation, scored by ROC-AUC.

## Results

Precision, recall and F1 refer to employees who left (59 in the test set).

| Strategy | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Hard voting | 0.87 | 0.88 | 0.24 | 0.37 | Not computed |
| Weighted soft voting | 0.87 | 0.78 | 0.24 | 0.36 | 0.799 |
| **Simple soft voting** | **0.88** | **0.89** | **0.29** | **0.44** | **0.812** |

## Key Takeaways

- Simple soft voting performs best. Giving XGBoost extra weight did not help.
- When the best model flags an employee, it is usually right.
- It still misses about 7 of every 10 employees who leave.
- Accuracy alone is misleading: predicting that everyone stays would already score 84%.



## Limitations

- Recall for leavers is low at the default 0.50 threshold.
- SMOTE is applied before cross-validation, so tuning scores (about 0.98 ROC-AUC) are overly optimistic. Use the test results.
- Random seeds are not fixed for every model, so results may vary slightly between runs.
- The test set is small, so minor differences between strategies are not conclusive.

## Future Work

- Tune the decision threshold to catch more leavers.
- Apply SMOTE inside each cross-validation fold.
- Add feature importance to explain predictions.
- Compare with a Logistic Regression baseline.
