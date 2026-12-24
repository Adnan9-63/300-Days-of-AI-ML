# CreditWise Loan Approval System

Supervised ML minor project predicting loan approval decisions (`Loan_Approved`) from applicant financial, credit, and demographic records across 9 trained classification models.

## Files
- Notebook: [creditwise_loan_system.ipynb](creditwise_loan_system.ipynb)
- Dataset: [data/loan_approval_data.csv](data/loan_approval_data.csv)

## Dataset Profile
- **Shape:** `1,000` rows x `20` columns.
- **Missing Values:** `50` missing values per column (`1,000` total missing entries across the table).
- **Target (`Loan_Approved`) Class Balance (950 non-null rows before imputation):** `652` Rejected (`68.63%`) vs. `298` Approved (`31.37%`), imputed with mode for missing target entries.
- **Key Features:** `Credit_Score`, `DTI_Ratio`, `Savings`, `Applicant_Income`, `Coapplicant_Income`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`, `Existing_Loans`, `Employment_Status`, `Marital_Status`, `Dependents`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, and `Employer_Category`.

## Preprocessing & Validation Pipeline
1. Dropped `Applicant_ID`.
2. Imputed numerical missing values with **median** and categorical missing values with **mode**.
3. Mapped target labels (`Yes -> 1`, `No -> 0`) and encoded categoricals.
4. Used a stratified 80% train / 20% test split (`stratify=y`, `random_state=42`).
5. Applied `StandardScaler` inside workflows for linear and distance-based models (`LogisticRegression`, `KNN`).

## Verified 9-Model Benchmark Results

| Model | Accuracy | F1 Score | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- |
| **DT GridSearch (Best)** | **`0.900`** | **`0.8507`** | **`0.7703`** | **`0.9500`** |
| DT Pre-Pruned | `0.900` | `0.8507` | `0.7703` | `0.9500` |
| DT Post-Pruned | `0.900` | `0.8507` | `0.7703` | `0.9500` |
| DT Baseline | `0.900` | `0.8438` | `0.7941` | `0.9000` |
| Naive Bayes (`GaussianNB`) | `0.820` | `0.7000` | `0.7000` | `0.7000` |
| Logistic Regression (Baseline) | `0.800` | `0.6825` | `0.6515` | `0.7167` |
| Logistic Regression (L2) | `0.785` | `0.7034` | `0.6000` | `0.8500` |
| Logistic Regression (L1) | `0.785` | `0.7034` | `0.6000` | `0.8500` |
| KNN | `0.735` | `0.5546` | `0.5593` | `0.5500` |

- **5-Fold Cross-Validation (`cross_val_score`, `scoring='f1'`) on `best_dt`:** `[0.9147, 0.9194, 0.9091, 0.9077, 0.9091]` -> **Mean CV F1 = `0.912`** (`std = 0.0044`).
- **Primary Predictors:** Decision Tree feature importance identifies `Credit_Score`, `DTI_Ratio`, and `Savings` as the dominant drivers of approval decisions, while non-linear thresholds give tree models a clear lead over linear classifiers and unscaled KNN.

## How to Run

```bash
jupyter notebook creditwise_loan_system.ipynb
```

## Project Structure

```text
creditwise_loan_system/
├── creditwise_loan_system.ipynb
├── data/
│   └── loan_approval_data.csv
└── README.md
```

## Author
**Md Adnan** | [LinkedIn](https://www.linkedin.com/in/md-adnan96) | [GitHub](https://github.com/Adnan9-63)
