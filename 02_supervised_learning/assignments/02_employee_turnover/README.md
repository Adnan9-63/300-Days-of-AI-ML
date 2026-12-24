# Employee Turnover Prediction — Logistic Regression & Regularization

Binary classification workflow comparing baseline Logistic Regression against L2 (Ridge) and L1 (Lasso) regularization to predict whether an employee leaves the company (`Employee_Turnover`).

## Files
- Notebook: [employee_turnover.ipynb](employee_turnover.ipynb)
- Dataset: [data/employee_turnover.csv](data/employee_turnover.csv) (`1,350` rows x `16` columns, `0` missing values, pre-scaled features)

## Key Features
`Job_Satisfaction`, `Performance_Rating`, `Years_At_Company`, `Work_Life_Balance`, `Distance_From_Home`, `Monthly_Income`, `Education_Level`, `Age`, `Num_Companies_Worked`, `Employee_Role`, `Annual_Bonus`, `Training_Hours`, `Department`, `Annual_Bonus_Squared`, and `Annual_Bonus_Training_Hours_Interaction`.

## Pipeline
1. **Split:** 80% train (`1,080` rows) / 20% test (`270` rows), `random_state=42`.
2. **Models Compared:**
   - **Baseline:** `LogisticRegression()` (default unpenalized / standard configuration)
   - **L2 Ridge:** `LogisticRegression(penalty='l2', C=1.0)`
   - **L1 Lasso:** `LogisticRegression(penalty='l1', C=0.5, solver='liblinear', random_state=42)`

## Verified Results

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- |
| Baseline | `85.93%` | `85.95%` | `83.20%` | `0.8455` |
| L2 Ridge | `85.93%` | `87.18%` | `81.60%` | `0.8430` |
| **L1 Lasso (`C=0.5`)** | **`87.04%`** | **`88.14%`** | **`83.20%`** | **`0.8560`** |

**Best Model:** L1 Lasso outperforms Baseline and L2 Ridge on Accuracy (`87.04%`), Precision (`88.14%`), and F1 (`0.8560`) while matching Baseline Recall (`83.20%`), reducing false positives without missing additional attrition cases.

## Author
**Md Adnan** | [LinkedIn](https://www.linkedin.com/in/md-adnan96) | [GitHub](https://github.com/Adnan9-63)
