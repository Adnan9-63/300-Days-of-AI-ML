# Supervised Learning (`02_supervised_learning`)

Classical regression and classification workflows implemented with `scikit-learn`, `pandas`, `numpy`, `matplotlib`, and `seaborn`.

## Assignments & Projects

| Track | Folder | Task & Best Model | Dataset | Verified Result |
| :--- | :--- | :--- | :--- | :--- |
| Assignment 1 | [assignments/01_house_price/](assignments/01_house_price/README.md) | House sale price prediction — Linear Regression ([house_price_prediction.ipynb](assignments/01_house_price/house_price_prediction.ipynb)) | [data/house_price_prediction.csv](assignments/01_house_price/data/house_price_prediction.csv) (`2,919` rows) | `R^2` `0.374`, MAE `$30,830`, RMSE `$41,139`, MAPE `18.74%` |
| Assignment 2 | [assignments/02_employee_turnover/](assignments/02_employee_turnover/README.md) | Employee attrition prediction — Baseline vs. Ridge vs. L1 Lasso Logistic Regression ([employee_turnover.ipynb](assignments/02_employee_turnover/employee_turnover.ipynb)) | [data/employee_turnover.csv](assignments/02_employee_turnover/data/employee_turnover.csv) (`1,350` rows) | L1 Lasso: `87.04%` Acc, `88.14%` Precision, `83.20%` Recall, `0.8560` F1 |
| Assignment 3 | [assignments/03_iris_classification/](assignments/03_iris_classification/README.md) | Multi-class species classification — KNN (`GridSearchCV` + `Pipeline`), Logistic Regression, GaussianNB ([iris_classification.ipynb](assignments/03_iris_classification/iris_classification.ipynb)) | [data/iris.csv](assignments/03_iris_classification/data/iris.csv) (`150` rows; 50% train split, 100% eval) | Logistic Regression: `96.00%` Acc; Pipeline KNN (`k=3`) & Naive Bayes: `95.33%` |
| Assignment 4 | [assignments/04_shopsmart_ecommerce/](assignments/04_shopsmart_ecommerce/README.md) | E-commerce session conversion — Decision Tree (Baseline, Pre-Pruned, Post-Pruned `ccp_alpha`, `GridSearchCV`) ([shop_smart_ecommerce.ipynb](assignments/04_shopsmart_ecommerce/shop_smart_ecommerce.ipynb)) | [data/shop_smart_ecommerce.csv](assignments/04_shopsmart_ecommerce/data/shop_smart_ecommerce.csv) (`12,330` rows) | Pending execution (`data/` path fixed; target benchmark `F1 > 0.55`) |
| Minor Project 1 | [projects/creditwise_loan_system/](projects/creditwise_loan_system/README.md) | CreditWise Loan Approval System — 9-model classification benchmark ([creditwise_loan_system.ipynb](projects/creditwise_loan_system/creditwise_loan_system.ipynb)) | [data/loan_approval_data.csv](projects/creditwise_loan_system/data/loan_approval_data.csv) (`1,000` rows) | Tuned/Pruned Decision Tree: `0.900` Acc, `0.8507` F1, `0.9500` Recall, 5-fold CV F1 `0.912` |

## Stack
- `pandas`, `numpy`
- `scikit-learn` (`train_test_split`, `StandardScaler`, `Pipeline`, `GridSearchCV`, linear models, Decision Trees, KNN, GaussianNB)
- `matplotlib`, `seaborn`
