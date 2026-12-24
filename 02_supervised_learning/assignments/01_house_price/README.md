# House Price Prediction — Linear Regression

Built as part of supervised ML coursework using Linear Regression to predict residential sale prices (`SalePrice`) from structural, lot, and zoning attributes.

## Files
- Notebook: [house_price_prediction.ipynb](house_price_prediction.ipynb)
- Dataset: [data/house_price_prediction.csv](data/house_price_prediction.csv) (`2,919` rows x `13` columns; `1,460` non-null `SalePrice` rows)

## Features

| Feature | Type | Description |
| :--- | :--- | :--- |
| `MSSubClass` | Numerical | Building class type |
| `MSZoning` | Categorical | Zoning classification |
| `LotArea` | Numerical | Lot size (sq ft) |
| `LotConfig` | Categorical | Lot configuration |
| `BldgType` | Categorical | Dwelling type |
| `OverallCond` | Numerical | Overall condition rating (1–10) |
| `YearBuilt` | Numerical | Original construction year |
| `YearRemodAdd` | Numerical | Remodel year |
| `Exterior1st` | Categorical | Exterior covering type |
| `BsmtFinSF2` | Numerical | Type 2 finished basement square feet |
| `TotalBsmtSF` | Numerical | Total basement square feet |

## Pipeline
1. **Data Cleaning:** Dropped `Id`, imputed missing `SalePrice` values with the column mean, and dropped remaining rows with missing values.
2. **Categorical Encoding:** Applied One-Hot Encoding via `pd.get_dummies(..., drop_first=True)` across `MSZoning`, `LotConfig`, `BldgType`, and `Exterior1st`.
3. **Train / Test Split:** 80% train / 20% test (`random_state=0`).
4. **Model:** `sklearn.linear_model.LinearRegression`.

## Verified Evaluation Results

| Metric | Score |
| :--- | :--- |
| R^2 Score | `0.374` (`0.3741`) |
| MAE | `$30,830` (`30,829.94`) |
| RMSE | `$41,139` (`41,138.56`) |
| MAPE | `18.74%` (`0.1874`) |

Linear Regression explains ~37.4% of sale-price variance; tree-based ensembles or regularized non-linear feature engineering are natural next steps for improving fit.

## Author
**Md Adnan** | [LinkedIn](https://www.linkedin.com/in/md-adnan96) | [GitHub](https://github.com/Adnan9-63)
