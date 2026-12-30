# Iris Flower Classification — KNN vs. Logistic Regression vs. Naive Bayes

Multi-class classification comparing KNN, Logistic Regression, and Gaussian Naive Bayes on sepal and petal measurements across `Iris-setosa`, `Iris-versicolor`, and `Iris-virginica`.

## Files
- Notebook: [iris_classification.ipynb](iris_classification.ipynb)
- Dataset: [data/iris.csv](data/iris.csv) (`150` rows x `6` columns, `50` samples per class, `0` missing values)

## Pipeline
1. Dropped `Id` column; used the 4 numeric measurement columns (`SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`).
2. Trained on a `50%` subset (`75` rows, `random_state=42`) to make the benchmark harder, then evaluated across all `150` samples.
3. Applied `StandardScaler` fit only on the training split to avoid leakage.
4. Tuned KNN `n_neighbors` across `[1, 3, 5, 7, 9, 11, 13, 15]` via 5-fold `GridSearchCV` (best `k=3`, CV score `89.33%`) and wrapped `StandardScaler` + `KNeighborsClassifier(n_neighbors=3)` in an `sklearn.pipeline.Pipeline`.

## Verified Results

| Model | Accuracy | Notes |
| :--- | :--- | :--- |
| KNN (`K=5`) | `94.67%` | Confused `Iris-virginica` (5 times) and `Iris-versicolor` (3 times) |
| **Logistic Regression** | **`96.00%`** | Best overall accuracy (`100%` on Setosa; 3 misclassifications each between Versicolor and Virginica) |
| Naive Bayes (`GaussianNB`) | `95.33%` | Strong probabilistic baseline |
| Pipeline KNN (`K=3`, tuned) | `95.33%` | Improved over `K=5` via `GridSearchCV` |

Confusion matrix for Logistic Regression (`150` evaluated samples):
```text
               Setosa  Versicolor  Virginica
Setosa      [    50          0          0  ]
Versicolor  [     0         47          3  ]
Virginica   [     0          3         47  ]
```

## How to Run

```bash
jupyter notebook iris_classification.ipynb
```

## Author
**Md Adnan** | [LinkedIn](https://www.linkedin.com/in/md-adnan96) | [GitHub](https://github.com/Adnan9-63)
