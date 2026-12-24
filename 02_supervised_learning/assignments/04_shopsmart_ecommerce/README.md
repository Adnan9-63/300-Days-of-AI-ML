# ShopSmart Purchase Prediction — Decision Tree Classifier & Pruning

Binary classification workflow predicting whether an e-commerce browsing session converts into a purchase (`Revenue = 1`) on an imbalanced session dataset.

## Files & Status
- Notebook: [shop_smart_ecommerce.ipynb](shop_smart_ecommerce.ipynb)
- Dataset: [data/shop_smart_ecommerce.csv](data/shop_smart_ecommerce.csv) (`12,330` rows x `18` columns)
- **Status:** **Execution pending** — the `pd.read_csv("data/shop_smart_ecommerce.csv")` path is updated to match the reorganized layout, and all 24 code cells are implemented, awaiting a local run to save cell outputs.

## Dataset Summary
- **Target:** `Revenue` (`84.5%` non-purchase vs. `15.5%` purchase class imbalance).
- **Primary Evaluation Metric:** `F1 Score` (target benchmark `> 0.55`).
- **Features:** `Administrative`, `Informational`, `ProductRelated`, durations, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`, `Month`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `VisitorType`, and `Weekend`.

## Implemented Pipeline (in `shop_smart_ecommerce.ipynb`)
1. **Preprocessing:** Cast boolean columns (`Revenue`, `Weekend`) to integers and encode categorical columns (`Month`, `VisitorType`) with `LabelEncoder`.
2. **Stratified Split:** 80% train / 20% test (`stratify=y`, `random_state=42`).
3. **Models Built for Comparison:**
   - **Baseline:** Default unpruned `DecisionTreeClassifier`
   - **Pre-Pruned:** Grid sweep over `max_depth` (`[2, 3, 4, 5, 6, 7, 8, 10, 12, 15]`) and `min_samples_leaf` (`[5, 10, 20, 30, 50, 75, 100]`) with `class_weight='balanced'`
   - **Post-Pruned:** Cost-complexity pruning via `cost_complexity_pruning_path` sweeping `ccp_alpha` with `class_weight='balanced'`
   - **GridSearchCV:** 5-fold cross-validation optimizing `scoring='f1'` across `max_depth`, `min_samples_leaf`, and `class_weight`, plus confusion matrix and feature-importance plots.

## How to Run

```bash
jupyter notebook shop_smart_ecommerce.ipynb
```

## Author
**Md Adnan** | [LinkedIn](https://www.linkedin.com/in/md-adnan96) | [GitHub](https://github.com/Adnan9-63)
