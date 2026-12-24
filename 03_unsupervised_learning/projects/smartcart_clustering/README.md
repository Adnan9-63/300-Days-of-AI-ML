# SmartCart Customer Segmentation System

Unsupervised customer segmentation pipeline applying K-Means, Hierarchical Clustering, and DBSCAN to `2,240` e-commerce customer records (`2,212` retained after outlier filtering) to replace generic blanket marketing with targeted customer segments.

## Files & Outputs
- **Notebook:** [smartcart_clustering.ipynb](smartcart_clustering.ipynb)
- **Dataset:** [data/smartcart_customers.csv](data/smartcart_customers.csv) (`2,240` rows x `22` columns)
- **Exported Plots ([outputs/plots/](outputs/plots/)):**
  - [distributions.png](outputs/plots/distributions.png)
  - [correlation_heatmap.png](outputs/plots/correlation_heatmap.png)
  - [elbow_method.png](outputs/plots/elbow_method.png)
  - [silhouette_scores.png](outputs/plots/silhouette_scores.png)
  - [kmeans_clusters.png](outputs/plots/kmeans_clusters.png)
  - [dendrogram.png](outputs/plots/dendrogram.png)
  - [dbscan_kdistance.png](outputs/plots/dbscan_kdistance.png)

## Pipeline
1. **EDA:** Inspected income/age/spending distributions and feature correlations (`24` missing values in `Income`).
2. **Preprocessing:** Removed `28` extreme outliers (`Income > 200k`, `Age > 100`, retaining `2,212` customers), imputed `Income` with median, engineered `Age`, `Total_Spending`, `Total_Children`, and `Total_Purchases`, encoded `Education` (ordinal) and `Marital_Status` (binary), and applied `StandardScaler`.
3. **K-Means (`K=3`):** Selected `K=3` via Elbow Method and Silhouette Scores (`random_state=42`, `n_init=10`).
4. **Hierarchical Clustering:** Ward linkage dendrogram cut at `K=3` (`95%` cluster assignment agreement with K-Means: `498 + 990 + 547 = 2,035 / 2,212` matched core cluster structure).
5. **DBSCAN (`eps=3.5`):** K-distance plot selection isolating **`94` high-spend outlier / VIP accounts (`4.25%`)**.

## Verified Cluster Profiles (`2,212` Cleaned Customers)

| Segment | Count (% of cleaned) | Mean Income | Mean Total Spending | Mean Purchases |
| :--- | :--- | :--- | :--- | :--- |
| **Premium (Cluster 2)** | `572` (`25.9%`) | `75,988.88` | `1,383.73` | `20.88` |
| **Moderate (Cluster 0)** | `600` (`27.1%`) | `58,394.01` | `746.41` | `21.15` |
| **Budget (Cluster 1)** | `1,040` (`47.0%`) | `35,029.66` | `99.94` | `7.99` |
| **VIP Outliers (DBSCAN `-1`)** | `94` (`4.25%`) | `72,780.38` | `1,218.34` | `—` |

## Segment Recommendations
- **Premium (`572`):** Wine (`610.46` avg spend) & meat (`456.07` avg spend) catalog promotions and retention focus.
- **Moderate (`600`):** Family-oriented in-store offers (`21.15` avg purchases) and targeted upsell campaigns.
- **Budget (`1,040`):** Discount-led campaigns and entry-level product recommendations.
- **VIP Outliers (`94`):** Dedicated account outreach and early access offers.

## Project Structure

```text
smartcart_clustering/
├── data/
│   └── smartcart_customers.csv
├── outputs/
│   └── plots/
│       ├── correlation_heatmap.png
│       ├── dbscan_kdistance.png
│       ├── dendrogram.png
│       ├── distributions.png
│       ├── elbow_method.png
│       ├── kmeans_clusters.png
│       └── silhouette_scores.png
├── README.md
└── smartcart_clustering.ipynb
```

## Links & Author
- **Kaggle Notebook:** [SmartCart Clustering](https://kaggle.com/mdadnan96/smartcart-clustering)
- **GitHub Repository:** [https://github.com/Adnan9-63/300-Days-of-AI-ML](https://github.com/Adnan9-63/300-Days-of-AI-ML)
- **LinkedIn:** [https://www.linkedin.com/in/md-adnan96](https://www.linkedin.com/in/md-adnan96)

**Md Adnan** — 300 Days of AI-ML Challenge
