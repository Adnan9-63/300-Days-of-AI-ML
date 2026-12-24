# Unsupervised Learning (`03_unsupervised_learning`)

Clustering, dimensionality reduction, and anomaly detection experiments on unlabeled datasets using `scikit-learn`, `scipy`, `kneed`, `pandas`, `matplotlib`, and `seaborn`.

## Topics Covered

1. **Clustering**
   - K-Means clustering, centroid initialization, Elbow Method (including automated detection with `kneed`), and Silhouette Score selection.
   - Hierarchical / Agglomerative clustering and Ward-linkage dendrogram analysis.
   - Density-based clustering (DBSCAN) on non-linear manifolds (`make_moons`) and noise/outlier separation.
2. **Dimensionality Reduction**
   - Principal Component Analysis (PCA) reducing 4D Iris features into 2 principal components (`72.96%` + `22.85%` variance explained).
3. **Anomaly Detection**
   - Isolation Forests and Local Outlier Factor (LOF) on medical thyroid measurements ([algorithms/data/thyroid_dataset.csv](algorithms/data/thyroid_dataset.csv)).

## Notebooks & Projects

### Algorithm Studies (`algorithms/`)
- [algorithms/kmeans_blobs.ipynb](algorithms/kmeans_blobs.ipynb) — K-Means clustering on synthetic blobs (`make_blobs`) with Elbow & Silhouette analysis.
- [algorithms/kmeans_iris.ipynb](algorithms/kmeans_iris.ipynb) — Applying K-Means clustering to the Iris dataset.
- [algorithms/hierarchical_clustering.ipynb](algorithms/hierarchical_clustering.ipynb) — Agglomerative clustering and dendrogram visualization on Iris.
- [algorithms/dbscan_clustering.ipynb](algorithms/dbscan_clustering.ipynb) — DBSCAN on Iris and direct K-Means vs. DBSCAN comparison on non-linear `make_moons` data.
- [algorithms/pca_iris.ipynb](algorithms/pca_iris.ipynb) — PCA projection of Iris features with explained variance ratio analysis.
- [algorithms/isolation_forest_thyroid.ipynb](algorithms/isolation_forest_thyroid.ipynb) — Anomaly detection with Isolation Forest and LOF on [algorithms/data/thyroid_dataset.csv](algorithms/data/thyroid_dataset.csv).

### Minor Project 2 (`projects/smartcart_clustering/`)
- [projects/smartcart_clustering/README.md](projects/smartcart_clustering/README.md) & [projects/smartcart_clustering/smartcart_clustering.ipynb](projects/smartcart_clustering/smartcart_clustering.ipynb) — End-to-end customer segmentation combining K-Means (`K=3`), Hierarchical Clustering (`95%` agreement), and DBSCAN outlier profiling (`94` VIP outliers / `4.25%`) on `2,240` customer records.

## Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn scipy kneed
```
