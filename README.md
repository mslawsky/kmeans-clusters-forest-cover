# Explaining K-Means Clusters: Forest Cover Types 🌲

An unsupervised learning project that clusters 58,101 patches of Colorado forest land with K-means. PCA visualizations, a cluster-center heatmap, and cross-validated stability scores answer the questions that matter after clustering: *What defines each cluster? And can we trust them?*

---

## Project Overview 🎯

K-means will always return clusters, whether or not the data contains real groups. On its own, a set of cluster labels says very little. This project evaluates the clusters by answering three questions:

1. **How many clusters are there?** Is there a natural number, or is it a judgment call?
2. **What makes each cluster different?** Which features define it?
3. **Are the clusters stable?** Would the same groups appear if the model saw slightly different data?

---

## Dataset 📊

The **Forest Covertype** dataset (available through scikit-learn) describes 30 × 30 meter cells of the Roosevelt National Forest in northern Colorado.

| Attribute | Value |
|---|---|
| Rows used | 58,101 (a 10% random sample of 581,012) |
| Features | 54 |
| Continuous features (10) | Elevation, aspect, slope, distances to water, roads, and fire points, and hillshade at 9am, noon, and 3pm |
| 0/1 flag features (44) | 4 wilderness areas and 40 soil types |
| Labels (not used for clustering) | 7 forest cover types, such as Spruce/Fir and Lodgepole Pine |

All features were **standardized** (mean 0, standard deviation 1) before clustering, so that features measured on large scales, such as elevation in meters, don't automatically dominate.

---

## Step 1: How Many Clusters? 📉

K-means was run with 1 to 10 clusters, recording the **inertia** for each.

![Elbow Method](ElbowMethod.png)

> 📖 **How to read this chart:** Inertia (y-axis) is the total squared distance from every point to the center of its cluster, so lower means tighter clusters. It always falls as clusters are added (x-axis), because more centers means every point is closer to one. The goal is an **elbow**: the point where the curve bends from steep to gradual, after which extra clusters stop paying off.

**What it shows:** There is no clear elbow. Inertia drops from about 3.08 million to 2.33 million at a fairly steady rate, with only small bends at 2 and 4 clusters. This is the first sign that the data doesn't divide into a few obvious, well-separated groups, so the choice of K is a judgment call.

---

## Step 2: Visualizing the Clusters with PCA 🔭

Clusters formed in 54 dimensions can't be plotted directly. PCA compresses the data into its main directions of variation so the clusters can be viewed in 2D and 3D. The charts below show the model fit at **K = 10**, with each color representing one cluster.

![K-Means Clustering, First Two Principal Components](KMeansClustering.png)

> 📖 **How to read this chart:** Each dot is one patch of forest, positioned by its scores on the first two principal components (PCA1 and PCA2), which summarize the 54 original features. Colors show the cluster K-means assigned. Distinct color regions suggest well-separated clusters; mixed colors suggest overlap *in this view*.

![K-Means Clustering, First Three Principal Components](3DPlot.png)

> 📖 **How to read this chart:** The same data with a third principal component added as depth. A group that looks mixed in 2D may separate once a third dimension is added.

**What they show:** One cluster (yellow) forms a clearly separate region on the left in both views. The remaining clusters overlap heavily, and adding a third dimension separates them only slightly. Keep in mind that PCA is a projection: K-means measured distances in all 54 dimensions, so overlap in 2D or 3D doesn't prove the clusters overlap. It is a visual clue, not a verdict.

---

## Step 3: What Defines Each Cluster? 🔍

Each cluster's **center** is the average standardized value of every feature for the points in that cluster. Plotting the centers as a heatmap shows which features set each cluster apart.

![Cluster Centers Heatmap](Cluster-Centers-Heatmap.png)

> 📖 **How to read this chart:** Each row is a cluster and each column is a feature. Color shows the cluster's average standardized value: dark purple is well below the overall average, teal is about average (0), and yellow is far above it. Bright cells in a row are that cluster's defining features.

**What it shows:** Most clusters are defined by a **single soil type**:

| Cluster | Standout feature | Approximate center value |
|---|---|---|
| 5 | Soil_Type_2 (plus low elevation, Wilderness_Area_3) | ~10.8 |
| 6 | Soil_Type_3 | ~6.5 |
| 1 | Soil_Type_30 | ~5.5 |
| 0 | Soil_Type_11 | ~5 |
| 7 | Soil_Type_21 | ~5 |
| 9 | Soil_Type_9 (plus low elevation, Wilderness_Area_3) | ~3.5 |
| 8 | Soil_Type_22 | ~3 |

Continuous features such as elevation, slope, and distances barely register by comparison, staying within about ±2.

### Why Rare Soil Types Dominate ⚖️

This pattern comes from preprocessing, not from the forest itself. Standardizing a 0/1 flag that is rarely 1 turns every 1 into a very large number. For a flag present in a share *p* of rows, a 1 becomes:

> (1 − p) ÷ √(p × (1 − p))

A soil type present in just 1% of cells becomes about **9.9** whenever it appears, while continuous features rarely move beyond ±3. Because K-means groups points by distance, a handful of rare soil flags can outweigh every terrain measurement combined, and the algorithm builds clusters around them.

**The lesson:** Scaling is a modeling decision. A common alternative is to standardize only the continuous features and leave 0/1 flags as 0 and 1, so the flags still count without overwhelming everything else.

---

## Step 4: Are the Clusters Stable? 🔁

A cluster worth interpreting should reappear when the model is trained on different data. To test this, the data was split into 5 folds. K-means was trained 5 times, each time leaving out one fold, and each model assigned a cluster to every point. The **stability score** is the share of assignments that match each point's most common label across the 5 models (1 = perfectly consistent).

The **silhouette score** was also calculated on each held-out fold. It ranges from −1 to 1 and measures how much closer each point is to its own cluster than to the nearest other cluster.

| K | Stability score | Silhouette score |
|---|---|---|
| 3 | **0.741** | 0.121 |
| 4 | 0.636 | 0.098 |
| 5 | 0.496 | 0.107 |
| 6 | 0.458 | 0.107 |
| 7 | 0.405 | 0.112 |
| 8 | 0.383 | 0.121 |
| 9 | 0.357 | 0.141 |
| 10 | 0.318 | **0.151** |

**What it shows:**
- **Stability falls steadily as K increases.** With fewer clusters, each one captures a broad group that reappears reliably. More clusters means finer, more fragile divisions.
- **Silhouette scores are low at every K** (0.10–0.15). Scores this close to 0 mean many points sit near the boundary between two clusters. The data has weak natural cluster structure, which matches the missing elbow in Step 1.
- **The two measures pull in opposite directions.** K = 3 is the most stable, while K = 10 has the best separation. There is no single "right" K, only a tradeoff between consistency and detail.

### A Caveat: Label Switching 🏷️

Cluster numbers are arbitrary. The group one model calls "cluster 1" might be called "cluster 3" by the next model, even if it contains exactly the same points. The stability score above compares raw cluster numbers, so it can report instability when clusters are identical but renamed, and the chance of renaming grows with K.

A more reliable measure is the **adjusted Rand index (ARI)**. It compares two clusterings by checking, for every pair of points, whether both models put them together or apart, so the label names don't matter. An ARI of 1 means identical clusterings, and 0 means agreement no better than chance. Averaging ARI across pairs of folds gives a stability score that isn't affected by label switching.

---

## Key Takeaways 💡

1. **K-means always finds clusters.** Whether they mean anything has to be tested separately.
2. **No clear elbow and low silhouette scores** mean this data has weak natural groupings, so K is a judgment call.
3. **PCA plots are clues, not proof.** They show a projection of 54 dimensions onto 2 or 3.
4. **Cluster centers explain the clusters.** Here, they reveal that most clusters were built around single rare soil types.
5. **Preprocessing shapes the result.** Standardizing rare 0/1 flags gave them outsized influence.
6. **Stability and separation trade off.** Fewer clusters are more consistent, and more clusters are more distinct, and the stability score itself needs a label-independent version to be fully trusted.

---

## Next Steps 🚀

- Re-cluster with only the continuous features standardized, and compare which features define the clusters
- Measure stability with the adjusted Rand index
- Compare clusters with the 7 real forest cover types to see whether K-means found vegetation patterns or terrain and soil patterns

---

## Tools & Technologies 🧰

- **Python:** NumPy, pandas, Matplotlib
- **scikit-learn:** `KMeans`, `PCA`, `StandardScaler`, `KFold`, `silhouette_score`, `fetch_covtype`
- **Jupyter Notebook**

---

## Repository Structure 📁

```
├── explaining_clusters.ipynb       # Clustering, visualization, and stability analysis
├── ElbowMethod.png
├── KMeansClustering.png
├── 3DPlot.png
├── Cluster-Centers-Heatmap.png
└── README.md
```

---

## How to Run ▶️

```bash
git clone https://github.com/mslawsky/kmeans-cluster-explainability.git
cd kmeans-cluster-explainability
pip install numpy pandas matplotlib scikit-learn jupyter
jupyter notebook explaining_clusters.ipynb
```

No data file is needed: scikit-learn downloads the Covertype dataset automatically the first time the notebook runs. The stability loop trains 40 models, so allow a few minutes.

---

## Contact Information 📫

- **LinkedIn:** [linkedin.com/in/melissaslawsky](https://www.linkedin.com/in/melissaslawsky/)
- **Client Results:** [melissaslawsky.com/portfolio](https://melissaslawsky.com/portfolio/)
- **Tableau Portfolio:** [Tableau Public](https://public.tableau.com/app/profile/melissa.slawsky1925/vizzes)
- **Email:** [melissa@melissaslawsky.com](mailto:melissa@melissaslawsky.com)

---

*This exercise was completed as part of the Udacity Data Science Nanodegree program. Forest Covertype data courtesy of the UCI Machine Learning Repository.*

© 2026 Melissa Slawsky. All rights reserved.
