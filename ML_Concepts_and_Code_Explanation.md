# Machine Learning Concepts and Code Explanation

**Case Study 101:** Library Member Usage Groups with Selectable Linkage  
**Module VII – Unsupervised Learning | CO4**  
**Student:** Bhuvisha Gohil (B.Tech CSE, Second Year)

This guide explains every Machine Learning concept, Python library, visualisation technique, and Streamlit component used in this project—using the **actual code** from our files—for your college practical exam and viva.

---

## 1. Machine Learning Introduction
**Definition:** Machine Learning (ML) enables computers to learn patterns from data rather than relying on manually coded `if-else` rules.  
**Why used:** With 350 library members and 4 usage metrics, ML automatically discovers natural member segments.

## 2. Supervised vs Unsupervised Learning
- **Supervised Learning:** Uses labelled data $(X, y)$ to predict a known target (e.g., predicting exam scores).
- **Unsupervised Learning:** Uses unlabelled data ($X$ only) to discover hidden groups or structure.  
**Why Unsupervised:** `library_members.csv` has no pre-existing "group" label; clustering discovers the groups automatically.

## 3. Clustering
**Definition:** Grouping data points so members in the same cluster are similar to one another and different from members in other clusters.

## 4. Hierarchical Clustering
**Definition:** Builds a nested hierarchy (tree) of clusters, visualised as a **dendrogram**, without requiring a random starting centroid.

## 5. Agglomerative Clustering (Bottom-Up)
Starts with all 350 members as individual clusters and merges the closest pair step-by-step until `n_clusters` remain.
```python
# Actual code from app/streamlit_app.py
def run_clustering(scaled_features, linkage_method, n_clusters):
    """Apply Agglomerative Clustering with Euclidean distance on scaled features."""
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric="euclidean",
    )
    return model.fit_predict(scaled_features)
```
- `n_clusters`: Target number of groups (2 to 8).
- `linkage`: `"ward"`, `"complete"`, or `"average"`.
- `metric="euclidean"`: Straight-line distance (required by Ward linkage).
- `fit_predict(...)`: Fits the model and returns an array of cluster IDs (`0` to `n_clusters - 1`).

## 6. Divisive Clustering (Top-Down)
Starts with all 350 members in a single cluster and splits them recursively. Agglomerative clustering is preferred in Scikit-learn because it is computationally simpler ($O(n^2)$ vs $O(2^n)$ exact divisive).

## 7. Euclidean Distance
**Formula:** $d(P, Q) = \sqrt{\sum_{i=1}^{n} (p_i - q_i)^2}$  
Measures straight-line distance between two members across all 4 scaled features. Required for Ward linkage.

## 8. Ward Linkage
Minimises the increase in total within-cluster Sum of Squared Errors (SSE) when merging two clusters:
$$\Delta \text{SSE}(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \|\bar{a} - \bar{b}\|^2$$
Produces compact, balanced groups (`160, 83, 107` for $k=3$).

## 9. Complete Linkage
Uses the **maximum** pairwise distance between any member in Cluster A and any member in Cluster B:
$$D(A, B) = \max_{a \in A, \, b \in B} d(a, b)$$
Creates tight-diameter clusters (`160, 107, 83` for $k=3$), though sensitive to outliers.

## 10. Average Linkage
Uses the **mean** pairwise distance across all pairs $(a \in A, b \in B)$:
$$D(A, B) = \frac{1}{|A| \cdot |B|} \sum_{a \in A} \sum_{b \in B} d(a, b)$$
Balances between Ward and Complete linkage (`160, 109, 81` for $k=3$).

## 11. Dendrograms
A tree diagram showing how clusters merge and at what Euclidean distance.
```python
# Actual code from app/streamlit_app.py
z_matrix = scipy_linkage(scaled_features, method=linkage_method, metric="euclidean")
dendrogram(z_matrix, truncate_mode="lastp", p=30, leaf_rotation=45, leaf_font_size=8.5, show_contracted=True, ax=ax)
```
- `scipy_linkage(...)`: Computes the hierarchical merge matrix `z_matrix`.
- `truncate_mode="lastp", p=30`: Shows the last 30 merged clusters so the 350-member tree stays readable.

## 12. Feature Scaling & 13. StandardScaler
`StandardScaler` transforms every feature to mean $\mu = 0$ and standard deviation $\sigma = 1$ using $z = (x - \mu)/\sigma$.
```python
# Actual code from app/streamlit_app.py
def scale_features(df):
    """Standardise the four numerical usage features using StandardScaler."""
    scaler = StandardScaler()
    return scaler.fit_transform(df[FEATURE_COLUMNS])
```
**Why necessary:** Without scaling, `E_Resource_Hours` (0–35) would outweigh `Late_Returns` (0–9) in Euclidean distance.

## 14. Synthetic Data Generation
Creates reproducible realistic data using `np.random.default_rng(42)` in `dataset/generate_dataset.py`:
```python
rng = np.random.default_rng(random_seed)
g1_books = np.clip(rng.normal(10.0, 2.5, n_frequent).round(), 5, 18).astype(int)
```

## 15. Pandas & 16. NumPy
- **Pandas:** Loads CSVs (`pd.read_csv`), summarises data (`.describe()`), and profiles clusters (`groupby().mean()`).
- **NumPy:** Generates normal distributions (`rng.normal`), clips bounds (`np.clip`), and concatenates arrays (`np.concatenate`).

## 17. Data Preprocessing
Verifies `df.isnull().sum()` (0 missing) and `df.duplicated().sum()` (0 duplicates) before clustering.

## 18. Exploratory Data Analysis (EDA)
Uses `.describe()`, histograms, box plots, scatter plots, and correlation matrices to understand data patterns before modelling.

## 19. Correlation Heatmaps
Visualises Pearson correlation ($-1$ to $+1$) between all 4 numerical features:
```python
# Actual code from notebooks/library_clustering.ipynb
corr_matrix = df[feature_columns].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, linewidths=0.5)
```

## 20. Scatter Plots, 21. Histograms & 22. Box Plots
- **Histograms (`sns.histplot` / `px.histogram`):** Show frequency distribution of a single feature.
- **Scatter Plots (`sns.scatterplot` / `px.scatter`):** Show relationships between two features (e.g., Books vs Visits).
- **Box Plots (`sns.boxplot` / `px.box`):** Display median, quartiles, and outliers across all 4 features.

## 23. Principal Component Analysis (PCA)
Reduces 4D scaled data to 2 dimensions (`PC1`, `PC2`) while retaining maximum variance so clusters can be plotted in 2D:
```python
# Actual code from app/streamlit_app.py
def compute_pca(scaled_features):
    """Project scaled 4D features into 2D using PCA."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled_features)
    return coords, pca.explained_variance_ratio_
```

## 24. Cluster Labels, 25. Cluster Profiling & 26. `groupby()` and `mean()`
```python
# Actual code from app/streamlit_app.py
cluster_profiles = clustered_df.groupby("Cluster")[FEATURE_COLUMNS].mean().round(2)
cluster_profiles["Member_Count"] = clustered_df["Cluster"].value_counts().sort_index()
```
Each cluster ID (`0, 1, 2`) gets its mean books, visits, late returns, and e-resource hours.

## 27. Matplotlib, 28. Seaborn & 29. Plotly
- **Matplotlib & Seaborn:** Used in the Jupyter Notebook for all 16 saved PNGs and in Streamlit for SciPy dendrograms.
- **Plotly (`plotly.express`):** Used in Streamlit for interactive hoverable histograms, heatmaps, pie charts, bar charts, and 2D PCA scatter plots.

## 30. Streamlit, 31. Navigation, 32. Session State & 33. Theme Switching
- **Navigation:** `st.sidebar.radio("Go to Page", ...)` switches cleanly across 9 dedicated pages.
- **Session State:** `st.session_state["theme_mode"]` and `st.session_state["active_page"]` persist theme and page selections across reruns.
- **Theme Switching:** `app/theme.py` injects custom CSS for **Blush & Rose** (`#FFF1F3`) or **Midnight Blue** (`#101B35`) and passes the active palette to `style_plotly_figure(fig, theme)`.

## 34. Dynamic Charts, 35. Cluster Comparison & 36. Model Interpretation
- `st.bar_chart(bar_df)` updates immediately whenever the linkage selectbox or cluster slider changes.
- `build_linkage_comparison()` runs Ward, Complete, and Average on the same `n_clusters` for a fair comparison.
- `interpret_cluster()` inspects actual cluster means against overall dataset means to assign meaningful library personas.

---

## 25 Important Viva Questions & Answers

1. **Q: Is this Supervised or Unsupervised Learning?**  
   **A:** Unsupervised Learning, because `library_members.csv` has no pre-labelled target column.
2. **Q: Why exclude `Member_ID` from clustering?**  
   **A:** It is only an identifier (`LIB001`–`LIB350`) and does not describe usage behaviour.
3. **Q: Why is `StandardScaler` necessary before clustering?**  
   **A:** It sets mean = 0 and std = 1 so `E_Resource_Hours` (0–35) does not dominate `Late_Returns` (0–9) in Euclidean distance.
4. **Q: What is Agglomerative Clustering?**  
   **A:** A bottom-up hierarchical method that starts with 350 individual clusters and merges the closest pairs step-by-step.
5. **Q: How does Divisive Clustering differ from Agglomerative Clustering?**  
   **A:** Divisive is top-down (starts with 1 cluster and splits), while Agglomerative is bottom-up (starts with $N$ clusters and merges).
6. **Q: Which distance metric does Ward linkage require?**  
   **A:** Euclidean distance (`metric="euclidean"`).
7. **Q: How does Ward linkage decide which clusters to merge?**  
   **A:** It merges the pair that causes the smallest increase in total within-cluster variance (SSE).
8. **Q: How does Complete linkage measure cluster distance?**  
   **A:** Using the maximum distance between any two members from the two clusters.
9. **Q: How does Average linkage measure cluster distance?**  
   **A:** Using the mean distance across all pairs of members between the two clusters.
10. **Q: What is a dendrogram?**  
    **A:** A tree diagram showing the merge sequence and Euclidean distances at which clusters combine.
11. **Q: Why did we truncate our dendrograms (`truncate_mode="lastp", p=30`)?**  
    **A:** To condense the bottom 350 individual leaves so the upper cluster hierarchy is clean and readable.
12. **Q: Why do we NOT use a confusion matrix for clustering?**  
    **A:** Confusion matrices require known ground-truth labels; clustering is unsupervised and has no ground truth.
13. **Q: Why did Ward and Complete give `160, 107, 83` while Average gave `160, 109, 81`?**  
    **A:** Average linkage assigned 2 borderline members to Frequent Borrowers instead of Frequent Late Returns.
14. **Q: Why do cluster IDs (`0, 1, 2`) swap between Ward and Complete?**  
    **A:** Cluster numbers are arbitrary labels; only the member groupings and feature averages matter.
15. **Q: What is PCA and why is it used here?**  
    **A:** Principal Component Analysis reduces 4D scaled features to 2D (`PC1`, `PC2`) so clusters can be visualised on a 2D scatter plot.
16. **Q: What does explained variance ratio tell us in PCA?**  
    **A:** The percentage of total dataset variance captured by `PC1` and `PC2`.
17. **Q: How are cluster profiles calculated?**  
    **A:** Using Pandas `clustered_df.groupby("Cluster")[FEATURE_COLUMNS].mean()`.
18. **Q: How does `interpret_cluster()` avoid hardcoded assumptions?**  
    **A:** It compares each cluster's actual mean values against the overall dataset means.
19. **Q: What does `@st.cache_data` do in Streamlit?**  
    **A:** It caches the loaded CSV DataFrame in memory so it is not re-read on every widget change.
20. **Q: How does `st.session_state` help in our Streamlit app?**  
    **A:** It remembers the user's selected theme (`light` / `dark`) and active page across reruns.
21. **Q: Why is `st.bar_chart` included in Clustering Studio?**  
    **A:** It is an explicit requirement of Case Study 101 for displaying cluster sizes.
22. **Q: What does a negative correlation between `E_Resource_Hours` and `Visits_Per_Month` indicate?**  
    **A:** Heavy digital users tend to visit the physical library less frequently.
23. **Q: Why use `random_seed=42` in `generate_dataset.py`?**  
    **A:** For reproducibility—running the script always produces the exact same 350 records.
24. **Q: What is one limitation of Hierarchical Clustering?**  
    **A:** $O(n^2)$ memory/time complexity makes it slower on massive datasets compared to K-Means.
25. **Q: Give two actionable recommendations for the college librarian from our results.**  
    **A:** Expand digital subscriptions for the 160 Digital Resource Users, and send automated due-date reminders to the ~81–83 members with frequent late returns.
