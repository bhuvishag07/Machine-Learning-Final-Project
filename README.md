# Library Member Usage Groups with Selectable Linkage

**Machine Learning Case Study 101 | Module VII – Unsupervised Learning | CO4**  
**Student:** Bhuvisha Gohil | **Course:** B.Tech CSE (Second Year)

---

## 1. Project Overview

College libraries serve students with diverse study habits—some borrow physical books regularly, some rely heavily on digital e-resources, and others struggle with returning books on time. This project applies **Agglomerative Hierarchical Clustering** (Unsupervised Learning) to discover natural library member usage groups and provides a dual-theme **Streamlit** analytics dashboard for librarians.

---

## 2. Problem Statement

Analyse college library member behaviour across four monthly usage metrics:
1. `Books_Borrowed_Per_Month`
2. `Visits_Per_Month`
3. `Late_Returns`
4. `E_Resource_Hours`

Apply Hierarchical Clustering (`AgglomerativeClustering`) with **Ward**, **Complete**, and **Average** linkage on standardised features, generate **16 meaningful ML visualisations**, and deploy a Streamlit application where the librarian can select the linkage method and number of groups (`2–8`).

---

## 3. Objectives

- Generate a reproducible synthetic dataset of 350 college library members (`dataset/library_members.csv`).
- Perform Exploratory Data Analysis (EDA) with histograms, box plots, scatter plots, and a correlation heatmap.
- Standardise features with `StandardScaler` prior to Euclidean distance clustering.
- Implement and compare **Ward**, **Complete**, and **Average** linkage using `AgglomerativeClustering` and SciPy dendrograms.
- Visualise 4D clusters in 2D using **Principal Component Analysis (PCA)**.
- Build a 9-page **Streamlit** application with **Blush & Rose** (Light) and **Midnight Blue** (Dark) themes.

---

## 4. Dataset Description & Features Used

The dataset (`dataset/library_members.csv`) contains **350 records** and **5 columns**, with **0 missing values** and **0 duplicate rows**.

| Feature | Type | Description | Range |
| :--- | :--- | :--- | :--- |
| `Member_ID` | String | Unique member ID (`LIB001`–`LIB350`) | `LIB001`–`LIB350` |
| `Books_Borrowed_Per_Month` | Integer | Physical books borrowed per month | `0`–`18` |
| `Visits_Per_Month` | Integer | Physical library visits per month | `0`–`24` |
| `Late_Returns` | Integer | Number of late book returns | `0`–`9` |
| `E_Resource_Hours` | Float | Monthly hours spent on digital e-resources | `0.0`–`35.0` |

---

## 5. Machine Learning Algorithm & Hierarchical Clustering

We use **Agglomerative Hierarchical Clustering** (`sklearn.cluster.AgglomerativeClustering`) with `metric="euclidean"` on `StandardScaler`-normalised features:
1. Every library member starts as an individual cluster (350 clusters).
2. Pairwise Euclidean distances are computed between clusters.
3. The two closest clusters are merged using the selected linkage criterion.
4. Merging repeats until `n_clusters` groups remain.

### Ward, Complete, and Average Linkage
- **Ward Linkage:** Minimises the increase in total within-cluster variance (Sum of Squared Errors) when merging; yields compact, balanced clusters.
- **Complete Linkage:** Uses the maximum Euclidean distance between any pair of members across two clusters; forms tight-diameter groups.
- **Average Linkage:** Uses the mean Euclidean distance across all cross-cluster pairs; balances between Ward and Complete linkage.

---

## 6. Technologies Used

- **Python 3.11**
- **Pandas & NumPy** — Data processing, synthetic data generation, `groupby().mean()` profiling
- **Matplotlib & Seaborn** — 16 static publication-quality visualisations in the notebook
- **SciPy** — Hierarchical linkage matrix and dendrograms
- **Scikit-learn** — `StandardScaler`, `AgglomerativeClustering`, and `PCA`
- **Plotly** — Interactive theme-aware charts in Streamlit
- **Streamlit** — 9-page analytics web application with custom CSS themes
- **Jupyter Notebook** — Executable end-to-end ML analysis

---

## 7. Project Folder Structure

```text
Library_Member_Clustering/
│
├── dataset/
│   ├── generate_dataset.py
│   └── library_members.csv
│
├── notebooks/
│   └── library_clustering.ipynb
│
├── app/
│   ├── streamlit_app.py
│   └── theme.py
│
├── outputs/
│   ├── linkage_comparison.csv
│   ├── cluster_profiles.csv
│   ├── library_usage_report.md
│   └── visualizations/           # 16 generated PNG graphs
│
├── screenshots/                  # Application screenshots
├── ML_Concepts_and_Code_Explanation.md
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 8. Installation Instructions

```bash
cd Library_Member_Clustering
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 9. How to Run the Jupyter Notebook

```bash
jupyter notebook notebooks/library_clustering.ipynb
```

---

## 10. How to Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

---

## 11. Application Features

- **9 Dedicated Pages:** Overview Dashboard, Dataset Explorer (100 records by default, selectable up to All 350), Exploratory Data Analysis, Clustering Studio (with `st.bar_chart`), Visualization Gallery (all 16 graphs), Linkage Lab (15 ML topics + 3 dendrograms), Cluster Profiles, Library Insights, and About Project.
- **Dual Coordinated Themes:** **Blush & Rose** (`#FFF1F3` light default) and **Midnight Blue** (`#101B35` dark mode) toggled via a subtle top-right icon button.

---

## 12. Visualizations (16 Graphs in `outputs/visualizations/`)

- **Category A (Distribution):** Books Borrowed, Library Visits, Late Returns, E-Resource Hours histograms.
- **Category B (Relationships):** Correlation Heatmap, Books vs Visits scatter, Books vs E-Resource Hours scatter, Usage Features box plots.
- **Category C (Hierarchical Clustering):** Ward, Complete, and Average truncated dendrograms (`p=30`).
- **Category D (Cluster Analysis):** Cluster Size Comparison bar chart, Cluster Profile grouped bar chart, Cluster Distribution pie chart, Member Usage comparison scatter plot.
- **Category E (Dimensionality Reduction):** 2D PCA Cluster Scatter Plot with explained variance.

---

## 13. Results, Observations & Librarian Recommendations (`k = 3`)

| Linkage Method | Cluster 0 | Cluster 1 | Cluster 2 | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Ward** | 160 | 83 | 107 | 350 |
| **Complete** | 160 | 107 | 83 | 350 |
| **Average** | 160 | 109 | 81 | 350 |

- **Digital Resource Users (160 members):** ~15.68 e-resource hrs/month, 1.84 books, 3.48 visits, 0.49 late returns → *Expand e-journal subscriptions and off-campus access.*
- **Frequent Borrowers & Regular Visitors (107–109 members):** ~9.9 books/month, ~14.1 visits, ~6.3 e-resource hrs → *Stock multiple textbook copies and reserve quiet study seating.*
- **Members with Frequent Late Returns (81–83 members):** ~4.6 late returns, ~5.5 books, ~6.5 visits → *Send automated 48-hour due-date reminders and simplify online renewals.*

---

## 14. Application Screenshots

*(Add genuine screenshots captured from the running Streamlit app into `screenshots/` using these exact filenames.)*

### Overview Dashboard
![Overview Dashboard](screenshots/01-overview-dashboard.png)
The dashboard presents the project summary, key dataset metrics, and clustering overview in the Blush & Rose light theme.

### Dataset Explorer
![Dataset Explorer](screenshots/02-dataset-explorer.png)
Displays 100 of 350 library member records by default with row-count selection, schema info, missing values, and descriptive statistics.

### Exploratory Data Analysis
![Exploratory Data Analysis](screenshots/03-exploratory-data-analysis.png)
Interactive Plotly histograms and correlation heatmap exploring library member usage distributions.

### Clustering Studio
![Clustering Studio](screenshots/04-clustering-studio.png)
Interactive linkage selector, cluster-count slider, `st.bar_chart` group sizes, percentage distribution, and profile table.

### Visualization Gallery
![Visualization Gallery](screenshots/05-visualization-gallery.png)
Vertically scrollable gallery of all 16 Machine Learning visualisations organised across five categories.

### Linkage Lab
![Linkage Lab](screenshots/06-linkage-lab.png)
Educational reference covering Hierarchical Clustering, Euclidean Distance, Ward/Complete/Average linkage, and all three dendrograms.

### Cluster Profiles
![Cluster Profiles](screenshots/07-cluster-profiles.png)
Pandas `groupby().mean()` profile table, size chart, feature comparison chart, and dynamic cluster interpretations.

### Library Insights
![Library Insights](screenshots/08-library-insights.png)
Data-driven library management recommendations tailored to each discovered member cluster.

### Midnight Blue Dark Theme
![Midnight Blue Dark Theme](screenshots/09-dark-theme.png)
Coordinated Midnight Blue dark mode toggled via the top-right icon button with full chart and card contrast adaptation.

---

## 15. Conclusion

This case study demonstrates how **Agglomerative Hierarchical Clustering**, **Dendrograms**, **PCA**, and an interactive **Streamlit** dashboard transform library usage data into actionable management insights.
