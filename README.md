# Library Member Usage Groups with Selectable Linkage

**Machine Learning Case Study 101 | Module VII – Unsupervised Learning | CO4**

---

## 1. Case Study Details

| Field | Details |
| :--- | :--- |
| **Student Name** | Bhuvisha Gohil |
| **Course** | B.Tech Computer Science Engineering |
| **Year** | Second Year |
| **Subject** | Machine Learning |
| **Case Study Number** | 101 |
| **Module / Outcome** | Module VII – Unsupervised Learning \| CO4 |

---

## 2. Introduction

College libraries serve students with diverse study habits—some borrow physical books regularly, some rely heavily on digital e-resources, and others struggle with returning books on time. This project applies **Agglomerative Hierarchical Clustering** (Unsupervised Learning) to discover natural library member usage groups and provides a modern, dual-theme **Streamlit** analytics dashboard for librarians.

---

## 3. Problem Statement

Analyse college library member behaviour across four monthly usage metrics:
1. `Books_Borrowed_Per_Month`
2. `Visits_Per_Month`
3. `Late_Returns`
4. `E_Resource_Hours`

Apply Hierarchical Clustering (`AgglomerativeClustering`) with **Ward**, **Complete**, and **Average** linkage on standardised features, generate **16 meaningful ML visualisations** (including dendrograms and PCA), and deploy an interactive Streamlit dashboard where the librarian can select the linkage method and number of groups (`2–8`).

---

## 4. Objectives

- Generate a reproducible synthetic dataset of 350 college library members (`dataset/library_members.csv`).
- Perform Exploratory Data Analysis (EDA) with histograms, box plots, scatter plots, and a correlation heatmap.
- Standardise features with `StandardScaler` prior to Euclidean distance clustering.
- Implement and compare **Ward**, **Complete**, and **Average** linkage using `AgglomerativeClustering` and SciPy dendrograms.
- Visualise 4D clusters in 2D using **Principal Component Analysis (PCA)**.
- Build a multi-page **Streamlit** application with **Blush & Rose** (Light) and **Midnight Blue** (Dark) themes.

---

## 5. Dataset & Feature Descriptions

The dataset (`dataset/library_members.csv`) contains **350 records** and **5 columns**, with **0 missing values** and **0 duplicate rows**.

| Feature | Type | Description | Range |
| :--- | :--- | :--- | :--- |
| `Member_ID` | String | Unique member ID (`LIB001`–`LIB350`) | `LIB001`–`LIB350` |
| `Books_Borrowed_Per_Month` | Integer | Physical books borrowed per month | `0`–`18` |
| `Visits_Per_Month` | Integer | Physical library visits per month | `0`–`24` |
| `Late_Returns` | Integer | Number of late book returns | `0`–`9` |
| `E_Resource_Hours` | Float | Monthly hours spent on digital e-resources | `0.0`–`35.0` |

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

## 7. Project Architecture & Folder Structure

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
├── screenshots/                  # Manual Streamlit screenshots for GitHub
├── ML_Concepts_and_Code_Explanation.md
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 8. Machine Learning Methodology

1. **Feature Scaling (`StandardScaler`):** Transforms all 4 features to mean `0` and standard deviation `1` so `E_Resource_Hours` (0–35) does not dominate `Late_Returns` (0–9) in Euclidean distance.
2. **Hierarchical Clustering (`AgglomerativeClustering`):** Bottom-up clustering starting with 350 singleton clusters and merging closest pairs using `metric="euclidean"`:
   - **Ward Linkage:** Minimises the increase in within-cluster variance (SSE); yields compact, balanced groups.
   - **Complete Linkage:** Uses the maximum pairwise distance between clusters; forms tight-diameter groups.
   - **Average Linkage:** Uses the mean pairwise distance across all cross-cluster pairs; balances between Ward and Complete.
3. **Dendrograms:** Truncated SciPy dendrograms (`lastp`, `p=30`) visualise the merge hierarchy and distances for each linkage method.
4. **PCA Visualisation:** Projects 4D scaled features onto 2 Principal Components (`PC1`, `PC2`) with explained variance displayed.
5. **Cluster Profiling:** Pandas `groupby("Cluster").mean()` computes average usage metrics per cluster for dynamic persona interpretation.

---

## 9. Visualization Gallery (16 Graphs)

All 16 graphs are generated in `notebooks/library_clustering.ipynb` and saved in `outputs/visualizations/`:
- **EDA (01–05):** Books Borrowed Histogram, Library Visits Histogram, Late Returns Histogram, E-Resource Hours Histogram, Feature Correlation Heatmap.
- **Relationships (06–08):** Books vs Visits Scatter, Books vs E-Resource Hours Scatter, Usage Features Box Plots.
- **Hierarchical Clustering & PCA (09–16):** Ward Dendrogram, Complete Dendrogram, Average Dendrogram, Cluster Size Comparison Bar Chart, Cluster Profile Grouped Bar Chart, 2D PCA Cluster Scatter Plot, Cluster Percentage Pie Chart, Member Usage Comparison Scatter Plot.

---

## 10. Streamlit Dashboard Features & Dual Themes

- **9 Dedicated Pages:** Overview Dashboard, Dataset Explorer, Exploratory Data Analysis, Clustering Studio (with `st.bar_chart`), Visualization Gallery, Linkage Lab, Cluster Profiles, Library Insights, About Project.
- **Light Mode (Default) — Blush & Rose:** `#FFF1F3` background, `#FFFFFF` cards, `#C76B86` primary rose, `#49313B` text.
- **Dark Mode — Midnight Blue:** `#101B35` background, `#1B2948` cards, `#91B5FF` primary accent, `#F4F6FC` text.
- **Session State Persistence:** Theme and active page persist seamlessly across all slider/selectbox interactions.

---

## 11. Installation & Execution

```bash
# 1. Navigate to project folder
cd Library_Member_Clustering

# 2. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Jupyter Notebook
jupyter notebook notebooks/library_clustering.ipynb

# 5. Launch the Streamlit Application
streamlit run app/streamlit_app.py
```

---

## 12. Results, Findings & Cluster Interpretation (`k = 3`)

| Linkage Method | Cluster 0 | Cluster 1 | Cluster 2 | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Ward** | 160 | 83 | 107 | 350 |
| **Complete** | 160 | 107 | 83 | 350 |
| **Average** | 160 | 109 | 81 | 350 |

- **Digital Resource Users (160 members):** ~15.68 e-resource hrs/month, 1.84 books, 3.48 visits, 0.49 late returns.
- **Frequent Borrowers & Regular Visitors (107–109 members):** ~9.9 books/month, ~14.1 visits, ~6.3 e-resource hrs.
- **Members with Frequent Late Returns (81–83 members):** ~4.6 late returns, ~5.5 books, ~6.5 visits.

---

## 13. Applications, Limitations & Future Improvements

- **Applications:** Textbook inventory planning, digital e-journal budgeting, and automated overdue reminders.
- **Limitations:** Uses synthetic data; Agglomerative Clustering has $O(n^2)$ memory complexity on very large datasets.
- **Future Improvements:** Integrate real anonymised circulation logs and add silhouette score auto-tuning.

---

## 14. Conclusion

This case study demonstrates how **Agglomerative Hierarchical Clustering**, **Dendrograms**, **PCA**, and an interactive **Streamlit** dashboard transform library usage data into actionable management insights.

---

## 15. Application Screenshots

*(Capture screenshots from the running Streamlit app and save them in `screenshots/` using these filenames.)*

### 1. Overview Dashboard – Light Mode (Blush & Rose)
<!-- Add overview light mode screenshot here -->
![Overview Dashboard Light Mode](screenshots/overview_light.png)

### 2. Overview Dashboard – Dark Mode (Midnight Blue)
<!-- Add overview dark mode screenshot here -->
![Overview Dashboard Dark Mode](screenshots/overview_dark.png)

### 3. Dataset Explorer
<!-- Add dataset explorer screenshot here -->
![Dataset Explorer](screenshots/dataset_explorer.png)

### 4. Exploratory Data Analysis (EDA)
<!-- Add EDA dashboard screenshot here -->
![EDA Dashboard](screenshots/eda_dashboard.png)

### 5. Clustering Studio
<!-- Add clustering studio screenshot here -->
![Clustering Studio](screenshots/clustering_studio.png)

### 6. Visualization Gallery
<!-- Add visualization gallery screenshot here -->
![Visualization Gallery](screenshots/visualization_gallery.png)

### 7. Dendrogram Comparison
<!-- Add dendrogram comparison screenshot here -->
![Dendrogram Comparison](screenshots/dendrogram_comparison.png)

### 8. Linkage Lab
<!-- Add linkage lab screenshot here -->
![Linkage Lab](screenshots/linkage_lab.png)

### 9. Cluster Profiles
<!-- Add cluster profiles screenshot here -->
![Cluster Profiles](screenshots/cluster_profiles.png)

### 10. Library Insights
<!-- Add library insights screenshot here -->
![Library Insights](screenshots/library_insights.png)
