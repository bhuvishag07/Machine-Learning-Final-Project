# 📚 Library Member Usage Groups with Selectable Linkage

### Machine Learning | Unsupervised Learning | Hierarchical Clustering

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange?logo=scikitlearn)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?logo=pandas)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B?logo=streamlit)](https://streamlit.io/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter)](https://jupyter.org/)

---

## 🚀 Live Deployment

**Streamlit Application:**  
https://machine-learning-final-project-a6sgyhfv4prnhzsptv7fey.streamlit.app/

**GitHub Repository:**  
https://github.com/bhuvishag07/Machine-Learning-Final-Project

---

# 1. Project Overview

**Library Member Usage Groups with Selectable Linkage** is a Machine Learning project that applies **Agglomerative Hierarchical Clustering** to identify groups of library members based on their usage patterns.

A college library has different types of members. Some students frequently borrow books, some visit the library regularly, some use digital resources extensively, while others may have a higher number of late returns.

Analyzing each member individually can make it difficult for librarians to identify common usage patterns.

This project uses Unsupervised Machine Learning to group members with similar library usage behaviour.

The application allows users to select between three hierarchical clustering linkage methods:

- Ward Linkage
- Complete Linkage
- Average Linkage

The results are compared using cluster sizes, feature averages, dendrograms, and visualizations.

The project also includes an interactive Streamlit application that allows users to explore the dataset, experiment with clustering settings, and understand the resulting groups.

# 2. Problem Statement

The college library wants to understand how its members use library facilities and resources.

The available information includes:

- Number of books borrowed per month.
- Number of library visits per month.
- Number of late book returns.
- Number of hours spent using electronic resources.

The objective is to develop a clustering system that groups library members with similar usage patterns.

The system implements Agglomerative Hierarchical Clustering using Ward, Complete, and Average linkage methods.

It also allows users to change the linkage method and number of clusters, compare the resulting groups, and interpret the findings.

**The main goal is to help librarians understand member behaviour and make better decisions about library resources and services.**

# 3. Project Objectives

1. Generate a synthetic dataset containing approximately 350 library members.
2. Analyze library usage patterns using four numerical features.
3. Preprocess the dataset before applying clustering.
4. Apply feature scaling using StandardScaler.
5. Implement Agglomerative Hierarchical Clustering.
6. Compare Ward, Complete, and Average linkage methods.
7. Visualize hierarchical relationships using dendrograms.
8. Analyze cluster sizes and feature averages.
9. Build an interactive Streamlit application.
10. Provide meaningful insights and recommendations for library management.

# 4. Dataset Description

The project uses a synthetic dataset representing approximately 350 library members.

Each record represents one library member.

## Dataset Features

| Feature | Description | Data Type |
|---|---|---|
| Member_ID | Unique member identifier | Identifier |
| Books_Borrowed_Per_Month | Number of books borrowed monthly | Numerical |
| Visits_Per_Month | Number of monthly library visits | Numerical |
| Late_Returns | Number of late book returns | Numerical |
| E_Resource_Hours | Hours spent using digital resources | Numerical |

## Dataset Characteristics

- Approximately 350 records.
- Four numerical clustering features.
- One member identifier column.
- Synthetic data generated for educational purposes.

**Note:** Member_ID is used to identify records and is not included as a clustering feature.

**Dataset file:** `dataset/library_members.csv`

# 5. Machine Learning Concepts Used

## 5.1 Unsupervised Learning

Unsupervised Learning is a Machine Learning approach in which a model discovers patterns in data without being provided with predefined output labels.

In this project, the algorithm is not told which student belongs to which category. Instead, it discovers groups based on similarities in library usage behaviour.

## 5.2 Clustering

Clustering is the process of dividing data points into groups called clusters.

Members with similar usage patterns are grouped together.

For example, students who frequently borrow books and visit the library may be grouped together.

## 5.3 Hierarchical Clustering

Hierarchical Clustering is an unsupervised learning technique that creates a hierarchy of clusters.

It represents the relationships between data points in a tree-like structure called a dendrogram.

Two main approaches are:

- **Agglomerative Clustering:** Bottom-up approach.
- **Divisive Clustering:** Top-down approach.

This project uses Agglomerative Hierarchical Clustering.

## 5.4 Agglomerative Clustering

Agglomerative Clustering starts by treating every data point as an individual cluster.

The algorithm repeatedly merges the closest clusters until the required clustering structure is obtained.

**Working steps:**

1. Treat every library member as an individual cluster.
2. Calculate distances between clusters.
3. Identify the closest clusters.
4. Merge the closest clusters according to the selected linkage method.
5. Recalculate distances between the newly formed clusters.
6. Repeat the merging process.
7. Obtain the required number of clusters.

## 5.5 Euclidean Distance

Euclidean Distance measures the straight-line distance between two points.

It is used to measure how different two library members are based on their numerical features.

For two points:

\[
P=(x_1,y_1), \quad Q=(x_2,y_2)
\]

The formula is:

\[
d(P,Q)=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}
\]

A smaller distance indicates greater similarity in the measured feature space.

## 5.6 Feature Scaling — StandardScaler

The dataset contains features measured on different scales.

For example, books borrowed and e-resource hours may have different numerical ranges.

StandardScaler transforms the features so that each has approximately:

- Mean = 0
- Standard deviation = 1

Formula:

\[
z=\frac{x-\mu}{\sigma}
\]

Where:

- \(x\) = Original value
- \(\mu\) = Mean
- \(\sigma\) = Standard deviation
- \(z\) = Standardized value

Scaling prevents features with larger numerical ranges from dominating distance calculations.

# 6. Linkage Methods

Linkage determines how the distance between two clusters is calculated.

The project compares three linkage methods.

## 6.1 Ward Linkage

Ward Linkage merges clusters by minimizing the increase in within-cluster variance.

It aims to create compact clusters with relatively similar members.

**Key characteristics:**

- Minimizes the increase in within-cluster sum of squares.
- Often produces compact groups.
- Useful when identifying relatively homogeneous groups.
- In Scikit-learn, Ward linkage requires Euclidean distance.

## 6.2 Complete Linkage

Complete Linkage calculates the distance between two clusters using the maximum distance between any pair of points belonging to different clusters.

Formula:

\[
D(A,B)=\max_{a\in A,b\in B}d(a,b)
\]

**Key characteristics:**

- Considers the farthest pair of points.
- Encourages compact and separated clusters.
- Can be sensitive to distant observations.

## 6.3 Average Linkage

Average Linkage calculates the average distance between all pairs of points belonging to two different clusters.

Formula:

\[
D(A,B)=\frac{1}{|A||B|}
\sum_{a\in A}\sum_{b\in B}d(a,b)
\]

**Key characteristics:**

- Uses average pairwise distance.
- Considers all cross-cluster point pairs.
- Provides a compromise between single and complete linkage behaviour.

## 6.4 Linkage Comparison

| Method | Distance Criterion | Main Characteristic |
|---|---|---|
| Ward | Increase in within-cluster variance | Compact clusters |
| Complete | Maximum pairwise distance | Controls maximum cluster spread |
| Average | Average pairwise distance | Considers overall pairwise distances |

The project compares the actual results of these methods to understand how the selected linkage affects cluster formation.

# 7. Dendrogram

A dendrogram is a tree-like diagram used to visualize hierarchical clustering.

It shows how individual data points or clusters are progressively merged.

**Important elements:**

- Leaves represent individual observations.
- Branches represent cluster combinations.
- Vertical merge heights represent the distance or linkage criterion at which clusters are joined.
- Cutting the dendrogram at a selected height can produce a chosen number of clusters.

The project generates dendrograms for:

1. Ward Linkage
2. Complete Linkage
3. Average Linkage

These visualizations help compare how different linkage methods form hierarchical groups.

# 8. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Jupyter Notebook | Machine Learning implementation and experimentation |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Scaling and hierarchical clustering |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| SciPy | Hierarchical clustering and dendrograms |
| Streamlit | Interactive web application |

# 9. Project Workflow

The project follows these steps:

1. Generate the synthetic library dataset.
2. Load the dataset using Pandas.
3. Inspect the dataset structure and numerical features.
4. Check missing values and duplicate records.
5. Select the four numerical features.
6. Apply StandardScaler.
7. Calculate hierarchical clustering using different linkage methods.
8. Generate dendrograms.
9. Assign cluster labels.
10. Calculate cluster sizes.
11. Calculate average feature values using Pandas GroupBy.
12. Compare the three linkage methods.
13. Visualize the results.
14. Present the results through the Streamlit application.

# 10. Application Features

The Streamlit application provides an interactive interface for exploring the complete project.

## Overview Dashboard

Displays the project introduction, dataset summary, and important clustering information.

## Dataset Explorer

Allows users to inspect library member records and explore dataset information.

## Exploratory Data Analysis

Provides distributions, feature relationships, correlation analysis, and other statistical visualizations.

## Clustering Studio

Allows users to select:

- Ward Linkage
- Complete Linkage
- Average Linkage

Users can also change the number of clusters and inspect the resulting groups.

## Visualization Gallery

Provides a dedicated collection of project graphs organized into categories:

- Dataset Distribution
- Feature Relationships
- Hierarchical Clustering
- Cluster Analysis
- Dimensionality Reduction

## Linkage Lab

Explains the three linkage methods and provides dendrogram comparisons.

## Cluster Profiles

Displays cluster sizes, average feature values, and group interpretations.

## Library Insights

Provides recommendations based on the observed member usage patterns.

## About Project

Contains project information, methodology, and implementation details.

# 11. Visualizations

The project includes the following visualizations:

| No. | Visualization | Purpose |
|---|---|---|
| 1 | Books Borrowed Distribution | Understand borrowing frequency |
| 2 | Monthly Visits Distribution | Analyze library visits |
| 3 | Late Returns Distribution | Understand late-return patterns |
| 4 | E-resource Hours Distribution | Analyze digital resource usage |
| 5 | Correlation Heatmap | Examine feature relationships |
| 6 | Books vs Visits Scatter Plot | Compare borrowing and visiting behaviour |
| 7 | Books vs E-resource Hours | Compare physical and digital resource usage |
| 8 | Feature Box Plots | Examine feature spread and outliers |
| 9 | Ward Dendrogram | Visualize Ward hierarchical merging |
| 10 | Complete Dendrogram | Visualize Complete hierarchical merging |
| 11 | Average Dendrogram | Visualize Average hierarchical merging |
| 12 | Cluster Size Comparison | Compare group sizes |
| 13 | Cluster Profile Comparison | Compare feature averages |
| 14 | PCA Cluster Visualization | Visualize clusters in reduced dimensions |
| 15 | Cluster Distribution | Examine cluster membership distribution |
| 16 | Member Usage Scatter Plot | Explore member usage patterns |

# 12. Cluster Analysis and Results

After clustering, each library member receives a cluster assignment.

The resulting groups are analyzed using Pandas GroupBy operations.

Example:

```python
cluster_profiles = df.groupby("Cluster").mean(numeric_only=True)
```

This calculates the average numerical feature values for each cluster.

The analysis includes:

- Number of members in each cluster.
- Average number of books borrowed.
- Average monthly visits.
- Average late returns.
- Average e-resource usage hours.

The three linkage methods are compared based on their resulting cluster sizes and feature profiles.

**Note:** Actual numerical findings should be taken from the generated project output files rather than assumed in advance.

# 13. Librarian Insights and Recommendations

The clustering results can help library administrators understand different member usage patterns.

Possible applications include:

- Identifying members who frequently borrow physical books.
- Understanding students with frequent library visits.
- Identifying patterns associated with late returns.
- Understanding digital resource usage.
- Planning library engagement programs.
- Improving allocation of physical and digital resources.

Recommendations should be based on the actual cluster profiles produced by the model.

# 14. Project Folder Structure

```text
Library_Member_Clustering/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   ├── generate_dataset.py
│   └── library_members.csv
│
├── notebooks/
│   └── library_clustering.ipynb
│
├── outputs/
│   ├── linkage_comparison.csv
│   ├── cluster_profiles.csv
│   ├── library_usage_report.md
│   └── visualizations/
│
├── screenshots/
│   ├── 01-overview-dashboard.png
│   ├── 02-dataset-explorer.png
│   ├── 03-exploratory-data-analysis.png
│   ├── 04-clustering-studio.png
│   ├── 05-visualization-gallery.png
│   ├── 06-linkage-lab.png
│   ├── 07-cluster-profiles.png
│   ├── 08-library-insights.png
│   └── 09-dark-theme.png
│
├── ML_Concepts_and_Code_Explanation.md
├── README.md
└── requirements.txt
```

# 15. Installation and Setup

## Prerequisites

Install the following:

- Python 3.x
- pip
- Git
- Jupyter Notebook

## Step 1: Clone the Repository

```bash
git clone https://github.com/bhuvishag07/Machine-Learning-Final-Project.git
```

## Step 2: Navigate to the Project

```bash
cd Machine-Learning-Final-Project
```

If the project folder is nested inside the repository, navigate to the folder containing `app/`, `dataset/`, and `notebooks/`.

## Step 3: Create a Virtual Environment

```bash
python3 -m venv .venv
```

## Step 4: Activate the Environment

For macOS and Linux:

```bash
source .venv/bin/activate
```

For Windows:

```bash
.venv\Scripts\activate
```

## Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

# 16. Running the Project

## Run the Jupyter Notebook

```bash
jupyter notebook notebooks/library_clustering.ipynb
```

Execute the notebook cells sequentially to inspect the dataset, preprocess features, perform clustering, and generate visualizations.

## Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

The application will open in your default browser.

If it does not open automatically, visit:

```text
http://localhost:8501
```

# 17. Output Files

The project generates and maintains the following outputs:

| File | Description |
|---|---|
| `library_members.csv` | Synthetic library member dataset |
| `linkage_comparison.csv` | Comparison of linkage methods |
| `cluster_profiles.csv` | Average feature values for clusters |
| `model_evaluation.csv` | 80:20 train-test evaluation metrics (`k = 2` to `6`) |
| `model_evaluation_report.md` | Detailed model evaluation methodology and results |
| `library_usage_report.md` | Librarian-oriented interpretation |
| `visualizations/` | Generated graphs and diagrams |

# 18. Limitations

- The dataset is synthetic and does not represent actual student records.
- Clustering results depend on the selected linkage method and number of clusters.
- Cluster labels represent groups, not predefined student categories.
- The results identify patterns but do not establish cause-and-effect relationships.
- Recommendations should be interpreted in the context of the generated dataset.

# 19. Conclusion

This project demonstrates how Unsupervised Machine Learning can be used to discover patterns in library member behaviour.

By applying Agglomerative Hierarchical Clustering, the project groups members based on borrowing frequency, library visits, late returns, and digital resource usage.

The implementation compares Ward, Complete, and Average linkage methods to understand how different merging criteria influence cluster formation.

The Jupyter Notebook demonstrates the Machine Learning workflow, while the Streamlit application provides an interactive environment for dataset exploration, clustering, visualization, and interpretation.

The project shows how data analysis and clustering techniques can support more informed library management decisions.

---

# 20. Application Screenshots

The following screenshots demonstrate the different sections of the Streamlit application.

## 20.1 Overview Dashboard

![Overview Dashboard](https://github.com/user-attachments/assets/bbefd83f-3350-4385-87f4-390038a176b4)

The dashboard introduces the project and presents important dataset and clustering information.

## 20.2 Dataset Explorer

![Dataset Explorer](https://github.com/user-attachments/assets/c470bdd6-0eb6-431e-ae3f-61dc79f29ab2)

Displays library member records, dataset structure, descriptive statistics, and data quality information.

## 20.3 Exploratory Data Analysis

![Exploratory Data Analysis](https://github.com/user-attachments/assets/f2e6efc1-8690-45e9-bcfb-76b05eaf3727)

Shows feature distributions, correlations, and relationships between library usage variables.

## 20.4 Clustering Studio

![Clustering Studio](https://github.com/user-attachments/assets/84cc4136-0e7d-4918-bf30-e8eeb530da9c)

Provides interactive linkage selection, cluster-count adjustment, and clustering results.

## 20.5 Visualization Gallery

![Visualization Gallery](https://github.com/user-attachments/assets/3ab6733e-df48-4f6e-a8e7-9bd759f6b620)

Displays the collection of graphs and diagrams generated throughout the project.

## 20.6 Linkage Lab

![Linkage Lab](https://github.com/user-attachments/assets/abc22f51-8d38-4c10-8aa0-002f3c1b184d)

Explains Ward, Complete, and Average linkage methods and compares their hierarchical structures.

## 20.7 Cluster Profiles

![Cluster Profiles](https://github.com/user-attachments/assets/d990a4a6-96d4-4480-a2ac-9c7af8297ec9)

Displays cluster sizes, feature averages, and usage-pattern interpretations.

## 20.8 Library Insights

![Library Insights](https://github.com/user-attachments/assets/b78d95d4-f008-45ee-96cb-42b6ddbe7ad6)

Presents librarian-oriented insights and recommendations based on the clustering results.

## 20.9 Midnight Blue Theme

![Midnight Blue Theme](https://github.com/user-attachments/assets/f4981738-b8bb-4679-ac10-cd9e7e3be6d4)

Demonstrates the application's alternate Midnight Blue theme.

---

# 21. Training, Testing & Model Evaluation

Because `AgglomerativeClustering` does not provide a native `.predict()` method for unseen data, the project uses an **80:20 train-test evaluation strategy** without data leakage:

1. Split the 350 members **80:20** (`280` training, `70` held-out testing, `random_state=42`).
2. Fit `StandardScaler` on the **training set only**, then transform both training and test sets.
3. Fit `AgglomerativeClustering` (`metric="euclidean"`) on the scaled training set.
4. Compute training cluster centroids in scaled space.
5. Assign held-out test members to their **nearest training-cluster centroid** using Euclidean distance (nearest-centroid assignment approximation).
6. Evaluate both splits using:
   - **Silhouette Score** (higher is better).
   - **Davies-Bouldin Index** (lower is better).
   - **Calinski-Harabasz Index** (higher is better).

## Actual Held-Out Test Set Results (`k = 3`, 70 Test Members)

| Linkage | Cluster Count | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |
|---|---:|---:|---:|---:|
| Ward | 3 | 0.5022 | 0.6752 | 73.80 |
| Complete | 3 | 0.5022 | 0.6752 | 73.80 |
| Average | 3 | 0.5022 | 0.6752 | 73.80 |

Across `k = 2` to `6`, `k = 4` achieves the highest test Silhouette score of `0.5604` and lowest Davies-Bouldin Index of `0.5656` for all three linkages, matching the four underlying member personas.

At `k = 5` and `k = 6`, Average and Complete outperform Ward on Silhouette and Davies-Bouldin scores.

Full metrics are saved in:

- `outputs/model_evaluation.csv`
- `outputs/model_evaluation_report.md`

# 22. Online Deployment — Streamlit Community Cloud

The project is deployed using **Streamlit Community Cloud**.

- **Main Entry Point:** `app/streamlit_app.py`
- **Dependencies:** Listed in `requirements.txt`
- **Repository:** `bhuvishag07/Machine-Learning-Final-Project`

### Live Application

https://machine-learning-final-project-a6sgyhfv4prnhzsptv7fey.streamlit.app/

The application can be accessed directly through the deployment link without installing the project locally.

---

# 23. Repository

**GitHub Repository:**

https://github.com/bhuvishag07/Machine-Learning-Final-Project

**Live Streamlit Application:**

https://machine-learning-final-project-a6sgyhfv4prnhzsptv7fey.streamlit.app/

---

**Academic Project — Machine Learning | Module VII: Unsupervised Learning**
## Student Details

- **Student Name:** Bhuvisha Gohil
- **Roll Number:** 150096725190
- **Case Study No.:** 101
- **Case Study Title:** Library Member Usage Groups with Selectable Linkage
```DIL0
