"""
Model Training, Testing & Evaluation Module
-----------------------------------------
Implements an 80:20 train-test evaluation strategy for Agglomerative
Hierarchical Clustering without data leakage:
1. Split dataset 80:20 into training and testing sets.
2. Fit StandardScaler on training data only, then transform train and test.
3. Fit AgglomerativeClustering on scaled training data.
4. Compute training cluster centroids in scaled space.
5. Assign held-out test members to their nearest training-cluster centroid
   using Euclidean distance (nearest-centroid assignment approximation, since
   AgglomerativeClustering has no native predict() method).
6. Compute Silhouette Score, Davies-Bouldin Index, and Calinski-Harabasz Index.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FEATURE_COLUMNS = [
    "Books_Borrowed_Per_Month",
    "Visits_Per_Month",
    "Late_Returns",
    "E_Resource_Hours",
]


def safe_clustering_metrics(X_scaled, labels):
    """
    Compute Silhouette, Davies-Bouldin, and Calinski-Harabasz scores safely.
    Returns NaN values if the number of unique clusters is < 2 or >= n_samples.
    """
    n_samples = len(X_scaled)
    n_unique = len(np.unique(labels))

    if n_unique < 2 or n_unique >= n_samples:
        return {
            "silhouette": np.nan,
            "davies_bouldin": np.nan,
            "calinski_harabasz": np.nan,
            "valid": False,
        }

    return {
        "silhouette": round(float(silhouette_score(X_scaled, labels)), 4),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 4),
        "calinski_harabasz": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
        "valid": True,
    }


def evaluate_train_test(
    df,
    feature_columns=FEATURE_COLUMNS,
    linkage_method="ward",
    n_clusters=3,
    test_size=0.2,
    random_state=42,
):
    """
    Run 80:20 train-test evaluation for AgglomerativeClustering using
    nearest-centroid assignment for held-out test members.
    """
    X = df[feature_columns].copy()
    X_train, X_test = train_test_split(X, test_size=test_size, random_state=random_state)

    # Fit scaler on training data only to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Fit AgglomerativeClustering on training data
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric="euclidean",
    )
    train_labels = model.fit_predict(X_train_scaled)

    # Compute training centroids in scaled space
    cluster_ids = sorted(np.unique(train_labels))
    centroids = np.vstack([
        X_train_scaled[train_labels == cid].mean(axis=0) for cid in cluster_ids
    ])

    # Assign held-out test members to nearest training centroid (Euclidean distance)
    distances = cdist(X_test_scaled, centroids, metric="euclidean")
    nearest_indices = np.argmin(distances, axis=1)
    test_labels = np.array([cluster_ids[idx] for idx in nearest_indices])

    train_metrics = safe_clustering_metrics(X_train_scaled, train_labels)
    test_metrics = safe_clustering_metrics(X_test_scaled, test_labels)

    return {
        "linkage": linkage_method.title(),
        "n_clusters": n_clusters,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_labels": train_labels,
        "test_labels": test_labels,
    }


def build_evaluation_dataframe(df, cluster_counts=(2, 3, 4, 5, 6), random_state=42):
    """Evaluate Ward, Complete, and Average linkage across cluster counts."""
    rows = []
    for k in cluster_counts:
        for method in ["ward", "complete", "average"]:
            res = evaluate_train_test(
                df,
                FEATURE_COLUMNS,
                linkage_method=method,
                n_clusters=k,
                test_size=0.2,
                random_state=random_state,
            )
            rows.append({
                "Linkage": res["linkage"],
                "Cluster_Count": k,
                "Split": "Train (80%)",
                "Samples": res["train_size"],
                "Silhouette_Score": res["train_metrics"]["silhouette"],
                "Davies_Bouldin_Index": res["train_metrics"]["davies_bouldin"],
                "Calinski_Harabasz_Index": res["train_metrics"]["calinski_harabasz"],
            })
            rows.append({
                "Linkage": res["linkage"],
                "Cluster_Count": k,
                "Split": "Test (20% Nearest-Centroid)",
                "Samples": res["test_size"],
                "Silhouette_Score": res["test_metrics"]["silhouette"],
                "Davies_Bouldin_Index": res["test_metrics"]["davies_bouldin"],
                "Calinski_Harabasz_Index": res["test_metrics"]["calinski_harabasz"],
            })
    return pd.DataFrame(rows)


def generate_and_save_evaluation(project_root=None):
    """Compute evaluation results and save model_evaluation.csv & model_evaluation_report.md."""
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent

    dataset_path = project_root / "dataset" / "library_members.csv"
    outputs_dir = project_root / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    eval_df = build_evaluation_dataframe(df, cluster_counts=(2, 3, 4, 5, 6), random_state=42)

    csv_path = outputs_dir / "model_evaluation.csv"
    eval_df.to_csv(csv_path, index=False)

    # Filter k=3 results for the detailed comparison report
    k3_test = eval_df[(eval_df["Cluster_Count"] == 3) & (eval_df["Split"] == "Test (20% Nearest-Centroid)")]
    k3_train = eval_df[(eval_df["Cluster_Count"] == 3) & (eval_df["Split"] == "Train (80%)")]

    best_sil_row = k3_test.loc[k3_test["Silhouette_Score"].idxmax()]
    best_db_row = k3_test.loc[k3_test["Davies_Bouldin_Index"].idxmin()]
    best_ch_row = k3_test.loc[k3_test["Calinski_Harabasz_Index"].idxmax()]

    report_lines = [
        "# Model Training, Testing & Evaluation Report",
        "",
        "**Case Study 101:** Library Member Usage Groups with Selectable Linkage  ",
        "**Dataset:** `dataset/library_members.csv` (350 members, 4 numerical features)  ",
        "",
        "---",
        "",
        "## 1. Training and Testing Methodology",
        "Because `AgglomerativeClustering` is an unsupervised hierarchical algorithm without a native `.predict()` method, we use a **nearest-centroid assignment approximation** to evaluate unseen held-out data without data leakage:",
        "1. Split the 350 members **80:20** (`280` training, `70` testing, `random_state=42`).",
        "2. Fit `StandardScaler` on the **training data only**, then transform both training and test sets.",
        "3. Fit `AgglomerativeClustering` (`metric='euclidean'`) on the scaled training set for **Ward**, **Complete**, and **Average** linkage.",
        "4. Compute the centroid (mean vector) of each training cluster in scaled space.",
        "5. Assign each held-out test member to its nearest training centroid using Euclidean distance.",
        "6. Evaluate both training clusters and test assignments using **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index**.",
        "",
        "---",
        "",
        "## 2. Evaluation Results (`k = 3` Clusters)",
        "",
        "### Training Set (80% = 280 Members)",
        "| Linkage | Cluster Count | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for _, r in k3_train.iterrows():
        report_lines.append(
            f"| {r['Linkage']} | {int(r['Cluster_Count'])} | {r['Silhouette_Score']:.4f} | "
            f"{r['Davies_Bouldin_Index']:.4f} | {r['Calinski_Harabasz_Index']:.2f} |"
        )

    report_lines.extend([
        "",
        "### Held-Out Test Set (20% = 70 Members, Nearest-Centroid Assignment)",
        "| Linkage | Cluster Count | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    for _, r in k3_test.iterrows():
        report_lines.append(
            f"| {r['Linkage']} | {int(r['Cluster_Count'])} | {r['Silhouette_Score']:.4f} | "
            f"{r['Davies_Bouldin_Index']:.4f} | {r['Calinski_Harabasz_Index']:.2f} |"
        )

    report_lines.extend([
        "",
        "---",
        "",
        "## 3. Interpretation of Actual Metrics",
        "- **Silhouette Score** (range `-1` to `+1`, higher is better): Measures how well-separated and cohesive clusters are.",
        "- **Davies-Bouldin Index** (lower is better): Measures the average similarity ratio between each cluster and its most similar neighbour.",
        "- **Calinski-Harabasz Index** (higher is better): Ratio of between-cluster dispersion to within-cluster dispersion.",
        "",
        f"On the held-out test set at **k = 3**:",
        f"- Highest **Silhouette Score**: **{best_sil_row['Linkage']}** (`{best_sil_row['Silhouette_Score']:.4f}`)",
        f"- Lowest **Davies-Bouldin Index**: **{best_db_row['Linkage']}** (`{best_db_row['Davies_Bouldin_Index']:.4f}`)",
        f"- Highest **Calinski-Harabasz Index**: **{best_ch_row['Linkage']}** (`{best_ch_row['Calinski_Harabasz_Index']:.2f}`)",
        "",
        "---",
        "",
        "## 4. Limitations",
        "- **Nearest-Centroid Approximation:** Assigning test points to nearest centroids approximates spherical cluster boundaries and is not a native hierarchical merge.",
        "- **Unsupervised Setting:** Without ground-truth labels, internal metrics measure geometric separation rather than external classification accuracy.",
        "- **Dataset Scope:** Metrics reflect the 350 synthetic library members; real circulation logs may exhibit noisier boundaries.",
    ])

    report_path = outputs_dir / "model_evaluation_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return eval_df, csv_path, report_path


if __name__ == "__main__":
    eval_df, csv_path, report_path = generate_and_save_evaluation()
    print(f"Saved evaluation CSV: {csv_path}")
    print(f"Saved evaluation report: {report_path}")
    print(eval_df[eval_df["Cluster_Count"] == 3].to_string(index=False))
