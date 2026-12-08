# Model Training, Testing & Evaluation Report

**Case Study 101:** Library Member Usage Groups with Selectable Linkage  
**Dataset:** `dataset/library_members.csv` (350 members, 4 numerical features)  

---

## 1. Training and Testing Methodology
Because `AgglomerativeClustering` is an unsupervised hierarchical algorithm without a native `.predict()` method, we use a **nearest-centroid assignment approximation** to evaluate unseen held-out data without data leakage:
1. Split the 350 members **80:20** (`280` training, `70` testing, `random_state=42`).
2. Fit `StandardScaler` on the **training data only**, then transform both training and test sets.
3. Fit `AgglomerativeClustering` (`metric='euclidean'`) on the scaled training set for **Ward**, **Complete**, and **Average** linkage.
4. Compute the centroid (mean vector) of each training cluster in scaled space.
5. Assign each held-out test member to its nearest training centroid using Euclidean distance.
6. Evaluate both training clusters and test assignments using **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Index**.

---

## 2. Evaluation Results (`k = 3` Clusters)

### Training Set (80% = 280 Members)
| Linkage | Cluster Count | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |
| :--- | :---: | :---: | :---: | :---: |
| Ward | 3 | 0.5153 | 0.7196 | 316.33 |
| Complete | 3 | 0.5153 | 0.7196 | 316.33 |
| Average | 3 | 0.5153 | 0.7196 | 316.33 |

### Held-Out Test Set (20% = 70 Members, Nearest-Centroid Assignment)
| Linkage | Cluster Count | Silhouette Score | Davies-Bouldin Index | Calinski-Harabasz Index |
| :--- | :---: | :---: | :---: | :---: |
| Ward | 3 | 0.5022 | 0.6752 | 73.80 |
| Complete | 3 | 0.5022 | 0.6752 | 73.80 |
| Average | 3 | 0.5022 | 0.6752 | 73.80 |

---

## 3. Interpretation of Actual Metrics
- **Silhouette Score** (range `-1` to `+1`, higher is better): Measures how well-separated and cohesive clusters are.
- **Davies-Bouldin Index** (lower is better): Measures the average similarity ratio between each cluster and its most similar neighbour.
- **Calinski-Harabasz Index** (higher is better): Ratio of between-cluster dispersion to within-cluster dispersion.

On the held-out test set at **k = 3**:
- Highest **Silhouette Score**: **Ward** (`0.5022`)
- Lowest **Davies-Bouldin Index**: **Ward** (`0.6752`)
- Highest **Calinski-Harabasz Index**: **Ward** (`73.80`)

---

## 4. Limitations
- **Nearest-Centroid Approximation:** Assigning test points to nearest centroids approximates spherical cluster boundaries and is not a native hierarchical merge.
- **Unsupervised Setting:** Without ground-truth labels, internal metrics measure geometric separation rather than external classification accuracy.
- **Dataset Scope:** Metrics reflect the 350 synthetic library members; real circulation logs may exhibit noisier boundaries.