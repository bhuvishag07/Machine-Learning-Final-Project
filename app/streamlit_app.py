"""
Streamlit Application: Library Member Usage Group Explorer
----------------------------------------------------------
Multi-page Library Analytics & Hierarchical Clustering Dashboard
for Case Study 101 (Module VII - Unsupervised Learning | CO4).
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from evaluation import build_evaluation_dataframe, evaluate_train_test
from theme import apply_custom_css, get_theme, render_plotly_chart


FEATURE_COLUMNS = [
    "Books_Borrowed_Per_Month",
    "Visits_Per_Month",
    "Late_Returns",
    "E_Resource_Hours",
]

FEATURE_DESCRIPTIONS = {
    "Member_ID": "Unique library member identifier (LIB001 to LIB350).",
    "Books_Borrowed_Per_Month": "Number of physical books borrowed by the member in a month.",
    "Visits_Per_Month": "Number of physical visits to the college library per month.",
    "Late_Returns": "Number of times books were returned past the due date.",
    "E_Resource_Hours": "Monthly hours spent accessing e-journals, e-books, and digital databases.",
}

NAV_PAGES = [
    ("🏠 Overview Dashboard", "Overview Dashboard"),
    ("📂 Dataset Explorer", "Dataset Explorer"),
    ("📊 Exploratory Data Analysis", "Exploratory Data Analysis"),
    ("🎯 Clustering Studio", "Clustering Studio"),
    ("🖼️ Visualization Gallery", "Visualization Gallery"),
    ("🔬 Linkage Lab", "Linkage Lab"),
    ("📈 Model Evaluation", "Model Evaluation"),
    ("👥 Cluster Profiles", "Cluster Profiles"),
    ("💡 Library Insights", "Library Insights"),
    ("📘 About Project", "About Project"),
]

LINKAGE_DETAILS = {
    "ward": {
        "title": "Ward Linkage",
        "summary": "Merges the two clusters that cause the smallest increase in total within-cluster variance (SSE), forming compact, balanced clusters.",
        "formula": r"\Delta \text{SSE}(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \|\bar{a} - \bar{b}\|^2",
        "pros": "Forms compact, balanced, spherical clusters; resists chaining.",
        "cons": "Supports Euclidean distance only; biased toward equal-sized groups.",
        "suitability": "High — produces clean, balanced segments on the 350-member dataset.",
    },
    "complete": {
        "title": "Complete Linkage",
        "summary": "Uses the maximum Euclidean distance between any point in Cluster A and any point in Cluster B (farthest-neighbour rule).",
        "formula": r"D(A, B) = \max_{a \in A, \, b \in B} d(a, b)",
        "pros": "Produces tight clusters with bounded maximum diameter.",
        "cons": "Sensitive to distant points and outliers that stretch maximum distances.",
        "suitability": "Moderate-High — matches Ward at k=3 on this dataset.",
    },
    "average": {
        "title": "Average Linkage",
        "summary": "Uses the mean Euclidean distance across all pairs of points between Cluster A and Cluster B.",
        "formula": r"D(A, B) = \frac{1}{|A| \cdot |B|} \sum_{a \in A} \sum_{b \in B} d(a, b)",
        "pros": "Balances compactness and separation; less sensitive to single outliers.",
        "cons": "Can produce slightly uneven cluster sizes when densities vary.",
        "suitability": "Moderate-High — shifts 2 borderline members at k=3.",
    },
}


@st.cache_data
def load_dataset(csv_path):
    """Load the library members CSV file."""
    return pd.read_csv(csv_path)


def scale_features(df):
    """Standardise the four numerical usage features using StandardScaler."""
    return StandardScaler().fit_transform(df[FEATURE_COLUMNS])


def run_clustering(scaled_features, linkage_method, n_clusters):
    """Apply Agglomerative Clustering with Euclidean distance on scaled features."""
    model = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage_method, metric="euclidean")
    return model.fit_predict(scaled_features)


def compute_pca(scaled_features):
    """Project scaled 4D features into 2D using PCA."""
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(scaled_features), pca.explained_variance_ratio_


def interpret_cluster(row, overall_means):
    """Assign a dynamic usage persona, reason, and management action from cluster averages."""
    books, visits = row["Books_Borrowed_Per_Month"], row["Visits_Per_Month"]
    late, eresource = row["Late_Returns"], row["E_Resource_Hours"]
    avg_b, avg_v = overall_means["Books_Borrowed_Per_Month"], overall_means["Visits_Per_Month"]
    avg_l, avg_e = overall_means["Late_Returns"], overall_means["E_Resource_Hours"]

    if late >= avg_l * 1.4 and late >= 2.5:
        return (
            "Members with Frequent Late Returns",
            f"Elevated late returns ({late:.2f} vs overall {avg_l:.2f}), moderate borrowing ({books:.2f}) and visits ({visits:.2f}).",
            "Send automated SMS/email due-date reminders 48 hours ahead and simplify online renewals.",
        )
    if eresource >= avg_e * 1.3 and books <= avg_b:
        return (
            "Digital Resource Users",
            f"High e-resource hours ({eresource:.2f} vs overall {avg_e:.2f} hrs) with fewer physical books borrowed ({books:.2f}/month).",
            "Expand e-journal subscriptions, off-campus VPN access, and digital database guides.",
        )
    if books >= avg_b * 1.2 and visits >= avg_v * 1.2:
        return (
            "Frequent Borrowers & Regular Visitors",
            f"High physical borrowing ({books:.2f} vs overall {avg_b:.2f}) and frequent visits ({visits:.2f} vs overall {avg_v:.2f}).",
            "Stock multiple copies of core textbooks and reserve quiet reading room seating.",
        )
    if visits >= avg_v * 1.1:
        return (
            "Regular Library Visitors",
            f"Frequent visits ({visits:.2f}/month vs overall {avg_v:.2f}) with steady usage.",
            "Maintain comfortable study tables, power outlets, and quick reference desks.",
        )
    if books < avg_b * 0.8 and visits < avg_v * 0.8 and eresource < avg_e * 0.8:
        return (
            "Light / Occasional Users",
            f"Lower activity across borrowing ({books:.2f}), visits ({visits:.2f}), and e-resources ({eresource:.2f} hrs).",
            "Promote library orientation sessions and curated reading recommendations.",
        )
    return (
        "Balanced / Moderate Users",
        f"Steady usage across books ({books:.2f}), visits ({visits:.2f}), late returns ({late:.2f}), and e-resources ({eresource:.2f} hrs).",
        "Maintain balanced print and digital offerings and gather periodic feedback.",
    )


def build_linkage_comparison(df, scaled_features, n_clusters):
    """Compare Ward, Complete, and Average cluster sizes for the chosen n_clusters."""
    rows, labels_map = [], {}
    for method in ["Ward", "Complete", "Average"]:
        lbls = run_clustering(scaled_features, method.lower(), n_clusters)
        labels_map[method] = lbls
        counts = pd.Series(lbls).value_counts().sort_index()
        row = {"Linkage Method": method}
        for cid in range(n_clusters):
            row[f"Cluster {cid}"] = int(counts.get(cid, 0))
        row["Total Members"] = int(len(df))
        rows.append(row)
    return pd.DataFrame(rows), labels_map


def plot_histogram(df, column, nbins, title, color, theme, labels=None):
    """Create and render a theme-aware Plotly histogram."""
    fig = px.histogram(df, x=column, nbins=nbins, title=title, labels=labels, color_discrete_sequence=[color])
    render_plotly_chart(fig, theme)


def plot_correlation_heatmap(df, title, theme):
    """Create and render a theme-aware feature correlation heatmap."""
    corr = df[FEATURE_COLUMNS].corr().round(2)
    fig = px.imshow(corr, text_auto=True, aspect="auto", title=title, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    render_plotly_chart(fig, theme)
    return corr


def plot_cluster_profile_bar(cluster_profiles, title, theme):
    """Create and render a grouped bar chart of average feature values per cluster."""
    prof_melted = cluster_profiles[FEATURE_COLUMNS].reset_index().melt(
        id_vars="Cluster", var_name="Feature", value_name="Average Value"
    )
    prof_melted["Cluster"] = "Cluster " + prof_melted["Cluster"].astype(str)
    fig = px.bar(
        prof_melted, x="Feature", y="Average Value", color="Cluster",
        barmode="group", title=title, color_discrete_sequence=theme["palette"],
    )
    render_plotly_chart(fig, theme)


def render_dendrogram_matplotlib(scaled_features, linkage_method, theme, title):
    """Render a theme-aware truncated SciPy dendrogram."""
    z_matrix = scipy_linkage(scaled_features, method=linkage_method, metric="euclidean")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor(theme["card"])
    ax.set_facecolor(theme["card"])

    dendrogram(z_matrix, truncate_mode="lastp", p=30, leaf_rotation=45, leaf_font_size=8.5, show_contracted=True, ax=ax)
    ax.set_title(title, color=theme["text"], fontsize=12, fontweight="bold")
    ax.set_xlabel("Merged Cluster Index (Sample Count in Parentheses)", color=theme["text"])
    ax.set_ylabel(f"Euclidean Distance ({linkage_method.title()})", color=theme["text"])
    ax.tick_params(colors=theme["text"])
    for spine in ax.spines.values():
        spine.set_color(theme["border"])

    plt.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_top_bar(theme):
    """Top header banner with theme toggle button at top-right."""
    col_title, col_toggle = st.columns([11, 1.1])
    with col_title:
        st.markdown(
            f"""
            <div class="hero-banner">
                <span class="hero-badge">Case Study 101 • Module VII: Unsupervised Learning • CO4</span>
                <h2 style="margin:0;">Library Member Usage Group Explorer</h2>
                <p style="margin:0.35rem 0 0 0; color:{theme["muted"]};">
                    Hierarchical Clustering Analytics Dashboard • Active Theme: <b>{theme["name"]}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_toggle:
        current_mode = st.session_state.get("theme_mode", "light")
        icon = "🌙" if current_mode == "light" else "☀️"
        tip = "Switch to Midnight Blue (Dark Mode)" if current_mode == "light" else "Switch to Blush & Rose (Light Mode)"
        st.write("")
        if st.button(icon, key="theme_toggle_btn", help=tip, width="stretch"):
            st.session_state["theme_mode"] = "dark" if current_mode == "light" else "light"
            st.rerun()


def page_overview(df, cluster_profiles, selected_linkage_label, n_clusters, theme):
    """1. Overview Dashboard."""
    st.subheader("Overview Dashboard")
    st.markdown(
        "This dashboard analyses **350 college library members** across four monthly usage metrics "
        "using **Agglomerative Hierarchical Clustering** with selectable linkage methods."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Library Members", len(df))
    c2.metric("Clustering Features", len(FEATURE_COLUMNS))
    c3.metric("Linkage Methods", "Ward / Complete / Avg")
    c4.metric("Selected Clusters", f"{n_clusters} ({selected_linkage_label})")

    st.markdown("### Key Findings at a Glance")
    overall_means = df[FEATURE_COLUMNS].mean()
    cols = st.columns(min(len(cluster_profiles), 3))
    for idx, (cid, row) in enumerate(cluster_profiles.iterrows()):
        label, reason, _ = interpret_cluster(row, overall_means)
        with cols[idx % len(cols)]:
            st.markdown(
                f"""
                <div class="custom-card">
                    <h4>Cluster {cid}: {label}</h4>
                    <p><b>{int(row["Member_Count"])} members</b> ({row["Member_Count"]/len(df)*100:.1f}%)</p>
                    <p style="color:{theme["muted"]}; font-size:0.9rem;">{reason}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### Explore Dashboard Modules")
    shortcut_pages = [item for item in NAV_PAGES if item[1] != "Overview Dashboard"]
    for row_start in range(0, len(shortcut_pages), 3):
        row_cols = st.columns(3)
        for col, (label, page_name) in zip(row_cols, shortcut_pages[row_start : row_start + 3]):
            if col.button(label, key=f"overview_nav_{page_name}", width="stretch"):
                st.session_state["active_page"] = page_name
                st.rerun()


def page_dataset_explorer(df):
    """2. Dataset Explorer — 100 records by default with row selector."""
    st.subheader("Dataset Explorer")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Shape", f"{df.shape[0]} × {df.shape[1]}")
    c2.metric("Total Members", df.shape[0])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Duplicate Rows", int(df.duplicated().sum()))

    st.markdown("### Member Records Table")
    row_options = ["70 records", "100 records", "150 records", "200 records", "250 records", "All records"]
    selected_option = st.selectbox("Select number of records to display:", row_options, index=1)
    num_rows = len(df) if selected_option == "All records" else int(selected_option.split()[0])

    st.info(f"Showing {num_rows} of {len(df)} library members")
    st.dataframe(df.head(num_rows), width="stretch", height=440)

    t1, t2, t3 = st.tabs(["Column Information", "Missing & Duplicates", "Descriptive Statistics"])
    with t1:
        info_df = pd.DataFrame({
            "Feature": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null Count": df.notnull().sum().values,
            "Description": [FEATURE_DESCRIPTIONS.get(col, "") for col in df.columns],
        })
        st.dataframe(info_df, width="stretch")
    with t2:
        missing_df = pd.DataFrame({"Column": df.columns, "Missing Values": df.isnull().sum().values})
        st.dataframe(missing_df, width="stretch")
        st.success(f"Duplicate full rows: {df.duplicated().sum()} | Duplicate Member_IDs: {df['Member_ID'].duplicated().sum()}")
    with t3:
        st.dataframe(df[FEATURE_COLUMNS].describe().round(2), width="stretch")


def page_eda(df, theme):
    """3. Exploratory Data Analysis."""
    st.subheader("Exploratory Data Analysis (EDA)")
    st.markdown("Interactive distributions and feature relationships across all 350 library members.")

    col_a, col_b = st.columns(2)
    with col_a:
        plot_histogram(df, "Books_Borrowed_Per_Month", 16, "Books Borrowed Per Month", theme["palette"][0], theme)
        st.caption("Most members borrow either 1–4 books (digital/light users) or 8–13 books (frequent borrowers).")
        plot_histogram(df, "Late_Returns", 10, "Late Returns Distribution", theme["palette"][2], theme)
        st.caption("Most members have 0–2 late returns, while a distinct group has 3–9 late returns.")

    with col_b:
        plot_histogram(df, "Visits_Per_Month", 16, "Library Visits Per Month", theme["palette"][1], theme)
        st.caption("Physical visits peak around 2–5 visits/month and 11–17 visits/month.")
        plot_histogram(df, "E_Resource_Hours", 16, "E-Resource Hours Per Month", theme["palette"][3], theme)
        st.caption("A clear digital-first segment spends 15–30 hours/month on online resources.")

    corr = plot_correlation_heatmap(df, "Feature Correlation Heatmap", theme)
    st.caption(
        f"`Books_Borrowed_Per_Month` and `Visits_Per_Month` are strongly positively correlated "
        f"(r = {corr.loc['Books_Borrowed_Per_Month', 'Visits_Per_Month']:.2f}), whereas `E_Resource_Hours` "
        f"is negatively correlated with physical visits (r = {corr.loc['E_Resource_Hours', 'Visits_Per_Month']:.2f})."
    )


def page_clustering_studio(clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme):
    """4. Clustering Studio."""
    st.subheader("Clustering Studio")
    st.markdown(
        f"Active Model: **Agglomerative Clustering** | Linkage: **{selected_linkage_label}** | "
        f"Clusters: **{n_clusters}** (Labels `0` to `{n_clusters - 1}`)"
    )

    counts = clustered_df["Cluster"].value_counts().sort_index()
    bar_df = counts.rename("Member Count").to_frame()
    bar_df.index = [f"Cluster {cid}" for cid in bar_df.index]

    col_bar, col_share = st.columns([1.6, 1])
    with col_bar:
        st.markdown("#### Cluster Size Comparison (`st.bar_chart`)")
        st.bar_chart(bar_df, color=theme["primary"])

    with col_share:
        st.markdown("#### Group Percentage Distribution")
        pie_df = pd.DataFrame({"Cluster": [f"Cluster {cid}" for cid in counts.index], "Members": counts.values})
        fig_pie = px.pie(pie_df, names="Cluster", values="Members", hole=0.42, color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig_pie, theme)

    st.markdown("#### Cluster Profile Table (Pandas `groupby().mean()`)")
    st.dataframe(cluster_profiles, width="stretch")

    st.markdown("#### Cluster Assignments Preview (First 20 Members)")
    st.dataframe(clustered_df.head(20), width="stretch")

    st.markdown("#### Dynamic Cluster Interpretation")
    overall_means = clustered_df[FEATURE_COLUMNS].mean()
    for cid, row in cluster_profiles.iterrows():
        label, reason, action = interpret_cluster(row, overall_means)
        st.markdown(f"- **Cluster {cid} — {label}** (`{int(row['Member_Count'])}` members): {reason} *Action:* {action}")

    st.info(f"**Selected Linkage Explanation:** {LINKAGE_DETAILS[selected_linkage_label.lower()]['summary']}")


def page_visualization_gallery(df, scaled_features, clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme):
    """5. Visualization Gallery — Vertically scrollable 16-graph gallery."""
    st.subheader("Visualization Gallery (16 Machine Learning Graphs)")
    st.markdown("All 16 visualisations organised into five categories, dynamically styled for the active theme.")

    st.markdown("---\n### Category A: Dataset Distribution")
    c1, c2 = st.columns(2)
    with c1:
        plot_histogram(df, "Books_Borrowed_Per_Month", 16, "1. Books Borrowed Distribution", theme["palette"][0], theme, {"Books_Borrowed_Per_Month": "Books Borrowed / Month"})
        st.caption("**What it tells us:** Shows how many physical books members borrow monthly, helping librarians plan print textbook inventory.")
        plot_histogram(df, "Late_Returns", 10, "3. Late Returns Distribution", theme["palette"][2], theme, {"Late_Returns": "Late Returns"})
        st.caption("**What it tells us:** Reveals that while most members return books on time (0–2 late returns), a distinct subgroup accumulates 3–9 late returns.")
    with c2:
        plot_histogram(df, "Visits_Per_Month", 16, "2. Monthly Visits Distribution", theme["palette"][1], theme, {"Visits_Per_Month": "Library Visits / Month"})
        st.caption("**What it tells us:** Highlights low-visit members versus frequent physical visitors who need reading room seating.")
        plot_histogram(df, "E_Resource_Hours", 16, "4. E-Resource Hours Distribution", theme["palette"][3], theme, {"E_Resource_Hours": "E-Resource Hours / Month"})
        st.caption("**What it tells us:** Shows a large digital-first segment spending 15–30 hours/month on online databases and e-journals.")

    st.markdown("---\n### Category B: Feature Relationships")
    plot_correlation_heatmap(df, "5. Feature Correlation Heatmap", theme)
    st.caption("**What it tells us:** Quantifies linear relationships—books borrowed and visits move strongly together, while e-resource hours correlate negatively with physical visits.")

    c3, c4 = st.columns(2)
    with c3:
        fig6 = px.scatter(df, x="Visits_Per_Month", y="Books_Borrowed_Per_Month", title="6. Books Borrowed vs Monthly Visits", labels={"Visits_Per_Month": "Visits / Month", "Books_Borrowed_Per_Month": "Books Borrowed / Month"}, color_discrete_sequence=[theme["palette"][0]])
        render_plotly_chart(fig6, theme)
        st.caption("**What it tells us:** Confirms that frequent physical visitors consistently borrow more print books.")
    with c4:
        fig7 = px.scatter(df, x="E_Resource_Hours", y="Books_Borrowed_Per_Month", title="7. Books Borrowed vs E-Resource Hours", labels={"E_Resource_Hours": "E-Resource Hours / Month", "Books_Borrowed_Per_Month": "Books Borrowed / Month"}, color_discrete_sequence=[theme["palette"][1]])
        render_plotly_chart(fig7, theme)
        st.caption("**What it tells us:** Separates physical print borrowers (top-left) from digital-first researchers (bottom-right).")

    fig8 = px.box(df[FEATURE_COLUMNS].melt(var_name="Feature", value_name="Value"), x="Feature", y="Value", color="Feature", title="8. Feature Box Plots", color_discrete_sequence=theme["palette"])
    render_plotly_chart(fig8, theme)
    st.caption("**What it tells us:** Compares medians and spread across all 4 features, demonstrating why StandardScaler is needed before Euclidean clustering.")

    st.markdown("---\n### Category C: Hierarchical Clustering Dendrograms")
    for idx, (method, desc) in enumerate([
        ("ward", "Shows how Ward linkage merges clusters with minimal within-cluster variance growth, revealing 3 clear top-level branches."),
        ("complete", "Shows cluster merges based on maximum pairwise distance; higher vertical merge heights reflect sensitivity to farthest members."),
        ("average", "Shows cluster merges using mean pairwise distance, acting as a middle ground between Ward and Complete linkage."),
    ], start=9):
        render_dendrogram_matplotlib(scaled_features, method, theme, f"{idx}. {method.title()} Linkage Dendrogram (Truncated to Last 30 Clusters)")
        st.caption(f"**What it tells us:** {desc}")

    st.markdown("---\n### Category D: Cluster Analysis")
    comp_df, _ = build_linkage_comparison(df, scaled_features, n_clusters)
    comp_melted = comp_df.melt(id_vars="Linkage Method", value_vars=[f"Cluster {i}" for i in range(n_clusters)], var_name="Cluster", value_name="Members")
    fig12 = px.bar(comp_melted, x="Linkage Method", y="Members", color="Cluster", barmode="group", title=f"12. Cluster Size Comparison Bar Chart (k = {n_clusters})", color_discrete_sequence=theme["palette"])
    render_plotly_chart(fig12, theme)
    st.caption("**What it tells us:** Compares member counts per cluster across Ward, Complete, and Average linkage for the selected k.")

    plot_cluster_profile_bar(cluster_profiles, f"13. Cluster Profile Comparison ({selected_linkage_label})", theme)
    st.caption("**What it tells us:** Visualises each cluster's average books, visits, late returns, and e-resource hours side by side.")

    c5, c6 = st.columns(2)
    with c5:
        counts = clustered_df["Cluster"].value_counts().sort_index()
        pie_df = pd.DataFrame({"Cluster": [f"Cluster {cid}" for cid in counts.index], "Members": counts.values})
        fig14 = px.pie(pie_df, names="Cluster", values="Members", title=f"14. Cluster Distribution ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig14, theme)
        st.caption("**What it tells us:** Shows the exact percentage share of the 350 library members belonging to each cluster.")
    with c6:
        plot_df = clustered_df.copy()
        plot_df["Cluster"] = "Cluster " + plot_df["Cluster"].astype(str)
        fig15 = px.scatter(plot_df, x="Visits_Per_Month", y="E_Resource_Hours", color="Cluster", title=f"15. Member Usage Scatter Plot ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig15, theme)
        st.caption("**What it tells us:** Maps individual members across physical visits and digital hours, showing how clusters separate in practice.")

    st.markdown("---\n### Category E: Dimensionality Reduction (PCA)")
    pca_coords, var_ratio = compute_pca(scaled_features)
    pca_df = pd.DataFrame({
        "PC1": pca_coords[:, 0],
        "PC2": pca_coords[:, 1],
        "Cluster": "Cluster " + clustered_df["Cluster"].astype(str),
        "Member_ID": clustered_df["Member_ID"],
    })
    fig16 = px.scatter(
        pca_df, x="PC1", y="PC2", color="Cluster", hover_data=["Member_ID"],
        title=f"16. PCA Cluster Visualization ({selected_linkage_label}, k = {n_clusters})",
        labels={"PC1": f"PC1 ({var_ratio[0]*100:.1f}% variance)", "PC2": f"PC2 ({var_ratio[1]*100:.1f}% variance)"},
        color_discrete_sequence=theme["palette"],
    )
    render_plotly_chart(fig16, theme)
    st.caption(
        f"**What it tells us:** Projects all 4 scaled features into 2 dimensions retaining "
        f"{(var_ratio[0] + var_ratio[1]) * 100:.1f}% of total variance, confirming clean cluster separation."
    )


def page_linkage_lab(df, scaled_features, n_clusters, theme):
    """6. Linkage Lab — Complete beginner-friendly ML & linkage explanations."""
    st.subheader("Linkage Lab: Hierarchical Clustering & Linkage Methods")

    with st.expander("1–6. Machine Learning, Unsupervised Learning & Agglomerative Clustering", expanded=True):
        st.markdown(
            """
            1. **What is Machine Learning?** Teaching computers to learn patterns directly from data instead of hardcoding `if-else` rules.
            2. **Supervised vs Unsupervised Learning:** Supervised learning trains on labelled pairs `(X, y)`. Unsupervised learning works on unlabelled data (`X` only) to discover hidden groups.
            3. **What is Clustering?** Grouping data points so members in the same cluster are similar to each other and distinct from other clusters.
            4. **What is Hierarchical Clustering?** Builds a nested tree of clusters (dendrogram) without random centroid initialisation.
            5. **Agglomerative vs Divisive Clustering:** Agglomerative is **bottom-up** (starts with 350 individual clusters and merges); Divisive is **top-down** (starts with 1 cluster and splits).
            6. **How Agglomerative Clustering Works (7 Steps):** Treat each member as a cluster → compute Euclidean distances → merge the two closest clusters using the chosen linkage → recalculate distances → repeat until one root forms → cut at `k` clusters.
            """
        )

    with st.expander("7 & 12–14. Euclidean Distance, Selecting k & Feature Scaling (StandardScaler)", expanded=False):
        st.markdown(
            """
            - **Euclidean Distance:** Straight-line distance between two members across all 4 scaled features:
              $$d(P, Q) = \\sqrt{\\sum_{i=1}^{4} (p_i - q_i)^2}$$
            - **Selecting k:** Look for large vertical jumps in the dendrogram, or test `k = 2..8` in Clustering Studio.
            - **StandardScaler:** `E_Resource_Hours` ranges up to `35` while `Late_Returns` ranges up to `9`. `StandardScaler` transforms every feature to mean `0` and std `1` ($z = (x - \\mu)/\\sigma$) so all four features contribute fairly.
            """
        )

    st.markdown("### 8–10. Deep Dive: Ward, Complete & Average Linkage")
    lab_choice = st.selectbox("Inspect Linkage Formula & Details", ["Ward", "Complete", "Average"], index=0)
    info = LINKAGE_DETAILS[lab_choice.lower()]
    c1, c2 = st.columns([1.3, 1])
    with c1:
        st.markdown(f"#### {info['title']}")
        st.write(info["summary"])
        st.latex(info["formula"])
    with c2:
        st.markdown(
            f"""
            <div class="custom-card">
                <h4>Key Properties</h4>
                <p><b>Advantages:</b> {info["pros"]}</p>
                <p><b>Limitations:</b> {info["cons"]}</p>
                <p><b>Suitability:</b> {info["suitability"]}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 11. Dendrogram Comparison (Ward, Complete & Average)")
    d1, d2, d3 = st.tabs(["Ward Dendrogram", "Complete Dendrogram", "Average Dendrogram"])
    with d1:
        render_dendrogram_matplotlib(scaled_features, "ward", theme, "Ward Linkage Dendrogram (Truncated p=30)")
    with d2:
        render_dendrogram_matplotlib(scaled_features, "complete", theme, "Complete Linkage Dendrogram (Truncated p=30)")
    with d3:
        render_dendrogram_matplotlib(scaled_features, "average", theme, "Average Linkage Dendrogram (Truncated p=30)")

    st.markdown("### 15. Comparison Table & Actual Project Results")
    comp_summary = pd.DataFrame([
        {"Linkage Method": "Ward", "Distance / Merging Criterion": "Minimises within-cluster SSE", "Advantages": "Compact, balanced groups", "Limitations": "Euclidean distance only", "Suitability for Library Data": "High (160, 83, 107 at k=3)"},
        {"Linkage Method": "Complete", "Distance / Merging Criterion": "Maximum pairwise distance", "Advantages": "Tight cluster diameter", "Limitations": "Sensitive to outliers", "Suitability for Library Data": "High (160, 107, 83 at k=3)"},
        {"Linkage Method": "Average", "Distance / Merging Criterion": "Mean pairwise distance", "Advantages": "Balanced, robust to outliers", "Limitations": "Slightly uneven densities", "Suitability for Library Data": "High (160, 109, 81 at k=3)"},
    ])
    st.dataframe(comp_summary, width="stretch")

    st.markdown(f"#### Live Cluster Size Comparison on Dataset (k = {n_clusters})")
    comp_df, _ = build_linkage_comparison(df, scaled_features, n_clusters)
    st.dataframe(comp_df, width="stretch")


def page_model_evaluation(df, selected_linkage_label, n_clusters, theme):
    """7. Model Evaluation — 80:20 split, nearest-centroid test assignment, and metrics."""
    st.subheader("Model Training, Testing & Evaluation")

    with st.expander("80:20 Training & Testing Methodology (Nearest-Centroid Approximation)", expanded=True):
        st.markdown(
            """
            Because `AgglomerativeClustering` does **not** have a native `.predict()` method for unseen data:
            1. The 350 members are split **80:20** (`280` training, `70` held-out testing, `random_state=42`).
            2. `StandardScaler` is fit on the **training data only**, then applied to both splits to prevent data leakage.
            3. `AgglomerativeClustering` (`metric="euclidean"`) is fit on the scaled training set.
            4. Cluster centroids are computed from the training cluster assignments in scaled space.
            5. Held-out test members are assigned to their **nearest training-cluster centroid** using Euclidean distance.
            """
        )

    active_res = evaluate_train_test(df, FEATURE_COLUMNS, linkage_method=selected_linkage_label.lower(), n_clusters=n_clusters)
    train_m, test_m = active_res["train_metrics"], active_res["test_metrics"]

    st.markdown(f"### Live Metrics: {selected_linkage_label} Linkage (`k = {n_clusters}`)")
    if not train_m["valid"] or not test_m["valid"]:
        st.warning("Evaluation metrics require at least 2 clusters and fewer clusters than samples.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Test Silhouette Score (↑ better)", f"{test_m['silhouette']:.4f}", delta=f"Train: {train_m['silhouette']:.4f}")
        c2.metric("Test Davies-Bouldin (↓ better)", f"{test_m['davies_bouldin']:.4f}", delta=f"Train: {train_m['davies_bouldin']:.4f}")
        c3.metric("Test Calinski-Harabasz (↑ better)", f"{test_m['calinski_harabasz']:.2f}", delta=f"Train: {train_m['calinski_harabasz']:.2f}")

    st.markdown(f"### Linkage Comparison at `k = {n_clusters}` (Train 80% vs Test 20%)")
    k_eval_df = build_evaluation_dataframe(df, cluster_counts=(n_clusters,))
    st.dataframe(k_eval_df, width="stretch")

    test_only = k_eval_df[k_eval_df["Split"] == "Test (20% Nearest-Centroid)"]
    col_s, col_d = st.columns(2)
    with col_s:
        fig_sil = px.bar(test_only, x="Linkage", y="Silhouette_Score", color="Linkage", title=f"Held-Out Test Silhouette Score (k = {n_clusters})", color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig_sil, theme)
    with col_d:
        fig_db = px.bar(test_only, x="Linkage", y="Davies_Bouldin_Index", color="Linkage", title=f"Held-Out Test Davies-Bouldin Index (k = {n_clusters})", color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig_db, theme)

    st.markdown("### Evaluation Trend Across Cluster Counts (`k = 2` to `6`)")
    multi_eval = build_evaluation_dataframe(df, cluster_counts=(2, 3, 4, 5, 6))
    multi_test = multi_eval[multi_eval["Split"] == "Test (20% Nearest-Centroid)"]
    fig_trend = px.line(multi_test, x="Cluster_Count", y="Silhouette_Score", color="Linkage", markers=True, title="Held-Out Test Silhouette Score Across k = 2 to 6", color_discrete_sequence=theme["palette"])
    render_plotly_chart(fig_trend, theme)

    with st.expander("Metric Definitions & Nearest-Centroid Limitations"):
        st.markdown(
            """
            - **Silhouette Score (`-1` to `+1`, higher is better):** Cohesion vs separation from nearest neighbouring cluster.
            - **Davies-Bouldin Index (`>= 0`, lower is better):** Ratio of within-cluster scatter to between-cluster separation.
            - **Calinski-Harabasz Index (higher is better):** Ratio of between-cluster dispersion to within-cluster dispersion.
            - **Limitation:** Nearest-centroid assignment approximates spherical boundaries and is not a native hierarchical merge on test points.
            """
        )


def page_cluster_profiles(df, cluster_profiles, selected_linkage_label, theme):
    """8. Cluster Profiles — Table, Size Chart, Feature Comparison Chart & Interpretations."""
    st.subheader(f"Cluster Profiles ({selected_linkage_label} Linkage)")
    overall_means = df[FEATURE_COLUMNS].mean()

    profile_display = cluster_profiles.copy()
    profile_display["Percentage_Share (%)"] = (profile_display["Member_Count"] / len(df) * 100).round(1)
    profile_display["Usage_Persona"] = [interpret_cluster(row, overall_means)[0] for _, row in cluster_profiles.iterrows()]
    st.dataframe(profile_display, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        counts_df = pd.DataFrame({"Cluster": [f"Cluster {cid}" for cid in cluster_profiles.index], "Members": cluster_profiles["Member_Count"].values})
        fig_size = px.bar(counts_df, x="Cluster", y="Members", color="Cluster", title="Cluster Size Chart", color_discrete_sequence=theme["palette"])
        render_plotly_chart(fig_size, theme)
    with c2:
        plot_cluster_profile_bar(cluster_profiles, "Feature Comparison Chart", theme)

    st.markdown("#### Detailed Cluster Interpretations")
    for cid, row in cluster_profiles.iterrows():
        label, reason, action = interpret_cluster(row, overall_means)
        share = row["Member_Count"] / len(df) * 100
        with st.expander(f"Cluster {cid}: {label} — {int(row['Member_Count'])} members ({share:.1f}%)", expanded=True):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Avg Books/Month", f"{row['Books_Borrowed_Per_Month']:.2f}")
            m2.metric("Avg Visits/Month", f"{row['Visits_Per_Month']:.2f}")
            m3.metric("Avg Late Returns", f"{row['Late_Returns']:.2f}")
            m4.metric("Avg E-Resource Hrs", f"{row['E_Resource_Hours']:.2f}")
            st.write(f"**Interpretation:** {reason}")
            st.write(f"**Management Takeaway:** {action}")


def page_library_insights(df, cluster_profiles):
    """9. Library Insights and Recommendations."""
    st.subheader("Library Insights & Recommendations")
    overall_means = df[FEATURE_COLUMNS].mean()

    for cid, row in cluster_profiles.iterrows():
        label, reason, action = interpret_cluster(row, overall_means)
        st.markdown(
            f"""
            <div class="custom-card">
                <h4>Cluster {cid}: {label} ({int(row["Member_Count"])} members)</h4>
                <p><b>Observed Pattern:</b> {reason}</p>
                <p><b>Recommended Action:</b> {action}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_about_project():
    """10. About Project."""
    st.subheader("About Case Study 101")
    st.markdown(
        """
        <div class="custom-card">
            <h4>Library Member Usage Groups with Selectable Linkage</h4>
            <p><b>Student:</b> Bhuvisha Gohil | <b>Course:</b> B.Tech CSE (Second Year) | <b>Subject:</b> Machine Learning (Module VII – CO4)</p>
            <p><b>Problem Statement:</b> Analyse 350 college library members across Books Borrowed, Library Visits, Late Returns, and E-Resource Hours using Hierarchical Clustering with Ward, Complete, and Average linkage.</p>
            <p><b>Workflow:</b> Synthetic Data Generation → Preprocessing → StandardScaler → AgglomerativeClustering → Dendrograms & PCA → Cluster Profiling → Interactive Dashboard.</p>
            <p><b>Technologies:</b> Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Plotly, Streamlit, Jupyter Notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Library Member Usage Group Explorer",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Overview Dashboard"

    theme = get_theme()
    apply_custom_css(theme)

    project_root = Path(__file__).resolve().parent.parent
    dataset_path = project_root / "dataset" / "library_members.csv"
    if not dataset_path.exists():
        st.error(f"Dataset not found at `{dataset_path}`. Run `python dataset/generate_dataset.py` first.")
        st.stop()

    df = load_dataset(dataset_path)

    st.sidebar.title("📚 Navigation")
    nav_labels = [item[0] for item in NAV_PAGES]
    nav_values = [item[1] for item in NAV_PAGES]
    current_idx = nav_values.index(st.session_state["active_page"]) if st.session_state["active_page"] in nav_values else 0

    selected_nav = st.sidebar.radio("Go to Page", nav_labels, index=current_idx)
    st.session_state["active_page"] = nav_values[nav_labels.index(selected_nav)]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Clustering Controls")
    selected_linkage_label = st.sidebar.selectbox("Linkage Method", ["Ward", "Complete", "Average"], index=0)
    linkage_method = selected_linkage_label.lower()
    n_clusters = st.sidebar.slider("Number of Clusters", min_value=2, max_value=8, value=3)
    st.sidebar.caption(f"Active: **{selected_linkage_label}** linkage with **{n_clusters}** clusters.")

    scaled_features = scale_features(df)
    clustered_df = df.copy()
    clustered_df["Cluster"] = run_clustering(scaled_features, linkage_method, n_clusters)

    cluster_profiles = clustered_df.groupby("Cluster")[FEATURE_COLUMNS].mean().round(2)
    cluster_profiles["Member_Count"] = clustered_df["Cluster"].value_counts().sort_index()

    render_top_bar(theme)

    active = st.session_state["active_page"]
    if active == "Overview Dashboard":
        page_overview(df, cluster_profiles, selected_linkage_label, n_clusters, theme)
    elif active == "Dataset Explorer":
        page_dataset_explorer(df)
    elif active == "Exploratory Data Analysis":
        page_eda(df, theme)
    elif active == "Clustering Studio":
        page_clustering_studio(clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme)
    elif active == "Visualization Gallery":
        page_visualization_gallery(df, scaled_features, clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme)
    elif active == "Linkage Lab":
        page_linkage_lab(df, scaled_features, n_clusters, theme)
    elif active == "Model Evaluation":
        page_model_evaluation(df, selected_linkage_label, n_clusters, theme)
    elif active == "Cluster Profiles":
        page_cluster_profiles(df, cluster_profiles, selected_linkage_label, theme)
    elif active == "Library Insights":
        page_library_insights(df, cluster_profiles)
    elif active == "About Project":
        page_about_project()


if __name__ == "__main__":
    main()
