"""
Streamlit Application: Library Member Usage Group Explorer
----------------------------------------------------------
Polished multi-page Library Analytics & Hierarchical Clustering Dashboard
for Case Study 101 (Module VII - Unsupervised Learning | CO4).

Features:
- Dual coordinated themes: Blush & Rose (Light, default) and Midnight Blue (Dark)
- Icon-only top-right theme toggle preserved in session state
- 9 dedicated navigation pages
- Dataset Explorer with 100-record default & row selector (70 to All)
- Vertically scrollable 16-graph Visualization Gallery across 5 categories
- Educational Linkage Lab with all 3 dendrograms and 15 ML concepts
- Dynamic Agglomerative Clustering (Ward, Complete, Average; k = 2 to 8)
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
from theme import apply_custom_css, get_theme, style_plotly_figure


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
        "summary": (
            "Merges the two clusters that cause the smallest increase in total within-cluster "
            "variance (Sum of Squared Errors). Tends to form compact, balanced clusters."
        ),
        "formula": r"\Delta \text{SSE}(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \|\bar{a} - \bar{b}\|^2",
        "pros": "Forms compact, balanced, spherical clusters; resists chaining.",
        "cons": "Supports Euclidean distance only; biased toward equal-sized groups.",
        "suitability": "High — produces clean, balanced segments on the 350-member dataset.",
    },
    "complete": {
        "title": "Complete Linkage",
        "summary": (
            "Uses the maximum Euclidean distance between any point in Cluster A and any point in "
            "Cluster B (farthest-neighbour rule), creating tight-diameter clusters."
        ),
        "formula": r"D(A, B) = \max_{a \in A, \, b \in B} d(a, b)",
        "pros": "Produces tight clusters with bounded maximum diameter.",
        "cons": "Sensitive to distant points and outliers that stretch maximum distances.",
        "suitability": "Moderate-High — matches Ward at k=3 on this dataset.",
    },
    "average": {
        "title": "Average Linkage",
        "summary": (
            "Uses the mean Euclidean distance across all pairs of points between Cluster A and "
            "Cluster B, balancing between Ward variance minimisation and Complete linkage."
        ),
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
    scaler = StandardScaler()
    return scaler.fit_transform(df[FEATURE_COLUMNS])


def run_clustering(scaled_features, linkage_method, n_clusters):
    """Apply Agglomerative Clustering with Euclidean distance on scaled features."""
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method,
        metric="euclidean",
    )
    return model.fit_predict(scaled_features)


def compute_pca(scaled_features):
    """Project scaled 4D features into 2D using PCA."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled_features)
    return coords, pca.explained_variance_ratio_


def interpret_cluster(row, overall_means):
    """Assign a dynamic usage persona, reason, and management action from actual averages."""
    books = row["Books_Borrowed_Per_Month"]
    visits = row["Visits_Per_Month"]
    late = row["Late_Returns"]
    eresource = row["E_Resource_Hours"]

    avg_books = overall_means["Books_Borrowed_Per_Month"]
    avg_visits = overall_means["Visits_Per_Month"]
    avg_late = overall_means["Late_Returns"]
    avg_eresource = overall_means["E_Resource_Hours"]

    if late >= avg_late * 1.4 and late >= 2.5:
        label = "Members with Frequent Late Returns"
        reason = (
            f"Elevated late returns ({late:.2f} vs overall {avg_late:.2f}), "
            f"moderate borrowing ({books:.2f}) and visits ({visits:.2f})."
        )
        action = "Send automated SMS/email due-date reminders 48 hours ahead and simplify online renewals."
    elif eresource >= avg_eresource * 1.3 and books <= avg_books:
        label = "Digital Resource Users"
        reason = (
            f"High e-resource hours ({eresource:.2f} vs overall {avg_eresource:.2f} hrs) "
            f"with fewer physical books borrowed ({books:.2f}/month)."
        )
        action = "Expand e-journal subscriptions, off-campus VPN access, and digital database guides."
    elif books >= avg_books * 1.2 and visits >= avg_visits * 1.2:
        label = "Frequent Borrowers & Regular Visitors"
        reason = (
            f"High physical borrowing ({books:.2f} vs overall {avg_books:.2f}) "
            f"and frequent visits ({visits:.2f} vs overall {avg_visits:.2f})."
        )
        action = "Stock multiple copies of core textbooks and reserve quiet reading room seating."
    elif visits >= avg_visits * 1.1:
        label = "Regular Library Visitors"
        reason = f"Frequent visits ({visits:.2f}/month vs overall {avg_visits:.2f}) with steady usage."
        action = "Maintain comfortable study tables, power outlets, and quick reference desks."
    elif (
        books < avg_books * 0.8
        and visits < avg_visits * 0.8
        and eresource < avg_eresource * 0.8
    ):
        label = "Light / Occasional Users"
        reason = (
            f"Lower activity across borrowing ({books:.2f}), visits ({visits:.2f}), "
            f"and e-resources ({eresource:.2f} hrs)."
        )
        action = "Promote library orientation sessions and curated reading recommendations."
    else:
        label = "Balanced / Moderate Users"
        reason = (
            f"Steady usage across books ({books:.2f}), visits ({visits:.2f}), "
            f"late returns ({late:.2f}), and e-resources ({eresource:.2f} hrs)."
        )
        action = "Maintain balanced print and digital offerings and gather periodic feedback."

    return label, reason, action


def build_linkage_comparison(df, scaled_features, n_clusters):
    """Compare Ward, Complete, and Average cluster sizes for the chosen n_clusters."""
    rows = []
    labels_map = {}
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


def render_dendrogram_matplotlib(scaled_features, linkage_method, theme, title):
    """Render a theme-aware truncated SciPy dendrogram."""
    z_matrix = scipy_linkage(scaled_features, method=linkage_method, metric="euclidean")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    fig.patch.set_facecolor(theme["card"])
    ax.set_facecolor(theme["card"])

    dendrogram(
        z_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=45,
        leaf_font_size=8.5,
        show_contracted=True,
        ax=ax,
    )
    ax.set_title(title, color=theme["text"], fontsize=12, fontweight="bold")
    ax.set_xlabel("Merged Cluster Index (Sample Count in Parentheses)", color=theme["text"])
    ax.set_ylabel(f"Euclidean Distance ({linkage_method.title()})", color=theme["text"])
    ax.tick_params(colors=theme["text"])
    for spine in ax.spines.values():
        spine.set_color(theme["border"])

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_top_bar(theme):
    """Top navigation header with a subtle, icon-only theme toggle at top-right."""
    col_title, col_toggle = st.columns([11, 0.9])
    with col_title:
        st.markdown(
            f"""
            <div class="hero-banner">
                <span class="hero-badge">Case Study 101 • Module VII: Unsupervised Learning • CO4</span>
                <h2 style="margin:0;">Library Member Usage Group Explorer</h2>
                <p style="margin:0.35rem 0 0 0; color:{theme["muted"]};">
                    Hierarchical Clustering Analytics Dashboard
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_toggle:
        current_mode = st.session_state.get("theme_mode", "light")
        icon_only = "🌙" if current_mode == "light" else "☀️"
        st.write("")
        if st.button(icon_only, key="theme_toggle_btn"):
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

    st.markdown("### Quick Navigation")
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("🎯 Open Clustering Studio", use_container_width=True):
        st.session_state["active_page"] = "Clustering Studio"
        st.rerun()
    if q2.button("🖼️ Visualization Gallery", use_container_width=True):
        st.session_state["active_page"] = "Visualization Gallery"
        st.rerun()
    if q3.button("🔬 Open Linkage Lab", use_container_width=True):
        st.session_state["active_page"] = "Linkage Lab"
        st.rerun()
    if q4.button("💡 Library Insights", use_container_width=True):
        st.session_state["active_page"] = "Library Insights"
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

    if selected_option == "All records":
        num_rows = len(df)
    else:
        num_rows = int(selected_option.split()[0])

    st.info(f"Showing {num_rows} of {len(df)} library members")
    st.dataframe(df.head(num_rows), use_container_width=True, height=440)

    t1, t2, t3 = st.tabs(["Column Information", "Missing & Duplicates", "Descriptive Statistics"])
    with t1:
        info_df = pd.DataFrame({
            "Feature": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null Count": df.notnull().sum().values,
            "Description": [FEATURE_DESCRIPTIONS.get(col, "") for col in df.columns],
        })
        st.dataframe(info_df, use_container_width=True)
    with t2:
        missing_df = pd.DataFrame({
            "Column": df.columns,
            "Missing Values": df.isnull().sum().values,
        })
        st.dataframe(missing_df, use_container_width=True)
        st.success(f"Duplicate full rows: {df.duplicated().sum()} | Duplicate Member_IDs: {df['Member_ID'].duplicated().sum()}")
    with t3:
        st.dataframe(df[FEATURE_COLUMNS].describe().round(2), use_container_width=True)


def page_eda(df, theme):
    """3. Exploratory Data Analysis."""
    st.subheader("Exploratory Data Analysis (EDA)")
    st.markdown("Interactive distributions and feature relationships across all 350 library members.")

    col_a, col_b = st.columns(2)
    with col_a:
        fig1 = px.histogram(df, x="Books_Borrowed_Per_Month", nbins=16, title="Books Borrowed Per Month", color_discrete_sequence=[theme["palette"][0]])
        st.plotly_chart(style_plotly_figure(fig1, theme), use_container_width=True)
        st.caption("Most members borrow either 1–4 books (digital/light users) or 8–13 books (frequent borrowers).")

        fig3 = px.histogram(df, x="Late_Returns", nbins=10, title="Late Returns Distribution", color_discrete_sequence=[theme["palette"][2]])
        st.plotly_chart(style_plotly_figure(fig3, theme), use_container_width=True)
        st.caption("Most members have 0–2 late returns, while a distinct group has 3–9 late returns.")

    with col_b:
        fig2 = px.histogram(df, x="Visits_Per_Month", nbins=16, title="Library Visits Per Month", color_discrete_sequence=[theme["palette"][1]])
        st.plotly_chart(style_plotly_figure(fig2, theme), use_container_width=True)
        st.caption("Physical visits peak around 2–5 visits/month and 11–17 visits/month.")

        fig4 = px.histogram(df, x="E_Resource_Hours", nbins=16, title="E-Resource Hours Per Month", color_discrete_sequence=[theme["palette"][3]])
        st.plotly_chart(style_plotly_figure(fig4, theme), use_container_width=True)
        st.caption("A clear digital-first segment spends 15–30 hours/month on online resources.")

    corr = df[FEATURE_COLUMNS].corr().round(2)
    fig_heat = px.imshow(corr, text_auto=True, aspect="auto", title="Feature Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(style_plotly_figure(fig_heat, theme), use_container_width=True)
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
        st.bar_chart(bar_df)

    with col_share:
        st.markdown("#### Group Percentage Distribution")
        pie_df = pd.DataFrame({
            "Cluster": [f"Cluster {cid}" for cid in counts.index],
            "Members": counts.values,
        })
        fig_pie = px.pie(pie_df, names="Cluster", values="Members", hole=0.42, color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_pie, theme), use_container_width=True)

    st.markdown("#### Cluster Profile Table (Pandas `groupby().mean()`)")
    st.dataframe(cluster_profiles, use_container_width=True)

    st.markdown("#### Cluster Assignments Preview (First 20 Members)")
    st.dataframe(clustered_df.head(20), use_container_width=True)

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

    # Category A: Dataset Distribution (Graphs 1-4)
    st.markdown("---")
    st.markdown("### Category A: Dataset Distribution")
    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.histogram(df, x="Books_Borrowed_Per_Month", nbins=16, title="1. Books Borrowed Distribution", labels={"Books_Borrowed_Per_Month": "Books Borrowed / Month"}, color_discrete_sequence=[theme["palette"][0]])
        st.plotly_chart(style_plotly_figure(fig1, theme), use_container_width=True)
        st.caption("**What it tells us:** Shows how many physical books members borrow monthly, helping librarians plan print textbook inventory.")

        fig3 = px.histogram(df, x="Late_Returns", nbins=10, title="3. Late Returns Distribution", labels={"Late_Returns": "Late Returns"}, color_discrete_sequence=[theme["palette"][2]])
        st.plotly_chart(style_plotly_figure(fig3, theme), use_container_width=True)
        st.caption("**What it tells us:** Reveals that while most members return books on time (0–2 late returns), a distinct subgroup accumulates 3–9 late returns.")

    with c2:
        fig2 = px.histogram(df, x="Visits_Per_Month", nbins=16, title="2. Monthly Visits Distribution", labels={"Visits_Per_Month": "Library Visits / Month"}, color_discrete_sequence=[theme["palette"][1]])
        st.plotly_chart(style_plotly_figure(fig2, theme), use_container_width=True)
        st.caption("**What it tells us:** Highlights low-visit members versus frequent physical visitors who need reading room seating.")

        fig4 = px.histogram(df, x="E_Resource_Hours", nbins=16, title="4. E-Resource Hours Distribution", labels={"E_Resource_Hours": "E-Resource Hours / Month"}, color_discrete_sequence=[theme["palette"][3]])
        st.plotly_chart(style_plotly_figure(fig4, theme), use_container_width=True)
        st.caption("**What it tells us:** Shows a large digital-first segment spending 15–30 hours/month on online databases and e-journals.")

    # Category B: Feature Relationships (Graphs 5-8)
    st.markdown("---")
    st.markdown("### Category B: Feature Relationships")
    corr = df[FEATURE_COLUMNS].corr().round(2)
    fig5 = px.imshow(corr, text_auto=True, aspect="auto", title="5. Feature Correlation Heatmap", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    st.plotly_chart(style_plotly_figure(fig5, theme), use_container_width=True)
    st.caption("**What it tells us:** Quantifies linear relationships—books borrowed and visits move strongly together, while e-resource hours correlate negatively with physical visits.")

    c3, c4 = st.columns(2)
    with c3:
        fig6 = px.scatter(df, x="Visits_Per_Month", y="Books_Borrowed_Per_Month", title="6. Books Borrowed vs Monthly Visits", labels={"Visits_Per_Month": "Visits / Month", "Books_Borrowed_Per_Month": "Books Borrowed / Month"}, color_discrete_sequence=[theme["palette"][0]])
        st.plotly_chart(style_plotly_figure(fig6, theme), use_container_width=True)
        st.caption("**What it tells us:** Confirms that frequent physical visitors consistently borrow more print books.")
    with c4:
        fig7 = px.scatter(df, x="E_Resource_Hours", y="Books_Borrowed_Per_Month", title="7. Books Borrowed vs E-Resource Hours", labels={"E_Resource_Hours": "E-Resource Hours / Month", "Books_Borrowed_Per_Month": "Books Borrowed / Month"}, color_discrete_sequence=[theme["palette"][1]])
        st.plotly_chart(style_plotly_figure(fig7, theme), use_container_width=True)
        st.caption("**What it tells us:** Separates physical print borrowers (top-left) from digital-first researchers (bottom-right).")

    fig8 = px.box(df[FEATURE_COLUMNS].melt(var_name="Feature", value_name="Value"), x="Feature", y="Value", color="Feature", title="8. Feature Box Plots", color_discrete_sequence=theme["palette"])
    st.plotly_chart(style_plotly_figure(fig8, theme), use_container_width=True)
    st.caption("**What it tells us:** Compares medians and spread across all 4 features, demonstrating why StandardScaler is needed before Euclidean clustering.")

    # Category C: Hierarchical Clustering Dendrograms (Graphs 9-11)
    st.markdown("---")
    st.markdown("### Category C: Hierarchical Clustering Dendrograms")
    render_dendrogram_matplotlib(scaled_features, "ward", theme, "9. Ward Linkage Dendrogram (Truncated to Last 30 Clusters)")
    st.caption("**What it tells us:** Shows how Ward linkage merges clusters with minimal within-cluster variance growth, revealing 3 clear top-level branches.")

    render_dendrogram_matplotlib(scaled_features, "complete", theme, "10. Complete Linkage Dendrogram (Truncated to Last 30 Clusters)")
    st.caption("**What it tells us:** Shows cluster merges based on maximum pairwise distance; higher vertical merge heights reflect sensitivity to farthest members.")

    render_dendrogram_matplotlib(scaled_features, "average", theme, "11. Average Linkage Dendrogram (Truncated to Last 30 Clusters)")
    st.caption("**What it tells us:** Shows cluster merges using mean pairwise distance, acting as a middle ground between Ward and Complete linkage.")

    # Category D: Cluster Analysis (Graphs 12-15)
    st.markdown("---")
    st.markdown("### Category D: Cluster Analysis")
    comp_df, _ = build_linkage_comparison(df, scaled_features, n_clusters)
    cluster_cols = [f"Cluster {i}" for i in range(n_clusters)]
    comp_melted = comp_df.melt(id_vars="Linkage Method", value_vars=cluster_cols, var_name="Cluster", value_name="Members")
    fig12 = px.bar(comp_melted, x="Linkage Method", y="Members", color="Cluster", barmode="group", title=f"12. Cluster Size Comparison Bar Chart (k = {n_clusters})", color_discrete_sequence=theme["palette"])
    st.plotly_chart(style_plotly_figure(fig12, theme), use_container_width=True)
    st.caption("**What it tells us:** Compares member counts per cluster across Ward, Complete, and Average linkage for the selected k.")

    prof_melted = cluster_profiles[FEATURE_COLUMNS].reset_index().melt(id_vars="Cluster", var_name="Feature", value_name="Average Value")
    prof_melted["Cluster"] = "Cluster " + prof_melted["Cluster"].astype(str)
    fig13 = px.bar(prof_melted, x="Feature", y="Average Value", color="Cluster", barmode="group", title=f"13. Cluster Profile Comparison ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
    st.plotly_chart(style_plotly_figure(fig13, theme), use_container_width=True)
    st.caption("**What it tells us:** Visualises each cluster's average books, visits, late returns, and e-resource hours side by side.")

    c5, c6 = st.columns(2)
    with c5:
        counts = clustered_df["Cluster"].value_counts().sort_index()
        pie_df = pd.DataFrame({"Cluster": [f"Cluster {cid}" for cid in counts.index], "Members": counts.values})
        fig14 = px.pie(pie_df, names="Cluster", values="Members", title=f"14. Cluster Distribution ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig14, theme), use_container_width=True)
        st.caption("**What it tells us:** Shows the exact percentage share of the 350 library members belonging to each cluster.")

    with c6:
        plot_df = clustered_df.copy()
        plot_df["Cluster"] = "Cluster " + plot_df["Cluster"].astype(str)
        fig15 = px.scatter(plot_df, x="Visits_Per_Month", y="E_Resource_Hours", color="Cluster", title=f"15. Member Usage Scatter Plot ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig15, theme), use_container_width=True)
        st.caption("**What it tells us:** Maps individual members across physical visits and digital hours, showing how clusters separate in practice.")

    # Category E: Dimensionality Reduction (Graph 16)
    st.markdown("---")
    st.markdown("### Category E: Dimensionality Reduction (PCA)")
    pca_coords, var_ratio = compute_pca(scaled_features)
    pca_df = pd.DataFrame({
        "PC1": pca_coords[:, 0],
        "PC2": pca_coords[:, 1],
        "Cluster": "Cluster " + clustered_df["Cluster"].astype(str),
        "Member_ID": clustered_df["Member_ID"],
    })
    fig16 = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        hover_data=["Member_ID"],
        title=f"16. PCA Cluster Visualization ({selected_linkage_label}, k = {n_clusters})",
        labels={"PC1": f"PC1 ({var_ratio[0]*100:.1f}% variance)", "PC2": f"PC2 ({var_ratio[1]*100:.1f}% variance)"},
        color_discrete_sequence=theme["palette"],
    )
    st.plotly_chart(style_plotly_figure(fig16, theme), use_container_width=True)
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
            6. **How Agglomerative Clustering Works (7 Steps):**
               - Step 1: Treat every library member (350) as an individual cluster.
               - Step 2: Calculate pairwise Euclidean distances between clusters.
               - Step 3: Identify the two closest clusters.
               - Step 4: Merge them according to the selected linkage method.
               - Step 5: Recalculate distances between the new cluster and remaining clusters.
               - Step 6: Repeat until the full hierarchy is formed.
               - Step 7: Cut the hierarchy at `k` clusters (`n_clusters`).
            """
        )

    with st.expander("7 & 12–14. Euclidean Distance, Selecting k & Feature Scaling (StandardScaler)", expanded=False):
        st.markdown(
            """
            - **Euclidean Distance:** Straight-line distance between two members across all 4 scaled features:
              $$d(P, Q) = \\sqrt{\\sum_{i=1}^{4} (p_i - q_i)^2}$$
            - **Selecting the Number of Clusters (k):** Look for large vertical jumps in the dendrogram, or test `k = 2..8` in Clustering Studio to see where groups remain meaningful.
            - **Why Feature Scaling Matters & StandardScaler:** `E_Resource_Hours` ranges up to `35` while `Late_Returns` ranges up to `9`. `StandardScaler` transforms every feature to mean `0` and std `1` ($z = (x - \\mu)/\\sigma$) so all four features contribute fairly to Euclidean distance.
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
    st.markdown(
        "Branches represent individual or merged clusters; vertical height shows the Euclidean distance at merge. "
        "Cutting horizontally across the tallest vertical gaps reveals natural cluster counts."
    )
    d1, d2, d3 = st.tabs(["Ward Dendrogram", "Complete Dendrogram", "Average Dendrogram"])
    with d1:
        render_dendrogram_matplotlib(scaled_features, "ward", theme, "Ward Linkage Dendrogram (Truncated p=30)")
    with d2:
        render_dendrogram_matplotlib(scaled_features, "complete", theme, "Complete Linkage Dendrogram (Truncated p=30)")
    with d3:
        render_dendrogram_matplotlib(scaled_features, "average", theme, "Average Linkage Dendrogram (Truncated p=30)")

    st.markdown("### 15. Comparison Table & Actual Project Results")
    comp_summary = pd.DataFrame([
        {
            "Linkage Method": "Ward",
            "Distance / Merging Criterion": "Minimises increase in within-cluster SSE",
            "Advantages": "Compact, balanced, spherical groups",
            "Limitations": "Euclidean distance only",
            "Typical Characteristics": "Evenly sized, well-separated clusters",
            "Suitability for Library Data": "High (160, 83, 107 at k=3)",
        },
        {
            "Linkage Method": "Complete",
            "Distance / Merging Criterion": "Maximum pairwise distance (farthest pair)",
            "Advantages": "Tight maximum cluster diameter",
            "Limitations": "Sensitive to outliers",
            "Typical Characteristics": "Compact diameter clusters",
            "Suitability for Library Data": "High (160, 107, 83 at k=3)",
        },
        {
            "Linkage Method": "Average",
            "Distance / Merging Criterion": "Mean distance of all cross-cluster pairs",
            "Advantages": "Balanced, robust to single outliers",
            "Limitations": "Slightly uneven when densities vary",
            "Typical Characteristics": "Intermediate compactness",
            "Suitability for Library Data": "High (160, 109, 81 at k=3)",
        },
    ])
    st.dataframe(comp_summary, use_container_width=True)

    st.markdown(f"#### Live Cluster Size Comparison on Dataset (k = {n_clusters})")
    comp_df, _ = build_linkage_comparison(df, scaled_features, n_clusters)
    st.dataframe(comp_df, use_container_width=True)
    st.info(
        "All three methods consistently identify the 160-member Digital Resource Users group at k=3. "
        "Ward and Complete match in group sizes (160, 107, 83), while Average shifts 2 borderline members "
        "between Frequent Borrowers (109) and Frequent Late Returns (81)."
    )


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

    active_res = evaluate_train_test(
        df,
        FEATURE_COLUMNS,
        linkage_method=selected_linkage_label.lower(),
        n_clusters=n_clusters,
    )
    train_m = active_res["train_metrics"]
    test_m = active_res["test_metrics"]

    st.markdown(f"### Live Metrics: {selected_linkage_label} Linkage (`k = {n_clusters}`)")
    if not train_m["valid"] or not test_m["valid"]:
        st.warning("Evaluation metrics require at least 2 clusters and fewer clusters than samples.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Test Silhouette Score (↑ better)",
            f"{test_m['silhouette']:.4f}",
            delta=f"Train: {train_m['silhouette']:.4f}",
        )
        c2.metric(
            "Test Davies-Bouldin (↓ better)",
            f"{test_m['davies_bouldin']:.4f}",
            delta=f"Train: {train_m['davies_bouldin']:.4f}",
        )
        c3.metric(
            "Test Calinski-Harabasz (↑ better)",
            f"{test_m['calinski_harabasz']:.2f}",
            delta=f"Train: {train_m['calinski_harabasz']:.2f}",
        )

    st.markdown(f"### Linkage Comparison at `k = {n_clusters}` (Train 80% vs Test 20%)")
    k_eval_df = build_evaluation_dataframe(df, cluster_counts=(n_clusters,))
    st.dataframe(k_eval_df, use_container_width=True)

    test_only = k_eval_df[k_eval_df["Split"] == "Test (20% Nearest-Centroid)"]
    col_s, col_d = st.columns(2)
    with col_s:
        fig_sil = px.bar(
            test_only,
            x="Linkage",
            y="Silhouette_Score",
            color="Linkage",
            title=f"Held-Out Test Silhouette Score (k = {n_clusters})",
            color_discrete_sequence=theme["palette"],
        )
        st.plotly_chart(style_plotly_figure(fig_sil, theme), use_container_width=True)
    with col_d:
        fig_db = px.bar(
            test_only,
            x="Linkage",
            y="Davies_Bouldin_Index",
            color="Linkage",
            title=f"Held-Out Test Davies-Bouldin Index (k = {n_clusters})",
            color_discrete_sequence=theme["palette"],
        )
        st.plotly_chart(style_plotly_figure(fig_db, theme), use_container_width=True)

    st.markdown("### Evaluation Trend Across Cluster Counts (`k = 2` to `6`)")
    multi_eval = build_evaluation_dataframe(df, cluster_counts=(2, 3, 4, 5, 6))
    multi_test = multi_eval[multi_eval["Split"] == "Test (20% Nearest-Centroid)"]
    fig_trend = px.line(
        multi_test,
        x="Cluster_Count",
        y="Silhouette_Score",
        color="Linkage",
        markers=True,
        title="Held-Out Test Silhouette Score Across k = 2 to 6",
        color_discrete_sequence=theme["palette"],
    )
    st.plotly_chart(style_plotly_figure(fig_trend, theme), use_container_width=True)

    with st.expander("Metric Definitions & Nearest-Centroid Limitations"):
        st.markdown(
            """
            - **Silhouette Score (`-1` to `+1`, higher is better):** Measures how close each member is to its own cluster compared to the nearest neighbouring cluster.
            - **Davies-Bouldin Index (`>= 0`, lower is better):** Ratio of within-cluster scatter to between-cluster separation.
            - **Calinski-Harabasz Index (higher is better):** Ratio of between-cluster dispersion to within-cluster dispersion.
            - **Limitation:** Nearest-centroid assignment approximates spherical decision boundaries around training clusters and is not a native hierarchical merge on test points.
            """
        )


def page_cluster_profiles(df, clustered_df, cluster_profiles, selected_linkage_label, theme):
    """7. Cluster Profiles — Table, Size Chart, Feature Comparison Chart & Interpretations."""
    st.subheader(f"Cluster Profiles ({selected_linkage_label} Linkage)")
    overall_means = df[FEATURE_COLUMNS].mean()

    profile_display = cluster_profiles.copy()
    profile_display["Percentage_Share (%)"] = (profile_display["Member_Count"] / len(df) * 100).round(1)
    profile_display["Usage_Persona"] = [
        interpret_cluster(row, overall_means)[0] for _, row in cluster_profiles.iterrows()
    ]
    st.dataframe(profile_display, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        counts_df = pd.DataFrame({
            "Cluster": [f"Cluster {cid}" for cid in cluster_profiles.index],
            "Members": cluster_profiles["Member_Count"].values,
        })
        fig_size = px.bar(counts_df, x="Cluster", y="Members", color="Cluster", title="Cluster Size Chart", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_size, theme), use_container_width=True)

    with c2:
        prof_melted = cluster_profiles[FEATURE_COLUMNS].reset_index().melt(id_vars="Cluster", var_name="Feature", value_name="Average Value")
        prof_melted["Cluster"] = "Cluster " + prof_melted["Cluster"].astype(str)
        fig_feat = px.bar(prof_melted, x="Feature", y="Average Value", color="Cluster", barmode="group", title="Feature Comparison Chart", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_feat, theme), use_container_width=True)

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
    """8. Library Insights and Recommendations."""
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
    """9. About Project."""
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
    st.set_page_config(page_title="Library Member Usage Group Explorer", layout="wide")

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

    st.sidebar.caption(
        f"Active: **{selected_linkage_label}** linkage with **{n_clusters}** clusters."
    )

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
        page_cluster_profiles(df, clustered_df, cluster_profiles, selected_linkage_label, theme)
    elif active == "Library Insights":
        page_library_insights(df, cluster_profiles)
    elif active == "About Project":
        page_about_project()


if __name__ == "__main__":
    main()
