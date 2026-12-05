"""
Streamlit Application: Library Member Usage Group Explorer
----------------------------------------------------------
Polished multi-page Library Analytics & Hierarchical Clustering Dashboard
for Case Study 101 (Module VII - Unsupervised Learning | CO4).

Features:
- Dual coordinated themes: Blush & Rose (Light, default) and Midnight Blue (Dark)
- 9 dedicated navigation pages with session-state persistence
- Interactive Plotly charts, SciPy dendrograms, and required st.bar_chart
- Dynamic Agglomerative Clustering (Ward, Complete, Average; k = 2 to 8)
"""

from pathlib import Path
import sys
import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, linkage as scipy_linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import streamlit as st

# Ensure local imports work regardless of launch directory
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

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
    ("👥 Cluster Profiles", "Cluster Profiles"),
    ("💡 Library Insights", "Library Insights"),
    ("📘 About Project", "About Project"),
]

LINKAGE_DETAILS = {
    "ward": {
        "title": "Ward Linkage",
        "summary": "Minimises the increase in total within-cluster variance (Sum of Squared Errors) when merging two clusters.",
        "formula": r"\Delta \text{SSE}(A, B) = \frac{|A| \cdot |B|}{|A| + |B|} \|\bar{a} - \bar{b}\|^2",
        "pros": "Forms compact, balanced, spherical clusters; resists chaining.",
        "cons": "Supports Euclidean distance only; biased toward equal-sized groups.",
    },
    "complete": {
        "title": "Complete Linkage",
        "summary": "Measures cluster distance as the maximum pairwise Euclidean distance between any member of Cluster A and Cluster B.",
        "formula": r"D(A, B) = \max_{a \in A, \, b \in B} d(a, b)",
        "pros": "Produces tight clusters with bounded maximum diameter.",
        "cons": "Sensitive to extreme outliers that stretch maximum distances.",
    },
    "average": {
        "title": "Average Linkage",
        "summary": "Measures cluster distance as the mean pairwise Euclidean distance across all pairs of members from Cluster A and Cluster B.",
        "formula": r"D(A, B) = \frac{1}{|A| \cdot |B|} \sum_{a \in A} \sum_{b \in B} d(a, b)",
        "pros": "Balances between Ward variance minimisation and Complete linkage; robust to single outliers.",
        "cons": "Can produce slightly uneven cluster sizes when densities vary.",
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
    fig, ax = plt.subplots(figsize=(10, 4.3))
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
    """Top navigation header with visible Light/Dark theme toggle."""
    col_title, col_toggle = st.columns([4, 1.3])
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
        btn_label = "🌙 Switch to Midnight Blue" if current_mode == "light" else "🌸 Switch to Blush & Rose"
        st.write("")
        if st.button(btn_label, use_container_width=True):
            st.session_state["theme_mode"] = "dark" if current_mode == "light" else "light"
            st.rerun()


def page_overview(df, clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme):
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
    """2. Dataset Explorer."""
    st.subheader("Dataset Explorer")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows (Members)", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric("Duplicate Rows", int(df.duplicated().sum()))

    t1, t2, t3, t4 = st.tabs(["First 5 Records", "Feature Info", "Descriptive Statistics", "Full Dataset Preview"])
    with t1:
        st.dataframe(df.head(5), use_container_width=True)
    with t2:
        info_df = pd.DataFrame({
            "Feature": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Missing": df.isnull().sum().values,
            "Description": [FEATURE_DESCRIPTIONS.get(col, "") for col in df.columns],
        })
        st.dataframe(info_df, use_container_width=True)
    with t3:
        st.dataframe(df[FEATURE_COLUMNS].describe().round(2), use_container_width=True)
    with t4:
        st.dataframe(df, use_container_width=True, height=340)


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

    st.markdown("#### Dynamic Cluster Interpretation")
    overall_means = clustered_df[FEATURE_COLUMNS].mean()
    for cid, row in cluster_profiles.iterrows():
        label, reason, action = interpret_cluster(row, overall_means)
        st.markdown(f"- **Cluster {cid} — {label}** (`{int(row['Member_Count'])}` members): {reason} *Action:* {action}")

    st.info(f"**Selected Linkage Explanation:** {LINKAGE_DETAILS[selected_linkage_label.lower()]['summary']}")


def page_visualization_gallery(df, scaled_features, clustered_df, cluster_profiles, selected_linkage_label, theme):
    """5. Visualization Gallery (Separate Dedicated Page)."""
    st.subheader("Visualization Gallery")
    st.markdown("Explore all 16 project visualisations organised into five analytical categories.")

    t_dist, t_rel, t_hier, t_clust, t_pca = st.tabs([
        "1. Data Distributions",
        "2. Feature Relationships",
        "3. Hierarchical Clustering",
        "4. Cluster Analysis",
        "5. PCA Visualizations",
    ])

    with t_dist:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(style_plotly_figure(px.histogram(df, x="Books_Borrowed_Per_Month", nbins=16, title="Books Borrowed Histogram", color_discrete_sequence=[theme["palette"][0]]), theme), use_container_width=True)
            st.plotly_chart(style_plotly_figure(px.histogram(df, x="Late_Returns", nbins=10, title="Late Returns Histogram", color_discrete_sequence=[theme["palette"][2]]), theme), use_container_width=True)
        with c2:
            st.plotly_chart(style_plotly_figure(px.histogram(df, x="Visits_Per_Month", nbins=16, title="Library Visits Histogram", color_discrete_sequence=[theme["palette"][1]]), theme), use_container_width=True)
            st.plotly_chart(style_plotly_figure(px.histogram(df, x="E_Resource_Hours", nbins=16, title="E-Resource Hours Histogram", color_discrete_sequence=[theme["palette"][3]]), theme), use_container_width=True)

    with t_rel:
        c1, c2 = st.columns(2)
        with c1:
            fig_bv = px.scatter(df, x="Visits_Per_Month", y="Books_Borrowed_Per_Month", title="Books Borrowed vs Library Visits", color_discrete_sequence=[theme["palette"][0]])
            st.plotly_chart(style_plotly_figure(fig_bv, theme), use_container_width=True)
        with c2:
            fig_be = px.scatter(df, x="E_Resource_Hours", y="Books_Borrowed_Per_Month", title="Books Borrowed vs E-Resource Hours", color_discrete_sequence=[theme["palette"][1]])
            st.plotly_chart(style_plotly_figure(fig_be, theme), use_container_width=True)
        fig_box = px.box(df[FEATURE_COLUMNS].melt(var_name="Feature", value_name="Value"), x="Feature", y="Value", color="Feature", title="Box Plots of Usage Features", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_box, theme), use_container_width=True)

    with t_hier:
        st.caption("Truncated dendrograms (last 30 merged clusters) on StandardScaler features.")
        render_dendrogram_matplotlib(scaled_features, "ward", theme, "Ward Linkage Dendrogram")
        render_dendrogram_matplotlib(scaled_features, "complete", theme, "Complete Linkage Dendrogram")
        render_dendrogram_matplotlib(scaled_features, "average", theme, "Average Linkage Dendrogram")

    with t_clust:
        prof_melted = cluster_profiles[FEATURE_COLUMNS].reset_index().melt(id_vars="Cluster", var_name="Feature", value_name="Average Value")
        prof_melted["Cluster"] = "Cluster " + prof_melted["Cluster"].astype(str)
        fig_prof = px.bar(prof_melted, x="Feature", y="Average Value", color="Cluster", barmode="group", title=f"Cluster Profile Comparison ({selected_linkage_label})", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_prof, theme), use_container_width=True)

        plot_df = clustered_df.copy()
        plot_df["Cluster"] = "Cluster " + plot_df["Cluster"].astype(str)
        fig_mem = px.scatter(plot_df, x="Visits_Per_Month", y="E_Resource_Hours", color="Cluster", title="Member Usage Distribution Across Clusters", color_discrete_sequence=theme["palette"])
        st.plotly_chart(style_plotly_figure(fig_mem, theme), use_container_width=True)

    with t_pca:
        pca_coords, var_ratio = compute_pca(scaled_features)
        pca_df = pd.DataFrame({
            "PC1": pca_coords[:, 0],
            "PC2": pca_coords[:, 1],
            "Cluster": "Cluster " + clustered_df["Cluster"].astype(str),
            "Member_ID": clustered_df["Member_ID"],
        })
        fig_pca = px.scatter(
            pca_df,
            x="PC1",
            y="PC2",
            color="Cluster",
            hover_data=["Member_ID"],
            title=f"2D PCA Cluster Scatter Plot ({selected_linkage_label})",
            labels={"PC1": f"PC1 ({var_ratio[0]*100:.1f}% var)", "PC2": f"PC2 ({var_ratio[1]*100:.1f}% var)"},
            color_discrete_sequence=theme["palette"],
        )
        st.plotly_chart(style_plotly_figure(fig_pca, theme), use_container_width=True)
        st.caption(f"PCA retains {(var_ratio[0] + var_ratio[1]) * 100:.1f}% of the 4D dataset variance in 2D.")


def page_linkage_lab(df, scaled_features, n_clusters, theme):
    """6. Linkage Lab (Separate Dedicated Page)."""
    st.subheader("Linkage Lab: Understanding Ward, Complete & Average Linkage")
    lab_choice = st.selectbox("Inspect Linkage Method in Detail", ["Ward", "Complete", "Average"], index=0)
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
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_dendrogram_matplotlib(scaled_features, lab_choice.lower(), theme, f"Live Dendrogram – {info['title']}")

    st.markdown(f"#### Fair Comparison Across All Three Methods (k = {n_clusters})")
    comp_df, _ = build_linkage_comparison(df, scaled_features, n_clusters)
    st.dataframe(comp_df, use_container_width=True)

    cluster_cols = [f"Cluster {i}" for i in range(n_clusters)]
    melted = comp_df.melt(id_vars="Linkage Method", value_vars=cluster_cols, var_name="Cluster", value_name="Members")
    fig_comp = px.bar(melted, x="Linkage Method", y="Members", color="Cluster", barmode="group", title=f"Cluster Sizes by Linkage Method (k = {n_clusters})", color_discrete_sequence=theme["palette"])
    st.plotly_chart(style_plotly_figure(fig_comp, theme), use_container_width=True)


def page_cluster_profiles(df, clustered_df, cluster_profiles, selected_linkage_label):
    """7. Cluster Profiles."""
    st.subheader(f"Cluster Profiles ({selected_linkage_label} Linkage)")
    overall_means = df[FEATURE_COLUMNS].mean()

    profile_display = cluster_profiles.copy()
    profile_display["Percentage_Share (%)"] = (profile_display["Member_Count"] / len(df) * 100).round(1)
    profile_display["Usage_Persona"] = [
        interpret_cluster(row, overall_means)[0] for _, row in cluster_profiles.iterrows()
    ]
    st.dataframe(profile_display, use_container_width=True)

    st.markdown("#### Detailed Profile Breakdown")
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


def page_library_insights(df, clustered_df, cluster_profiles):
    """8. Library Insights."""
    st.subheader("Library Management Insights & Recommendations")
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


def page_about_project(theme):
    """9. About Project."""
    st.subheader("About Case Study 101")
    st.markdown(
        f"""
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

    # Sidebar Navigation & Clustering Controls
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
        f"Active: **{selected_linkage_label}** linkage with **{n_clusters}** clusters. "
        f"{LINKAGE_DETAILS[linkage_method]['summary']}"
    )

    # Run scaling & clustering dynamically
    scaled_features = scale_features(df)
    clustered_df = df.copy()
    clustered_df["Cluster"] = run_clustering(scaled_features, linkage_method, n_clusters)

    cluster_profiles = clustered_df.groupby("Cluster")[FEATURE_COLUMNS].mean().round(2)
    cluster_profiles["Member_Count"] = clustered_df["Cluster"].value_counts().sort_index()

    render_top_bar(theme)

    active = st.session_state["active_page"]
    if active == "Overview Dashboard":
        page_overview(df, clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme)
    elif active == "Dataset Explorer":
        page_dataset_explorer(df)
    elif active == "Exploratory Data Analysis":
        page_eda(df, theme)
    elif active == "Clustering Studio":
        page_clustering_studio(clustered_df, cluster_profiles, selected_linkage_label, n_clusters, theme)
    elif active == "Visualization Gallery":
        page_visualization_gallery(df, scaled_features, clustered_df, cluster_profiles, selected_linkage_label, theme)
    elif active == "Linkage Lab":
        page_linkage_lab(df, scaled_features, n_clusters, theme)
    elif active == "Cluster Profiles":
        page_cluster_profiles(df, clustered_df, cluster_profiles, selected_linkage_label)
    elif active == "Library Insights":
        page_library_insights(df, clustered_df, cluster_profiles)
    elif active == "About Project":
        page_about_project(theme)


if __name__ == "__main__":
    main()
