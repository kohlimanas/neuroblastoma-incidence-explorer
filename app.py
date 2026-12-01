import runpy
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from analysis_utils import (
    AGE_COLUMNS,
    AGE_LABELS,
    load_data,
    get_complete_data,
    prepare_features,
    run_pca,
    evaluate_clusters,
    run_clustering,
    get_cluster_profiles,
    get_failure_cases,
    compare_clusters,
    run_kuwait_sensitivity
)


# Page configuration

st.set_page_config(
    page_title="Neuroblastoma Incidence Explorer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load and cache the dataset

@st.cache_data
def cached_data():
    return load_data()


@st.cache_data
def cached_sensitivity(data):
    return run_kuwait_sensitivity(data)


df = cached_data()
complete = get_complete_data(df)

youngest_highest = (
    complete["rate_0_4"]
    > complete[AGE_COLUMNS[1:]].max(axis=1)
)

missing_count = len(df) - len(complete)


# Sidebar navigation

st.sidebar.title("Incidence Explorer")

st.sidebar.caption(
    "Neuroblastoma and ganglioneuroblastoma"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Explore Incidence",
        "Discover Patterns",
        "Evaluate Results",
        "Data & Methods"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **CMSE 830 Final Project**

    Manas Kohli

    Michigan State University

    Fall 2026
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "Historical registry data for educational "
    "and exploratory analysis."
)

st.sidebar.markdown(
    "[Original data source](https://iicc.iarc.fr/)"
)


# Overview page

if page == "Overview":

    st.title("Neuroblastoma Incidence Explorer")

    st.subheader(
        "Discovering Age-Specific Patterns "
        "Across Cancer Registries"
    )

    st.write(
        "This application explores how reported "
        "neuroblastoma incidence rates differ across "
        "age groups and registry populations. It also "
        "examines how data preparation and unusual "
        "registry entries influence clustering results."
    )

    st.info(
        "This application is intended for students, "
        "researchers, and others interested in "
        "exploratory childhood cancer data analysis. "
        "It is not a clinical prediction tool."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Registry entries",
        len(df)
    )

    col2.metric(
        "Complete entries",
        len(complete)
    )

    col3.metric(
        "Missing adolescent rates",
        missing_count
    )

    col4.metric(
        "Youngest group highest",
        f"{youngest_highest.mean() * 100:.1f}%"
    )

    st.caption(
        "The youngest-group percentage is calculated "
        "using entries with all four age-specific rates."
    )

    st.divider()

    st.header("Research Questions")

    st.markdown(
        """
        1. How do neuroblastoma incidence rates differ
           across age groups?

        2. Can PCA and clustering identify meaningful
           patterns across registry populations?

        3. How does the choice between absolute incidence
           and relative age profiles affect the results?

        4. How sensitive are the findings to missing data,
           unusual entries, and analytical decisions?
        """
    )

    st.divider()

    st.header("Age-Specific Incidence Patterns")

    left, right = st.columns([2, 1])

    with left:

        fig, ax = plt.subplots(figsize=(8, 4))

        median_rates = complete[AGE_COLUMNS].median()

        bars = ax.bar(
            AGE_LABELS,
            median_rates,
            color=[
                "#3274A1",
                "#6095BD",
                "#91B5CF",
                "#BDD3E3"
            ]
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4
        )

        ax.set_ylabel(
            "Median incidence rate per million"
        )

        ax.set_xlabel("Age group")

        ax.set_ylim(
            0,
            median_rates.max() * 1.2
        )

        ax.spines[["top", "right"]].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Main Finding")

        st.write(
            f"The 0–4 age group has the strictly "
            f"highest incidence rate in "
            f"{int(youngest_highest.sum())} of "
            f"{len(complete)} complete registry entries."
        )

        st.write(
            "The youngest age group has a substantially "
            "higher median incidence rate than the "
            "older age groups."
        )

    st.caption(
        "These are unweighted registry-level medians, "
        "not global population incidence estimates."
    )

    st.divider()

    st.header("Why Validation Matters")

    sensitivity = cached_sensitivity(complete)

    sensitivity_plot = sensitivity.pivot(
        index="Scenario",
        columns="Representation",
        values="Silhouette at k=2"
    )

    sensitivity_plot = sensitivity_plot.reindex([
        "All complete entries",
        "Kuwait overall only",
        "Without Kuwait"
    ])

    left, right = st.columns([2, 1])

    with left:

        fig, ax = plt.subplots(figsize=(9, 4.5))

        sensitivity_plot.plot.bar(
            ax=ax,
            color=["#3274A1", "#D87928"],
            rot=0,
            width=0.7
        )

        for container in ax.containers:

            ax.bar_label(
                container,
                fmt="%.3f",
                padding=3,
                fontsize=9
            )

        ax.set_ylabel("Silhouette score")
        ax.set_xlabel("")
        ax.set_ylim(0, 1)

        ax.legend(title="Representation")

        ax.spines[["top", "right"]].set_visible(False)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Key Discovery")

        st.write(
            "The absolute incidence clustering score "
            "decreases substantially after removing "
            "the Kuwait entries."
        )

        st.write(
            "Relative profiles show a smaller decrease "
            "in silhouette score."
        )

        st.warning(
            "A high clustering score alone does not "
            "guarantee meaningful groups."
        )

    st.caption(
        "All scores in this comparison use two clusters. "
        "Models are refitted separately for each scenario."
    )

    st.divider()

    st.header("Explore the Application")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Explore Incidence")

        st.write(
            "Compare individual registry populations "
            "and examine age-specific incidence rates."
        )

        st.markdown("### Discover Patterns")

        st.write(
            "Explore PCA, clustering, and differences "
            "between incidence representations."
        )

    with col2:

        st.markdown("### Evaluate Results")

        st.write(
            "Investigate clustering quality, sensitivity, "
            "stability, and unusual registry entries."
        )

        st.markdown("### Data & Methods")

        st.write(
            "Review the dataset, analytical methods, "
            "missing values, and study limitations."
        )

    st.divider()

    st.caption(
        "Source: International Agency for Research "
        "on Cancer, International Incidence of "
        "Childhood Cancer, Volume III, Table 8.12."
    )


# Original registry exploration page

elif page == "Explore Incidence":

    runpy.run_path(
        str(
            Path(__file__).resolve().parent
            / "incidence_explorer.py"
        )
    )


# Discover patterns page

elif page == "Discover Patterns":

    st.title("Discover Patterns")

    st.write(
        "Explore how different ways of representing "
        "incidence rates affect PCA and clustering results."
    )

    st.caption(
        "This analysis uses registry entries with "
        "available rates for all four age groups."
    )

    representation = st.selectbox(
        "Choose an incidence representation",
        [
            "Absolute",
            "Relative",
            "Original absolute",
            "Standardized relative"
        ],
        format_func=lambda x: {
            "Absolute": "Standardized absolute incidence",
            "Relative": "Relative age profiles",
            "Original absolute": "Unscaled absolute incidence",
            "Standardized relative": "Standardized relative profiles"
        }[x]
    )

    descriptions = {
        "Absolute": (
            "Standardizes each age-specific incidence variable "
            "to give the variables comparable scales."
        ),
        "Relative": (
            "Divides each age-specific rate by the sum of "
            "the four rates within the same registry entry."
        ),
        "Original absolute": (
            "Uses the original incidence rates per million "
            "without standardization."
        ),
        "Standardized relative": (
            "Standardizes the relative age profiles "
            "before PCA and clustering."
        )
    }

    st.info(descriptions[representation])

    X = prepare_features(
        complete,
        representation
    )

    pca_model, components = run_pca(X)

    evaluation = evaluate_clusters(X)

    best = evaluation.loc[
        evaluation["Silhouette Score"].idxmax()
    ]

    best_k = int(best["Number of Clusters"])

    st.divider()

    # PCA analysis

    st.header("1. Principal Component Analysis")

    explained_variance = (
        pca_model.explained_variance_ratio_ * 100
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "PC1 explained variance",
        f"{explained_variance[0]:.2f}%"
    )

    col2.metric(
        "PC2 explained variance",
        f"{explained_variance[1]:.2f}%"
    )

    col3.metric(
        "Combined explained variance",
        f"{explained_variance[:2].sum():.2f}%"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Explained Variance")

        fig, ax = plt.subplots(figsize=(6, 4))

        component_names = [
            f"PC{i + 1}"
            for i in range(len(explained_variance))
        ]

        bars = ax.bar(
            component_names,
            explained_variance,
            color="#3274A1"
        )

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3
        )

        ax.set_ylabel("Explained variance (%)")
        ax.set_ylim(0, 100)

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("PCA Component Coefficients")

        loadings = pd.DataFrame(
            pca_model.components_[:2].T,
            index=AGE_LABELS,
            columns=["PC1", "PC2"]
        )

        fig, ax = plt.subplots(figsize=(6, 4))

        loadings.plot.bar(
            ax=ax,
            rot=0,
            color=["#3274A1", "#D87928"]
        )

        ax.axhline(
            0,
            color="black",
            linewidth=0.8
        )

        ax.set_ylabel("Component coefficient")

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "PCA summarizes variation in the selected "
        "representation. The component coefficients "
        "show how each age group contributes to "
        "the principal components."
    )

    st.divider()

    # Cluster selection

    st.header("2. Choosing the Number of Clusters")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.plot(
        evaluation["Number of Clusters"],
        evaluation["Silhouette Score"],
        marker="o",
        linewidth=2,
        color="#3274A1"
    )

    ax.scatter(
        best_k,
        best["Silhouette Score"],
        color="#D87928",
        s=100,
        label="Highest silhouette score",
        zorder=3
    )

    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Silhouette score")

    ax.set_xticks(
        evaluation["Number of Clusters"]
    )

    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.write(
        f"The highest silhouette score among the "
        f"tested values occurs at k = {best_k}."
    )

    k = st.select_slider(
        "Select the number of clusters",
        options=evaluation[
            "Number of Clusters"
        ].tolist(),
        value=best_k,
        key=f"cluster_selection_{representation}"
    )

    model, labels = run_clustering(X, k)

    selected_result = evaluation.loc[
        evaluation["Number of Clusters"] == k
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Silhouette score",
        f"{selected_result['Silhouette Score']:.4f}"
    )

    col2.metric(
        "Smallest cluster",
        int(selected_result["Smallest Cluster"])
    )

    col3.metric(
        "Largest cluster",
        int(selected_result["Largest Cluster"])
    )

    with st.expander("View all clustering scores"):

        st.dataframe(
            evaluation.round(4),
            hide_index=True
        )

    st.divider()

    # Cluster visualization

    st.header("3. Visualizing the Clusters")

    results = complete.copy()

    results["PC1"] = components[:, 0]
    results["PC2"] = components[:, 1]
    results["Cluster"] = labels

    selected_registry = st.selectbox(
        "Highlight a registry population",
        options=results["registry_period"].tolist(),
        index=None,
        placeholder="Choose a registry (optional)"
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    for cluster in sorted(np.unique(labels)):

        subset = results.loc[
            results["Cluster"] == cluster
        ]

        ax.scatter(
            subset["PC1"],
            subset["PC2"],
            label=f"Cluster {cluster} (n={len(subset)})",
            alpha=0.75,
            s=55
        )

    if selected_registry is not None:

        highlighted = results.loc[
            results["registry_period"] == selected_registry
        ].iloc[0]

        ax.scatter(
            highlighted["PC1"],
            highlighted["PC2"],
            facecolors="none",
            edgecolors="black",
            linewidths=2,
            s=250,
            zorder=5
        )

        ax.annotate(
            highlighted["registry"],
            (
                highlighted["PC1"],
                highlighted["PC2"]
            ),
            xytext=(8, 10),
            textcoords="offset points",
            fontsize=9
        )

    ax.set_xlabel(
        f"PC1 ({explained_variance[0]:.1f}%)"
    )

    ax.set_ylabel(
        f"PC2 ({explained_variance[1]:.1f}%)"
    )

    ax.legend()
    ax.grid(alpha=0.15)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Clustering is performed using all four "
        "prepared features, not just the two "
        "principal components displayed here."
    )

    st.divider()

    # Cluster profiles

    st.header("4. Understanding Cluster Profiles")

    profiles = get_cluster_profiles(
        complete,
        labels,
        representation
    )

    profiles.columns = AGE_LABELS

    fig, ax = plt.subplots(figsize=(10, 5))

    for cluster, row in profiles.iterrows():

        ax.plot(
            AGE_LABELS,
            row.to_numpy(),
            marker="o",
            linewidth=2,
            label=f"Cluster {cluster}"
        )

    if representation in [
        "Relative",
        "Standardized relative"
    ]:

        ax.set_ylabel(
            "Mean relative rate share (%)"
        )

        st.caption(
            "Relative rate shares are percentages of "
            "summed age-specific rates, not percentages "
            "of actual cancer cases."
        )

    else:

        ax.set_ylabel(
            "Mean incidence rate per million"
        )

    ax.set_xlabel("Age group")
    ax.legend()
    ax.grid(alpha=0.2)
    ax.set_ylim(bottom=0)

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        profiles.round(2)
    )

    st.divider()

    # Registry-level results

    st.header("5. Explore Cluster Membership")

    cluster_options = [
        "All clusters"
    ] + sorted(np.unique(labels).tolist())

    selected_cluster = st.selectbox(
        "Filter registry entries by cluster",
        options=cluster_options
    )

    display_results = get_failure_cases(
        X,
        labels,
        complete
    )

    if selected_cluster != "All clusters":

        display_results = display_results.loc[
            display_results["Cluster"]
            == selected_cluster
        ]

    display_columns = [
        "registry_period",
        "cases_0_19",
        "Cluster",
        "Silhouette Score"
    ] + AGE_COLUMNS

    display_results = display_results[
        display_columns
    ]

    st.dataframe(
        display_results.round(4),
        hide_index=True
    )

    st.download_button(
        "Download cluster results as CSV",
        data=display_results.to_csv(index=False),
        file_name="neuroblastoma_cluster_results.csv",
        mime="text/csv"
    )

    st.warning(
        "These clusters are exploratory statistical "
        "groupings. They do not represent confirmed "
        "clinical categories or individual cancer risk."
    )

# Evaluation page

elif page == "Evaluate Results":

    st.title("Evaluate Results")

    st.info(
        "Clustering validation and sensitivity tools "
        "will be added in the next development step."
    )


# Data and methods page

elif page == "Data & Methods":

    st.title("Data & Methods")

    st.info(
        "Detailed methodology and data quality tools "
        "will be added in the next development step."
    )