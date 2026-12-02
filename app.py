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
    run_kuwait_sensitivity,
    test_seed_stability,
    test_subsample_stability,
    run_missingness_sensitivity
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

    st.write(
        "Examine clustering quality, sensitivity and stability. "
        "These are exploratory tests, not measures of clinical accuracy."
    )

    representations = ["Absolute", "Relative"]

    features = {
        r: prepare_features(complete, r)
        for r in representations
    }

    labels_by_rep = {
        r: run_clustering(features[r], 2)[1]
        for r in representations
    }

    st.header("1. Kuwait Sensitivity Analysis")

    st.write(
        "The Kuwait overall population and its two subgroups "
        "overlap. Removing them tests how strongly these unusual "
        "entries influence the results."
    )

    sensitivity = cached_sensitivity(complete)

    score_type = st.radio(
        "Comparison method",
        ["Silhouette at k=2", "Best Silhouette"],
        horizontal=True
    )

    plot_data = sensitivity.pivot(
        index="Scenario",
        columns="Representation",
        values=score_type
    ).reindex([
        "All complete entries",
        "Kuwait overall only",
        "Without Kuwait"
    ])

    fig, ax = plt.subplots(figsize=(10, 4.5))

    plot_data.plot.bar(
        ax=ax,
        rot=0,
        color=["#3274A1", "#D87928"]
    )

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", padding=3)

    ax.set(
        ylabel="Silhouette score",
        xlabel="",
        ylim=(0, 1)
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        sensitivity.round(4),
        hide_index=True
    )

    st.caption(
        "Models are refitted for each scenario. Best silhouette "
        "may compare different values of k; the fixed k=2 "
        "comparison holds the cluster count constant."
    )

    st.info(
        "Relative profiles retain a higher silhouette score "
        "after Kuwait is removed. This does not establish "
        "that relative clustering is better in every respect."
    )

    correlation_rows = []

    kuwait = complete["registry"].str.upper().str.startswith("KUWAIT")

    subgroup = kuwait & (
        complete["registry"].str.upper() != "KUWAIT"
    )

    for name, data in [
        ("All complete entries", complete),
        ("Kuwait overall only", complete.loc[~subgroup]),
        ("Without Kuwait", complete.loc[~kuwait])
    ]:

        correlation_rows.append({
            "Scenario": name,
            "Entries": len(data),
            "Pearson correlation (ages 10–14 and 15–19)":
                data["rate_10_14"].corr(data["rate_15_19"])
        })

    st.subheader("Correlation Sensitivity")

    st.dataframe(
        pd.DataFrame(correlation_rows).round(4),
        hide_index=True
    )

    st.divider()


    # Representation agreement

    st.header("2. Agreement Between Representations")

    ari = compare_clusters(
        labels_by_rep["Absolute"],
        labels_by_rep["Relative"]
    )

    st.metric(
        "Adjusted Rand Index (k=2)",
        f"{ari:.4f}"
    )

    st.dataframe(
        pd.crosstab(
            labels_by_rep["Absolute"],
            labels_by_rep["Relative"],
            rownames=["Absolute cluster"],
            colnames=["Relative cluster"],
            margins=True
        )
    )

    st.caption(
        "ARI equals 1 for identical partitions and is near 0 "
        "for chance-level agreement. Negative values are "
        "possible. Cluster numbers are arbitrary."
    )

    st.subheader("Effect of Scaling")

    scaling_rows = []
    scaling_labels = {}

    for r in [
        "Original absolute",
        "Absolute",
        "Relative",
        "Standardized relative"
    ]:

        X = prepare_features(complete, r)

        scores = evaluate_clusters(X)

        best = scores.loc[
            scores["Silhouette Score"].idxmax()
        ]

        k = int(best["Number of Clusters"])

        scaling_labels[r] = run_clustering(X, k)[1]

        scaling_rows.append({
            "Representation": r,
            "Best k": k,
            "Silhouette score": best["Silhouette Score"],
            "Smallest cluster": int(best["Smallest Cluster"]),
            "Largest cluster": int(best["Largest Cluster"])
        })

    st.dataframe(
        pd.DataFrame(scaling_rows).round(4),
        hide_index=True
    )

    st.subheader("Pairwise Cluster Agreement")

    scaling_ari = pd.DataFrame({
        a: {
            b: compare_clusters(la, lb)
            for b, lb in scaling_labels.items()
        }
        for a, la in scaling_labels.items()
    })

    st.dataframe(scaling_ari.round(4))

    st.caption(
        "Pairwise ARI compares the best tested partition "
        "for each representation. Silhouette scores use "
        "different feature spaces, so they are not directly "
        "equivalent measures of real-world validity."
    )

    st.divider()


    # Stability analysis

    st.header("3. Cluster Stability")

    @st.cache_data(show_spinner=False)
    def cached_stability(data):

        seeds = []
        samples = []

        for r in ["Absolute", "Relative"]:

            X = prepare_features(data, r)

            _, labels = run_clustering(X, 2)

            seed = test_seed_stability(
                X, 2, labels
            )

            sample = test_subsample_stability(
                data, r, 2, labels
            )

            seeds.append(
                seed.assign(Representation=r)
            )

            samples.append(
                sample.assign(Representation=r)
            )

        return (
            pd.concat(seeds, ignore_index=True),
            pd.concat(samples, ignore_index=True)
        )

    if st.button("Run stability tests"):

        st.session_state["show_stability"] = True

    if st.session_state.get("show_stability", False):

        with st.spinner("Running stability tests..."):

            seeds, samples = cached_stability(complete)

        for title, table in [
            ("Random seed stability (30 seeds)", seeds),
            ("Subsampling stability (100 repetitions)", samples)
        ]:

            st.subheader(title)

            summary = table.groupby(
                "Representation"
            )["Adjusted Rand Index"].agg([
                "mean", "median", "std", "min", "max"
            ])

            st.dataframe(summary.round(4))

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.boxplot(
            [
                samples.loc[
                    samples["Representation"] == r,
                    "Adjusted Rand Index"
                ].to_numpy()
                for r in representations
            ],
            tick_labels=representations
        )

        ax.set_ylabel("Adjusted Rand Index")

        ax.axhline(
            1,
            color="gray",
            linestyle="--"
        )

        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Each subsample contains 80% of entries without "
            "replacement. Models assign all original entries "
            "to clusters for comparison. This is not "
            "independent external validation."
        )

    else:

        st.info(
            "Run the tests to compare random initialization "
            "and subsampling stability for both two-cluster models."
        )

    st.divider()


    # Missingness sensitivity

    st.header("4. Missingness Sensitivity")

    st.write(
        "Use only ages 0–4, 5–9 and 10–14 to compare "
        "the complete entries with all registry entries, "
        "without imputing adolescent rates."
    )

    @st.cache_data
    def cached_missingness(data):

        return run_missingness_sensitivity(data)

    missingness, agreement = cached_missingness(df)

    plot_data = missingness.pivot(
        index="Scenario",
        columns="Representation",
        values="Silhouette at k=2"
    ).reindex([
        "Complete entries",
        "All entries"
    ])

    fig, ax = plt.subplots(figsize=(8, 4))

    plot_data.plot.bar(
        ax=ax,
        rot=0,
        color=["#3274A1", "#D87928"]
    )

    for bars in ax.containers:

        ax.bar_label(
            bars,
            fmt="%.3f",
            padding=3
        )

    ax.set(
        ylabel="Silhouette score",
        xlabel="",
        ylim=(0, 1)
    )

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        missingness.round(4),
        hide_index=True
    )

    st.subheader("Agreement Among Common Entries")

    st.dataframe(
        agreement.round(4),
        hide_index=True
    )

    st.caption(
        "ARI compares the best tested models on the common "
        "entries. This comparison addresses only the three "
        "younger age groups, not the missing adolescent "
        "rates themselves."
    )

    st.divider()


    # Failure-case analysis

    st.header("5. Failure Cases and Small Case Counts")

    r = st.radio(
        "Representation to investigate",
        representations,
        horizontal=True
    )

    failures = get_failure_cases(
        features[r],
        labels_by_rep[r],
        complete
    )

    scores = failures["Silhouette Score"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Negative scores",
        int((scores < 0).sum())
    )

    c2.metric(
        "Scores below 0.25",
        int((scores < 0.25).sum())
    )

    c3.metric(
        "Lowest score",
        f"{scores.min():.4f}"
    )

    st.subheader("Distribution of Individual Scores")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(
        scores,
        bins=15,
        color="#3274A1",
        edgecolor="white"
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--",
        label="Zero"
    )

    ax.axvline(
        0.25,
        color="#D87928",
        linestyle="--",
        label="Exploratory threshold"
    )

    ax.set(
        xlabel="Individual silhouette score",
        ylabel="Registry entries"
    )

    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "The 0.25 threshold is an exploratory choice, "
        "not a clinical standard."
    )

    st.subheader("Weakest Cluster Assignments")

    n = st.slider(
        "Number of weakest assignments to display",
        5, 20, 5
    )

    cols = [
        "registry_period",
        "cases_0_19",
        "Cluster",
        "Silhouette Score"
    ] + AGE_COLUMNS

    st.dataframe(
        failures[cols].head(n).round(4),
        hide_index=True
    )

    st.subheader("Reported Case Counts and Cluster Quality")

    threshold = st.slider(
        "Small case count threshold",
        5, 50, 20,
        step=5
    )

    failures["Case Count Group"] = np.where(
        failures["cases_0_19"] < threshold,
        f"Fewer than {threshold} cases",
        f"{threshold} or more cases"
    )

    case_summary = failures.groupby(
        "Case Count Group"
    ).agg(
        Registry_Entries=("registry", "size"),
        Median_Cases=("cases_0_19", "median"),
        Mean_Silhouette=("Silhouette Score", "mean")
    )

    st.dataframe(case_summary.round(4))

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.scatter(
        failures["cases_0_19"],
        scores,
        alpha=0.7,
        color="#3274A1"
    )

    ax.axvline(
        threshold,
        color="#D87928",
        linestyle="--",
        label="Selected threshold"
    )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set(
        xscale="symlog",
        xlabel="Reported cases, ages 0–19",
        ylabel="Individual silhouette score"
    )

    ax.legend()

    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.warning(
        "Case counts alone do not quantify uncertainty "
        "in incidence rates. These comparisons are "
        "descriptive and do not establish causation."
    )

    st.download_button(
        "Download failure-case results",
        data=failures.to_csv(index=False),
        file_name="neuroblastoma_failure_cases.csv",
        mime="text/csv"
    )


# Data and methods page

elif page == "Data & Methods":

    st.title("Data & Methods")

    st.header("1. Data Source")

    st.write(
        "International Agency for Research on Cancer (IARC), "
        "International Incidence of Childhood Cancer, "
        "Volume III, Table 8.12, Neuroblastoma and "
        "ganglioneuroblastoma, printed pages 514–515. "
        "The project uses a CSV transcribed from the published table."
    )

    st.markdown(
        "[Original IARC data source](https://iicc.iarc.fr/)"
    )

    st.caption(
        "Entries represent registry populations and reporting "
        "periods, not necessarily distinct countries. "
        "Rates are reported per million."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Registry entries", len(df))
    c2.metric("Variables", df.shape[1])
    c3.metric("Complete age profiles", len(complete))

    st.divider()

    st.header("2. Data Quality")

    quality = pd.DataFrame({
        "Missing values": df.isna().sum(),
        "Missing (%)": df.isna().mean() * 100
    })

    st.dataframe(quality.round(2))

    st.write(
        f"Exact duplicate rows: {df.duplicated().sum()}. "
        f"Entries excluded from four-age analysis: "
        f"{len(df) - len(complete)}."
    )

    st.write(
        "Missing adolescent rates are retained as missing, "
        "not replaced with zero. The three-age sensitivity "
        "analysis includes entries with available younger-age rates."
    )

    st.divider()

    st.header("3. Analytical Workflow")

    st.markdown("""
    1. Inspect the dataset and missingness; retain complete
       age profiles for the primary analysis.
    2. Compare standardized absolute rates and row-normalized
       relative profiles. Also test unscaled absolute and
       standardized relative representations.
    3. Apply PCA to summarize variation and visualize the
       first two components.
    4. Fit K-means on the full prepared feature space,
       testing k = 2–8 with 20 initializations and random state 42.
    5. Evaluate silhouette scores, cluster sizes, profiles,
       agreement, random seed stability, subsampling,
       Kuwait sensitivity, missingness sensitivity
       and individual silhouette scores.
    """)

    st.caption(
        "Relative profiles divide each rate by the sum of rates "
        "in that registry entry. They are not proportions of "
        "actual cancer cases. PCA is centered; the relative "
        "profiles are not standardized in the primary relative analysis."
    )

    st.divider()

    st.header("4. Limitations")

    st.markdown("""
    - Historical registry periods and population coverage differ.
    - Registry entries can overlap; the Kuwait sensitivity
      test does not remove all possible dependencies.
    - Complete-case selection excludes entries with missing
      adolescent rates and may introduce selection bias.
    - Rates based on small case counts may be uncertain;
      population denominators and rate uncertainty are not modeled.
    - Relative profiles sum to one, so their components are dependent.
    - Registry summaries are unweighted and are not global
      incidence estimates.
    - Clusters depend on preprocessing and model choices.
      No external validation or clinical prediction is performed.
    - The transcribed dataset has not been independently
      audited cell by cell.
    """)

    st.divider()

    st.header("5. Dataset Preview and Downloads")

    selection = st.radio(
        "Dataset",
        ["All entries", "Complete age profiles"],
        horizontal=True
    )

    data = df if selection == "All entries" else complete

    st.dataframe(
        data,
        hide_index=True
    )

    st.download_button(
        "Download selected dataset",
        data=data.to_csv(index=False),
        file_name="neuroblastoma_data.csv",
        mime="text/csv"
    )

    st.divider()

    st.header("6. Technical References")

    st.markdown("""
    - [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
    - [Principal component analysis](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
    - [K-means clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html)
    - [Silhouette score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html)
    - [Adjusted Rand Index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html)
    - [Project repository](https://github.com/kohlimanas/neuroblastoma-incidence-explorer)
    """)

    st.warning(
        "Educational and exploratory use only. "
        "This application does not provide clinical "
        "recommendations or individual cancer risk predictions."
    )
