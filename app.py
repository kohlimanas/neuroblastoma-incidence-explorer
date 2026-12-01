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

    st.info(
        "Interactive PCA and clustering tools "
        "will be added in the next development step."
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