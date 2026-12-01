from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    silhouette_samples,
    adjusted_rand_score
)


# Project settings

RANDOM_STATE = 42

AGE_COLUMNS = [
    "rate_0_4",
    "rate_5_9",
    "rate_10_14",
    "rate_15_19"
]

AGE_LABELS = [
    "0–4 years",
    "5–9 years",
    "10–14 years",
    "15–19 years"
]


# Load the dataset

def load_data():
    data_path = (
        Path(__file__).resolve().parent
        / "neuroblastoma_clean.csv"
    )

    return pd.read_csv(data_path)


# Select entries with all required rates

def get_complete_data(df, age_columns=AGE_COLUMNS):
    return (
        df.dropna(subset=age_columns)
        .copy()
        .reset_index(drop=True)
    )


# Prepare incidence representations

def prepare_features(
    df,
    representation="Absolute",
    age_columns=AGE_COLUMNS
):
    rates = df[age_columns].to_numpy(dtype=float)

    if not np.isfinite(rates).all():
        raise ValueError("Missing or invalid rates detected.")

    if (rates < 0).any():
        raise ValueError("Negative incidence rates detected.")

    if representation == "Absolute":
        return StandardScaler().fit_transform(rates)

    elif representation == "Relative":
        totals = rates.sum(axis=1, keepdims=True)

        if (totals <= 0).any():
            raise ValueError("Zero total incidence detected.")

        return rates / totals

    elif representation == "Original absolute":
        return rates

    elif representation == "Standardized relative":
        totals = rates.sum(axis=1, keepdims=True)

        if (totals <= 0).any():
            raise ValueError("Zero total incidence detected.")

        relative = rates / totals

        return StandardScaler().fit_transform(relative)

    else:
        raise ValueError("Unknown representation.")


# Principal component analysis

def run_pca(X):
    model = PCA(n_components=X.shape[1])
    components = model.fit_transform(X)

    return model, components


# Compare different numbers of clusters

def evaluate_clusters(X):
    results = []

    maximum_k = min(8, len(X) - 1)

    for k in range(2, maximum_k + 1):

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20
        )

        labels = model.fit_predict(X)

        unique_labels, counts = np.unique(
            labels,
            return_counts=True
        )

        if len(unique_labels) < 2:
            continue

        results.append({
            "Number of Clusters": k,
            "Inertia": model.inertia_,
            "Silhouette Score": silhouette_score(X, labels),
            "Smallest Cluster": counts.min(),
            "Largest Cluster": counts.max()
        })

    return pd.DataFrame(results)


# Fit the selected clustering model

def run_clustering(X, k):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=20
    )

    labels = model.fit_predict(X)

    return model, labels


# Calculate cluster profiles

def get_cluster_profiles(
    df,
    labels,
    representation="Absolute",
    age_columns=AGE_COLUMNS
):
    rates = df[age_columns].copy()

    if representation in [
        "Relative",
        "Standardized relative"
    ]:
        rates = rates.div(rates.sum(axis=1), axis=0) * 100

    rates["Cluster"] = labels

    return rates.groupby("Cluster").mean()


# Calculate individual silhouette scores

def get_failure_cases(X, labels, df):
    results = df.copy()

    results["Cluster"] = labels

    results["Silhouette Score"] = silhouette_samples(
        X,
        labels
    )

    return results.sort_values("Silhouette Score")


# Compare cluster membership

def compare_clusters(labels_a, labels_b):
    return adjusted_rand_score(labels_a, labels_b)


# Create datasets for Kuwait sensitivity analysis

def get_sensitivity_datasets(df):
    registry = df["registry"].str.upper()

    kuwait_mask = registry.str.startswith("KUWAIT")

    subgroup_mask = (
        kuwait_mask & (registry != "KUWAIT")
    )

    return {
        "All complete entries": df.copy(),
        "Kuwait overall only": df.loc[
            ~subgroup_mask
        ].copy(),
        "Without Kuwait": df.loc[
            ~kuwait_mask
        ].copy()
    }


# Evaluate the effect of removing Kuwait entries

def run_kuwait_sensitivity(df):
    results = []

    datasets = get_sensitivity_datasets(df)

    for scenario, dataset in datasets.items():

        for representation in ["Absolute", "Relative"]:

            X = prepare_features(
                dataset,
                representation
            )

            evaluation = evaluate_clusters(X)

            best = evaluation.loc[
                evaluation["Silhouette Score"].idxmax()
            ]

            pca_model, _ = run_pca(X)

            score_k2 = evaluation.loc[
                evaluation["Number of Clusters"] == 2,
                "Silhouette Score"
            ].iloc[0]

            results.append({
                "Scenario": scenario,
                "Representation": representation,
                "Number of Entries": len(dataset),
                "PC1 + PC2 (%)": (
                    pca_model.explained_variance_ratio_[:2].sum()
                    * 100
                ),
                "Best k": int(best["Number of Clusters"]),
                "Best Silhouette": best["Silhouette Score"],
                "Silhouette at k=2": score_k2,
                "Smallest Cluster": int(best["Smallest Cluster"]),
                "Largest Cluster": int(best["Largest Cluster"])
            })

    return pd.DataFrame(results)