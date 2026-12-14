# Neuroblastoma Incidence Explorer

## Discovering Age-Specific Patterns Across Cancer Registries

**Author:** Manas Kohli  
**Course:** CMSE 830 – Data Science for STEM  
**Institution:** Michigan State University  
**Semester:** Fall 2026  

## Live Application

[Launch the Neuroblastoma Incidence Explorer](https://neuroblastoma-incidence-explorer-ticdbyywhnemwmdsjy7z59.streamlit.app/)
---

## Project Overview

This project explores age-specific incidence patterns of neuroblastoma and ganglioneuroblastoma across cancer registry populations.

The application combines exploratory data analysis, Principal Component Analysis (PCA), K-means clustering, and sensitivity analysis to investigate how different analytical decisions influence the results.

The intended audience includes students, researchers, and individuals interested in childhood cancer epidemiology and exploratory data science.

This application is not a clinical prediction or diagnostic tool.

## Research Questions

1. How does neuroblastoma incidence differ across age groups?
2. Can PCA and clustering identify patterns across registry populations?
3. How does the choice of incidence representation affect clustering?
4. How sensitive are the results to missing data, unusual observations, scaling, and sampling?

## Data Source

International Agency for Research on Cancer (IARC).

International Incidence of Childhood Cancer, Volume III, Table 8.12: Neuroblastoma and ganglioneuroblastoma, printed pages 514–515.

Source: https://iicc.iarc.fr/

The dataset contains:

- 121 registry entries
- 16 variables
- 98 complete age-specific incidence profiles
- 23 entries with missing adolescent incidence rates

The four age groups are:

- 0–4 years
- 5–9 years
- 10–14 years
- 15–19 years

Incidence rates are reported per million.

Registry entries represent populations and reporting periods, not necessarily independent countries.

## Extension Beyond the Midterm Project

The midterm project focused on descriptive incidence patterns, registry comparisons, and age-specific visualizations.

The final project extends this work through:

- Principal Component Analysis
- K-means clustering
- Comparison of four incidence representations
- Cluster selection using silhouette scores
- Cluster membership and profile visualization
- Adjusted Rand Index comparisons
- Kuwait sensitivity analysis
- Scaling sensitivity analysis
- Random seed stability testing
- Repeated subsampling
- Missingness sensitivity analysis
- Individual silhouette and failure-case analysis
- Interactive analytical controls and CSV downloads

The original midterm version is preserved through the midterm-v1 Git tag.

## Analytical Methods

### Incidence Representations

Four representations are investigated:

1. Standardized absolute incidence
2. Relative age profiles
3. Unscaled absolute incidence
4. Standardized relative profiles

Relative profiles are calculated by dividing each age-specific rate by the sum of the available rates used in that analysis.

These values are relative rate shares, not proportions of actual cancer cases.

### Principal Component Analysis

PCA summarizes variation across age-specific incidence features.

The first two principal components are used for visualization.

### K-means Clustering

Clustering is performed on the full prepared feature space rather than only the first two principal components.

The analysis evaluates:

- Number of clusters from 2 to 8
- 20 initializations per model
- Silhouette scores
- Cluster sizes
- Cluster profiles

The primary models use random state 42.

### Evaluation and Validation

The evaluation includes:

- Comparison of cluster assignments using Adjusted Rand Index
- Removal of overlapping Kuwait registry populations
- Comparison of alternative scaling methods
- Stability across 30 random seeds
- Stability across 100 subsamples
- Sampling 80% of registry entries without replacement
- Variation of model random state across subsampling trials
- Missingness sensitivity using three younger age groups
- Individual silhouette scores
- Exploratory comparison of reported case counts

These are internal exploratory validation methods, not independent external validation.

## Key Results

### Age-Specific Incidence

The youngest age group has the strictly highest incidence rate in 95 of 98 complete registry entries (96.9%).

### PCA

| Representation | PC1 + PC2 Explained Variance |
|---|---:|
| Standardized absolute incidence | 83.53% |
| Relative age profiles | 95.51% |

### Clustering

| Representation | Best k | Silhouette Score |
|---|---:|---:|
| Unscaled absolute incidence | 3 | 0.5542 |
| Standardized absolute incidence | 2 | 0.7262 |
| Relative age profiles | 2 | 0.6268 |
| Standardized relative profiles | 2 | 0.7649 |

The Adjusted Rand Index between the primary absolute and relative two-cluster solutions is 0.2144.

### Kuwait Sensitivity

Silhouette scores at k = 2:

| Scenario | Absolute | Relative |
|---|---:|---:|
| All complete entries | 0.7262 | 0.6268 |
| Kuwait overall only | 0.3314 | 0.5879 |
| Without Kuwait | 0.3301 | 0.5924 |

### Stability

| Metric | Absolute | Relative |
|---|---:|---:|
| Mean random seed ARI | 1.0000 | 1.0000 |
| Mean subsampling ARI | 0.9184 | 0.9133 |
| Median subsampling ARI | 1.0000 | 1.0000 |
| Minimum subsampling ARI | -0.0198 | 0.2144 |

### Missingness Sensitivity

The three-age-group comparison evaluates 98 complete entries and all 121 registry entries.

Agreement among the common entries:

- Absolute incidence ARI: approximately 0.975
- Relative profiles ARI: 1.000

Missing adolescent incidence rates are not imputed.

### Failure Cases

| Metric | Absolute | Relative |
|---|---:|---:|
| Negative silhouette scores | 0 | 1 |
| Silhouette scores below 0.25 | 0 | 8 |
| Minimum silhouette score | 0.3599 | -0.0915 |

The 0.25 threshold is exploratory and is not a clinical standard.

## Streamlit Application

The application contains five interactive pages.

### 1. Overview

Project background, research questions, dataset summaries, and major findings.

### 2. Explore Incidence

Registry-level comparisons and descriptive age-specific incidence visualizations.

### 3. Discover Patterns

Interactive PCA, cluster selection, registry highlighting, cluster profiles, and downloadable cluster results.

### 4. Evaluate Results

Sensitivity analysis, scaling comparisons, cluster agreement, stability testing, missingness analysis, and failure cases.

### 5. Data & Methods

Data source, missingness summaries, analytical workflow, limitations, dataset preview, and CSV downloads.

## Repository Structure

    neuroblastoma-incidence-explorer/
    ├── app.py
    ├── analysis_utils.py
    ├── incidence_explorer.py
    ├── neuroblastoma_clean.csv
    ├── neuroblastoma_analysis.ipynb
    ├── neuroblastoma_final_analysis.ipynb
    ├── requirements.txt
    ├── README.md
    └── .gitignore

### File Descriptions

- app.py: Main final Streamlit application
- analysis_utils.py: Reusable analytical functions
- incidence_explorer.py: Original registry exploration tools
- neuroblastoma_clean.csv: Cleaned incidence dataset
- neuroblastoma_analysis.ipynb: Midterm analysis notebook
- neuroblastoma_final_analysis.ipynb: Extended final analysis
- requirements.txt: Application dependencies
- README.md: Project documentation

## Installation and Local Usage

The project was developed using Python 3.14.6.

Clone the repository:

    git clone -b final-project https://github.com/kohlimanas/neuroblastoma-incidence-explorer.git

Navigate to the project directory:

    cd neuroblastoma-incidence-explorer

Create a virtual environment:

    python -m venv .venv

Activate the environment on macOS or Linux:

    source .venv/bin/activate

Install dependencies:

    python -m pip install -r requirements.txt

Launch the application:

    python -m streamlit run app.py

Open the local URL displayed in the terminal.

## Reproducing the Notebook

Install JupyterLab if it is not already available:

    python -m pip install jupyterlab

Launch JupyterLab:

    python -m jupyterlab

Open neuroblastoma_final_analysis.ipynb and run the cells sequentially.

The dataset must remain in the same project directory.

## Limitations

- Registry reporting periods and population coverage differ.
- Some registry populations overlap.
- Missing adolescent rates may introduce selection bias.
- Small case counts may contribute to uncertainty.
- Relative rate shares are mathematically dependent.
- Registry summaries are unweighted.
- Clustering results depend on preprocessing and model choices.
- The transcribed dataset has not been independently audited cell by cell.
- No external validation or individual-level clinical prediction is performed.

## Future Directions

- Investigate additional childhood cancer types.
- Explore alternative clustering approaches.
- Evaluate population-weighted summaries where appropriate.
- Incorporate rate uncertainty when suitable data are available.
- Investigate temporal patterns using comparable registry periods.

## AI-Use Disclosure

OpenAI ChatGPT (GPT-6.2) was used during project development for assistance with:

- Helping write, refine, and understand the Python code
- Help building Streamlit pages and interactive controls.
- Debugging and troubleshooting code.

I was responsible for reviewing and understanding the generated code, executing the analyses, checking whether the results were consistent with expectations, verifying the accuracy of the outputs, interpreting the results, and explaining the findings. Grammarly was used to correct basic grammatical and spelling errors in the written report.

## References

1. International Agency for Research on Cancer. International Incidence of Childhood Cancer, Volume III.
   https://iicc.iarc.fr/

2. Scikit-learn: Principal Component Analysis.
   https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html

3. Scikit-learn: K-means clustering.
   https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html

4. Scikit-learn: Clustering performance evaluation.
   https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation

5. Streamlit Documentation.
   https://docs.streamlit.io/

6. Pandas Documentation.
   https://pandas.pydata.org/docs/

7. Matplotlib Documentation.
   https://matplotlib.org/stable/

---

CMSE 830 Final Project | Michigan State University | Fall 2026