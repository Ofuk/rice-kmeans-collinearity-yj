# Collinearity-Aware Power-Transformed K-Means++ Clustering for Unsupervised Morphological Rice Variety Grouping

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25083304.svg)](https://doi.org/10.5281/zenodo.25083304)

Reproducible Python experimental pipeline, statistical tests, deployment artifact, and `pgfplots` data tables supporting the manuscript:

> **Ulhaq, M. A., Zacky, M., & Putra, I. N. (2026).** *Collinearity-Aware Power-Transformed K-Means++ Clustering for Unsupervised Morphological Rice Variety Grouping.* Department of Informatics Engineering, Faculty of Science and Technology, Universitas Islam Negeri Sultan Syarif Kasim Riau.

## Overview

This repository evaluates a leakage-free, CRISP-DM-governed unsupervised clustering pipeline on the **UCI Rice (Cammeo and Osmancik)** dataset (ID 545; $N = 3,810$ grains, 7 morphological features).

| Pipeline Stage (30 Seeds, $k = 2$) | Accuracy (%) | ARI | NMI | Macro-F1 (%) | Iterations |
|---|---:|---:|---:|---:|---:|
| **01. Baseline** (Raw 7D, Random, Lloyd, `n_init=1`) | 88.02 ± 0.01 | 0.5777 ± 0.0004 | 0.4690 | 87.61 | 8.07 ± 1.48 |
| **02. Modern Benchmark** (7D StandardScaler + K-Means++ + Elkan) | 91.29 ± 0.00 | 0.6815 ± 0.0000 | 0.5685 | 91.06 | 7.13 ± 1.36 |
| **03. Proposed** (5D Collinearity-Pruned $\tau=0.95$ + Yeo-Johnson + K-Means++) | **92.00 ± 0.00** | **0.7053 ± 0.0002** | **0.5965** | **91.86** | **6.40 ± 1.35** |

## Repository Structure

```text
.
├── run_experiments.py            # End-to-end deterministic experiment runner (30 seeds)
├── KMeans_Rice_SOTA_CRISP_DM.ipynb  # Interactive Google Colab / Jupyter walkthrough
├── requirements.txt              # Verified Python dependencies
├── CITATION.cff                  # Machine-readable citation metadata for Zenodo/GitHub
├── LICENSE                       # MIT License
├── results/                      # Verified CSV/JSON outputs + saved .joblib model bundle
│   ├── experiment_summary.json
│   ├── core_and_ablation.csv
│   ├── clustering_families.csv
│   ├── statistical_tests.csv
│   ├── tau_sensitivity.csv
│   ├── k_validation.csv
│   └── model_kmeans_proposed.joblib
└── pgfplots_data/                # Native LaTeX pgfplots .dat tables exported directly from Python
```

## Quick Reproduction

```bash
pip install -r requirements.txt
python run_experiments.py
```

The script automatically loads `Rice_Cammeo_Osmancik.arff` from `./dataset/` if present, or downloads it directly from the official UCI Machine Learning Repository (ID 545).

## Archiving on GitHub & Zenodo

1. Repository URL: https://github.com/Ofuk/rice-kmeans-collinearity-yj
2. Permanent Zenodo Archive DOI: https://doi.org/10.5281/zenodo.25083304

## Dataset Attribution

Cinar, I., & Koklu, M. (2019). Classification of rice varieties using artificial intelligence methods. *International Journal of Intelligent Systems and Applications in Engineering*, 7(3), 188–194. https://doi.org/10.18201/ijisae.2019355381
