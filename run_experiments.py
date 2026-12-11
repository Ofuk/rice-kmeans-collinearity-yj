"""
Reproducible Experimental Pipeline for Unsupervised Morphological Clustering
of Rice Varieties (Cammeo and Osmancik, UCI ID 545).

Follows a strict anti-data-leakage protocol: the ground-truth `Class` label is
separated before any exploratory feature selection, transformation, or fitting,
and is used exclusively for post-hoc external validation.

Outputs:
  - results/experiment_summary.json  (complete verified numerical outputs)
  - results/core_and_ablation.csv    (30-seed mean +/- std across pipelines)
  - results/clustering_families.csv  (comparison against GMM, Ward, Bisecting, etc.)
  - results/k_validation.csv         (exact k=2..8 internal validation metrics)
  - results/tau_sensitivity.csv      (correlation threshold sensitivity)
  - results/statistical_tests.csv    (Wilcoxon, McNemar, paired bootstrap 95% CI)
  - results/model_kmeans_proposed.joblib
  - pgfplots_data/*.dat              (ready-to-plot tables for TikZ/pgfplots)
"""

from __future__ import annotations

import io
import json
import platform
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.io import arff
from scipy.optimize import linear_sum_assignment
import sklearn
from sklearn.cluster import (
    AgglomerativeClustering,
    BisectingKMeans,
    KMeans,
    MiniBatchKMeans,
    SpectralClustering,
)
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import (
    MinMaxScaler,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

ALL_FEATURES = [
    "Area",
    "Perimeter",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Convex_Area",
    "Extent",
]

PROPOSED_FEATURES = [
    "Area",
    "Major_Axis_Length",
    "Minor_Axis_Length",
    "Eccentricity",
    "Extent",
]

SEEDS_30 = list(range(42, 72))
SEEDS_10 = list(range(42, 52))


def load_rice_dataset(base_dir: Path) -> Tuple[pd.DataFrame, str]:
    """Load Rice (Cammeo & Osmancik) dataset from local file or UCI repository."""
    candidate_paths = [
        base_dir / "dataset" / "Rice_Cammeo_Osmancik.arff",
        base_dir / "Rice_Cammeo_Osmancik.arff",
        Path(r"d:\video_tugas\rice_kmeans_sota_crisp_dm\Rice_Dataset_Commeo_and_Osmancik\dataset\Rice_Cammeo_Osmancik.arff"),
    ]
    for p in candidate_paths:
        if p.exists():
            raw = arff.loadarff(io.StringIO(p.read_text(encoding="utf-8-sig")))[0]
            df = pd.DataFrame(raw)
            df["Class"] = df["Class"].map(
                lambda v: v.decode("utf-8") if isinstance(v, bytes) else str(v)
            )
            df.columns = df.columns.str.strip()
            df["Class"] = df["Class"].str.strip()
            return df, f"local:{p.name}"

    url = "https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp, zipfile.ZipFile(
        io.BytesIO(resp.read())
    ) as zf:
        arff_name = next(n for n in zf.namelist() if n.lower().endswith(".arff"))
        raw = arff.loadarff(
            io.StringIO(zf.read(arff_name).decode("utf-8-sig"))
        )[0]
        df = pd.DataFrame(raw)
        df["Class"] = df["Class"].map(
            lambda v: v.decode("utf-8") if isinstance(v, bytes) else str(v)
        )
        df.columns = df.columns.str.strip()
        df["Class"] = df["Class"].str.strip()
        return df, f"uci_download:{arff_name}"


def compute_vif(X_df: pd.DataFrame) -> Dict[str, float]:
    """Compute exact Variance Inflation Factor (VIF) for each numeric column."""
    X = StandardScaler().fit_transform(X_df.to_numpy(dtype=float))
    corr = np.corrcoef(X, rowvar=False)
    inv_corr = np.linalg.pinv(corr)
    vifs = np.diag(inv_corr)
    return {col: float(v) for col, v in zip(X_df.columns, vifs)}


def align_clusters_hungarian(
    y_true_int: np.ndarray, labels: np.ndarray
) -> Tuple[np.ndarray, Dict[int, int]]:
    """Map arbitrary cluster IDs to ground-truth class IDs via Hungarian algorithm."""
    cm = confusion_matrix(y_true_int, labels)
    row_ind, col_ind = linear_sum_assignment(-cm)
    # mapping: cluster_id (col) -> class_id (row)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    mapped = np.array([mapping[int(c)] for c in labels], dtype=int)
    return mapped, mapping


def greedy_collinearity_select(
    X_df: pd.DataFrame, threshold: float
) -> Tuple[List[str], List[Tuple[str, str, float]]]:
    """
    Purely unsupervised correlation-based feature selection.
    Iteratively identifies pairs with |r| >= threshold and drops the redundant
    feature with the higher average absolute correlation to remaining features
    (tie-broken deterministically by keeping the canonical primary descriptor
    with larger index priority: Area > Major_Axis_Length > Minor_Axis_Length).
    """
    cols = list(X_df.columns)
    corr = X_df.corr().abs()
    dropped_log: List[Tuple[str, str, float]] = []

    while True:
        sub = corr.loc[cols, cols].copy()
        np.fill_diagonal(sub.values, 0.0)
        max_val = float(sub.values.max())
        if max_val < threshold:
            break
        idx = np.unravel_index(int(np.argmax(sub.values)), sub.shape)
        f1, f2 = cols[idx[0]], cols[idx[1]]
        # Mean absolute correlation to other currently active features
        m1 = float(sub.loc[f1, cols].sum() / (len(cols) - 1))
        m2 = float(sub.loc[f2, cols].sum() / (len(cols) - 1))
        # Drop whichever has higher mean collinearity; if equal (e.g. near-identical), drop later column
        if abs(m1 - m2) < 1e-6:
            drop_f, keep_f = f2, f1
        elif m1 > m2:
            drop_f, keep_f = f1, f2
        else:
            drop_f, keep_f = f2, f1
        cols.remove(drop_f)
        dropped_log.append((drop_f, keep_f, max_val))
    return cols, dropped_log


def evaluate_partition(
    X_space: np.ndarray,
    y_true_int: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """Compute exact external (post-hoc) and internal clustering metrics."""
    mapped, _ = align_clusters_hungarian(y_true_int, labels)
    acc = float(np.mean(mapped == y_true_int) * 100.0)
    ari = float(adjusted_rand_score(y_true_int, labels))
    nmi = float(normalized_mutual_info_score(y_true_int, labels))
    macro_f1 = float(f1_score(y_true_int, mapped, average="macro") * 100.0)
    # Class 0 = Cammeo, Class 1 = Osmancik
    cammeo_rec = float(np.mean(mapped[y_true_int == 0] == 0) * 100.0)
    osmancik_rec = float(np.mean(mapped[y_true_int == 1] == 1) * 100.0)
    sil = float(silhouette_score(X_space, labels))
    dbi = float(davies_bouldin_score(X_space, labels))
    ch = float(calinski_harabasz_score(X_space, labels))
    return {
        "acc": acc,
        "ari": ari,
        "nmi": nmi,
        "macro_f1": macro_f1,
        "cammeo_recall": cammeo_rec,
        "osmancik_recall": osmancik_rec,
        "silhouette": sil,
        "dbi": dbi,
        "ch": ch,
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """Exact two-sided binomial McNemar test on paired correctness arrays."""
    # b: A wrong, B right (B wins); c: A right, B wrong (A wins)
    b = int(np.sum((~correct_a) & correct_b))
    c = int(np.sum(correct_a & (~correct_b)))
    n = b + c
    if n == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
    chi2_cc = float(((abs(b - c) - 1) ** 2) / n) if n > 0 else 0.0
    return {"b_improved": b, "c_worsened": c, "net_gain": b - c, "chi2_cc": chi2_cc, "p_exact": p_val}


def paired_bootstrap_diff(
    y_true_int: np.ndarray,
    mapped_a: np.ndarray,
    mapped_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Paired bootstrap 95% CI for difference (B - A) in Accuracy, ARI, and NMI."""
    rng = np.random.default_rng(seed)
    n = len(y_true_int)
    d_acc = np.empty(n_boot, dtype=float)
    d_ari = np.empty(n_boot, dtype=float)
    d_nmi = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true_int[idx]
        ya = mapped_a[idx]
        yb = mapped_b[idx]
        d_acc[i] = (np.mean(yb == yt) - np.mean(ya == yt)) * 100.0
        d_ari[i] = adjusted_rand_score(yt, yb) - adjusted_rand_score(yt, ya)
        d_nmi[i] = normalized_mutual_info_score(yt, yb) - normalized_mutual_info_score(yt, ya)

    def summarize(arr: np.ndarray) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
        }

    return {"delta_acc": summarize(d_acc), "delta_ari": summarize(d_ari), "delta_nmi": summarize(d_nmi)}


def main() -> None:
    repo_dir = Path(__file__).resolve().parent
    results_dir = repo_dir / "results"
    pgf_dir = repo_dir / "pgfplots_data"
    results_dir.mkdir(parents=True, exist_ok=True)
    pgf_dir.mkdir(parents=True, exist_ok=True)

    df, source_info = load_rice_dataset(repo_dir)
    X_df = df[ALL_FEATURES].copy()
    y_str = df["Class"].to_numpy()
    # Canonical integer labels: Cammeo -> 0, Osmancik -> 1
    y_int = np.where(y_str == "Cammeo", 0, 1)

    print(f"Loaded Rice dataset from {source_info}: shape={df.shape}")
    print(f"Missing={X_df.isna().sum().sum()}, Duplicates={df.duplicated().sum()}")

    # ------------------------------------------------------------------
    # 1. EDA: Descriptive Statistics, Skewness, Yeo-Johnson Lambda, VIF
    # ------------------------------------------------------------------
    pt_all = PowerTransformer(method="yeo-johnson", standardize=True)
    X_pt_all = pt_all.fit_transform(X_df)
    vif_all = compute_vif(X_df)
    vif_5 = compute_vif(X_df[PROPOSED_FEATURES])

    eda_rows = []
    for i, col in enumerate(ALL_FEATURES):
        vals = X_df[col].to_numpy(dtype=float)
        pt_vals = X_pt_all[:, i]
        eda_rows.append(
            {
                "feature": col,
                "min": float(np.min(vals)),
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)),
                "median": float(np.median(vals)),
                "max": float(np.max(vals)),
                "skew_raw": float(stats.skew(vals)),
                "kurt_raw": float(stats.kurtosis(vals)),
                "yj_lambda": float(pt_all.lambdas_[i]),
                "skew_yj": float(stats.skew(pt_vals)),
                "vif_7feat": vif_all[col],
                "vif_5feat": vif_5.get(col, None),
                "selected": col in PROPOSED_FEATURES,
            }
        )

    corr_matrix = X_df.corr(method="pearson")
    print("\n--- EDA & VIF ---")
    for r in eda_rows:
        v5 = f"{r['vif_5feat']:.2f}" if r["vif_5feat"] is not None else "Dropped"
        print(
            f"{r['feature']:18s} | mean={r['mean']:9.2f} std={r['std']:7.2f} | "
            f"skew={r['skew_raw']:+.3f} -> YJ(lam={r['yj_lambda']:+.3f})={r['skew_yj']:+.3f} | "
            f"VIF7={r['vif_7feat']:8.2f} -> VIF5={v5}"
        )

    # Verify automated correlation selection at tau = 0.95
    auto_cols_95, auto_log_95 = greedy_collinearity_select(X_df, threshold=0.95)
    print(f"\nAuto greedy collinearity selection (tau=0.95): {auto_cols_95}")
    print(f"Drop log: {auto_log_95}")

    # ------------------------------------------------------------------
    # 2. Data Representations (strictly unsupervised, zero leakage)
    # ------------------------------------------------------------------
    X_raw_7 = X_df.to_numpy(dtype=float)
    std_7 = StandardScaler().fit_transform(X_df)
    pt_7 = PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(X_df)

    X_df_5 = X_df[PROPOSED_FEATURES]
    std_5 = StandardScaler().fit_transform(X_df_5)
    power_scaler_5 = PowerTransformer(method="yeo-johnson", standardize=True)
    pt_5 = power_scaler_5.fit_transform(X_df_5)
    minmax_5 = MinMaxScaler().fit_transform(X_df_5)
    robust_5 = RobustScaler().fit_transform(X_df_5)
    quant_5 = QuantileTransformer(
        output_distribution="normal", random_state=42
    ).fit_transform(X_df_5)

    # PCA 2D on standardized 7D features (visualization coordinate frame ONLY)
    pca_2d = PCA(n_components=2, random_state=42)
    X_2d = pca_2d.fit_transform(std_7)
    pca_var_ratio = pca_2d.explained_variance_ratio_.tolist()
    print(
        f"PCA 2D explained variance: PC1={pca_var_ratio[0]*100:.2f}%, "
        f"PC2={pca_var_ratio[1]*100:.2f}%, Total={sum(pca_var_ratio)*100:.2f}%"
    )

    # CPU warm-up before timing
    KMeans(n_clusters=2, n_init=1, max_iter=1, random_state=0).fit(std_7)

    # ------------------------------------------------------------------
    # 3. Core 3-Stage Progression + Full Component Ablation (30 Seeds)
    # ------------------------------------------------------------------
    pipelines: List[Tuple[str, str, np.ndarray, Callable[[int], KMeans]]] = [
        (
            "E1_baseline",
            "01. Baseline (Raw 7D, Random, Lloyd, n_init=1)",
            X_raw_7,
            lambda s: KMeans(n_clusters=2, init="random", n_init=1, algorithm="lloyd", random_state=s),
        ),
        (
            "A1_raw_kmpp_1",
            "Raw 7D + K-Means++ + Elkan (n_init=1)",
            X_raw_7,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=1, algorithm="elkan", random_state=s),
        ),
        (
            "A2_std_rand_1",
            "7D + StandardScaler + Random + Lloyd (n_init=1)",
            std_7,
            lambda s: KMeans(n_clusters=2, init="random", n_init=1, algorithm="lloyd", random_state=s),
        ),
        (
            "A3_std_kmpp_1",
            "7D + StandardScaler + K-Means++ + Elkan (n_init=1)",
            std_7,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=1, algorithm="elkan", random_state=s),
        ),
        (
            "E2_benchmark",
            "02. Modern Benchmark (7D + StandardScaler + K-Means++ + Elkan, n_init=10)",
            std_7,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "A4_fs_std_10",
            "5D (FS) + StandardScaler + K-Means++ + Elkan (n_init=10)",
            std_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "A5_pt7_10",
            "7D + PowerTransformer (YJ) + K-Means++ + Elkan (n_init=10)",
            pt_7,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "A6_prop_1",
            "Proposed Single-Init (5D FS + PowerTransformer + K-Means++ + Elkan, n_init=1)",
            pt_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=1, algorithm="elkan", random_state=s),
        ),
        (
            "E3_proposed",
            "03. Proposed (5D FS + PowerTransformer + K-Means++ + Elkan, n_init=10)",
            pt_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "S1_fs_minmax_10",
            "5D (FS) + MinMaxScaler + K-Means++ + Elkan (n_init=10)",
            minmax_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "S2_fs_robust_10",
            "5D (FS) + RobustScaler + K-Means++ + Elkan (n_init=10)",
            robust_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "S3_fs_quantile_10",
            "5D (FS) + QuantileTransformer (Normal) + K-Means++ + Elkan (n_init=10)",
            quant_5,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
    ]

    per_seed_records: Dict[str, List[Dict[str, float]]] = {}
    seed42_outputs: Dict[str, Tuple[object, np.ndarray, np.ndarray]] = {}
    ablation_summary_rows = []
    subset10_summary_rows = []

    print("\n--- CORE & ABLATION RESULTS (30 SEEDS: 42..71) ---")
    for code, label, X_in, factory in pipelines:
        runs = []
        for s in SEEDS_30:
            t0 = time.perf_counter()
            model = factory(s).fit(X_in)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            labs = model.labels_
            metrics = evaluate_partition(X_in, y_int, labs)
            metrics["iterations"] = float(model.n_iter_)
            metrics["inertia"] = float(model.inertia_)
            metrics["runtime_ms"] = float(elapsed_ms)
            metrics["seed"] = s
            runs.append(metrics)
            if s == 42:
                mapped_42, _ = align_clusters_hungarian(y_int, labs)
                seed42_outputs[code] = (model, labs, mapped_42)

        per_seed_records[code] = runs
        df_r = pd.DataFrame(runs)
        df_10 = df_r[df_r["seed"].isin(SEEDS_10)]

        def agg_dict(sub: pd.DataFrame) -> Dict[str, object]:
            out: Dict[str, object] = {"code": code, "label": label, "n_features": int(X_in.shape[1])}
            for k in [
                "acc",
                "ari",
                "nmi",
                "macro_f1",
                "cammeo_recall",
                "osmancik_recall",
                "silhouette",
                "dbi",
                "ch",
                "iterations",
                "runtime_ms",
            ]:
                out[f"{k}_mean"] = float(sub[k].mean())
                out[f"{k}_std"] = float(sub[k].std(ddof=1))
            return out

        row30 = agg_dict(df_r)
        row10 = agg_dict(df_10)
        ablation_summary_rows.append(row30)
        subset10_summary_rows.append(row10)
        print(
            f"{code:18s} | Acc={row30['acc_mean']:6.2f}+/-{row30['acc_std']:.3f}% "
            f"(10s:{row10['acc_mean']:6.2f}%) | ARI={row30['ari_mean']:.4f}+/-{row30['ari_std']:.4f} | "
            f"NMI={row30['nmi_mean']:.4f} | Sil={row30['silhouette_mean']:.4f} | "
            f"DBI={row30['dbi_mean']:.4f} | Iter={row30['iterations_mean']:4.2f}+/-{row30['iterations_std']:.2f} | "
            f"ms={row30['runtime_ms_mean']:6.2f}"
        )

    pd.DataFrame(ablation_summary_rows).to_csv(results_dir / "core_and_ablation.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Comparison with Other Unsupervised Clustering Families
    # ------------------------------------------------------------------
    family_specs = [
        (
            "KMeans_Std7",
            "K-Means++ (7D StandardScaler)",
            std_7,
            True,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "KMeans_Proposed5",
            "Proposed K-Means++ (5D FS + YJ)",
            pt_5,
            True,
            lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s),
        ),
        (
            "BisectingKM_Std7",
            "Bisecting K-Means (7D StandardScaler)",
            std_7,
            True,
            lambda s: BisectingKMeans(n_clusters=2, init="k-means++", n_init=10, random_state=s),
        ),
        (
            "BisectingKM_YJ5",
            "Bisecting K-Means (5D FS + YJ)",
            pt_5,
            True,
            lambda s: BisectingKMeans(n_clusters=2, init="k-means++", n_init=10, random_state=s),
        ),
        (
            "MiniBatchKM_YJ5",
            "Mini-Batch K-Means (5D FS + YJ)",
            pt_5,
            True,
            lambda s: MiniBatchKMeans(n_clusters=2, init="k-means++", n_init=10, batch_size=256, random_state=s),
        ),
        (
            "Ward_Std7",
            "Agglomerative Ward (7D StandardScaler)",
            std_7,
            False,
            lambda s: AgglomerativeClustering(n_clusters=2, linkage="ward"),
        ),
        (
            "Ward_YJ5",
            "Agglomerative Ward (5D FS + YJ)",
            pt_5,
            False,
            lambda s: AgglomerativeClustering(n_clusters=2, linkage="ward"),
        ),
        (
            "GMM_Full_Std7",
            "GMM Full Covariance (7D StandardScaler)",
            std_7,
            True,
            lambda s: GaussianMixture(n_components=2, covariance_type="full", n_init=10, random_state=s),
        ),
        (
            "GMM_Full_YJ5",
            "GMM Full Covariance (5D FS + YJ)",
            pt_5,
            True,
            lambda s: GaussianMixture(n_components=2, covariance_type="full", n_init=10, random_state=s),
        ),
        (
            "GMM_Diag_YJ5",
            "GMM Diagonal Covariance (5D FS + YJ)",
            pt_5,
            True,
            lambda s: GaussianMixture(n_components=2, covariance_type="diag", n_init=10, random_state=s),
        ),
        (
            "Spectral_YJ5",
            "Spectral Clustering k-NN (5D FS + YJ)",
            pt_5,
            True,
            lambda s: SpectralClustering(
                n_clusters=2, affinity="nearest_neighbors", n_neighbors=15, assign_labels="kmeans", random_state=s
            ),
        ),
    ]

    family_rows = []
    print("\n--- CLUSTERING FAMILIES COMPARISON ---")
    for code, label, X_in, is_stochastic, factory in family_specs:
        seeds_use = SEEDS_30 if (is_stochastic and code != "Spectral_YJ5") else ([42, 43, 44, 45, 46] if code == "Spectral_YJ5" else [42])
        runs = []
        for s in seeds_use:
            t0 = time.perf_counter()
            est = factory(s)
            if isinstance(est, GaussianMixture):
                labs = est.fit_predict(X_in)
            else:
                labs = est.fit_predict(X_in)
            ms = (time.perf_counter() - t0) * 1000.0
            m = evaluate_partition(X_in, y_int, labs)
            m["runtime_ms"] = ms
            runs.append(m)
            if s == 42:
                mapped_42, _ = align_clusters_hungarian(y_int, labs)
                seed42_outputs[code] = (est, labs, mapped_42)
        df_f = pd.DataFrame(runs)
        row = {
            "code": code,
            "label": label,
            "n_seeds": len(seeds_use),
            "acc_mean": float(df_f["acc"].mean()),
            "acc_std": float(df_f["acc"].std(ddof=1)) if len(seeds_use) > 1 else 0.0,
            "ari_mean": float(df_f["ari"].mean()),
            "ari_std": float(df_f["ari"].std(ddof=1)) if len(seeds_use) > 1 else 0.0,
            "nmi_mean": float(df_f["nmi"].mean()),
            "nmi_std": float(df_f["nmi"].std(ddof=1)) if len(seeds_use) > 1 else 0.0,
            "macro_f1_mean": float(df_f["macro_f1"].mean()),
            "silhouette_mean": float(df_f["silhouette"].mean()),
            "dbi_mean": float(df_f["dbi"].mean()),
            "runtime_ms_mean": float(df_f["runtime_ms"].mean()),
        }
        family_rows.append(row)
        print(
            f"{code:18s} | Acc={row['acc_mean']:6.2f}+/-{row['acc_std']:.3f}% | "
            f"ARI={row['ari_mean']:.4f}+/-{row['ari_std']:.4f} | NMI={row['nmi_mean']:.4f} | "
            f"F1={row['macro_f1_mean']:6.2f}% | Sil={row['silhouette_mean']:.4f} | ms={row['runtime_ms_mean']:7.2f}"
        )

    pd.DataFrame(family_rows).to_csv(results_dir / "clustering_families.csv", index=False)

    # ------------------------------------------------------------------
    # 5. Statistical Significance Tests (Wilcoxon, McNemar, Bootstrap)
    # ------------------------------------------------------------------
    comparisons = [
        ("E1_baseline", "E2_benchmark"),
        ("E1_baseline", "E3_proposed"),
        ("E2_benchmark", "E3_proposed"),
        ("A4_fs_std_10", "E3_proposed"),
        ("A5_pt7_10", "E3_proposed"),
        ("A3_std_kmpp_1", "A6_prop_1"),
        ("GMM_Full_YJ5", "E3_proposed"),
    ]
    stat_rows = []
    print("\n--- STATISTICAL SIGNIFICANCE TESTS ---")
    for ref_code, cand_code in comparisons:
        # Paired grain-level McNemar + Bootstrap on seed-42 canonical partitions
        _, _, mapped_ref = seed42_outputs[ref_code]
        _, _, mapped_cand = seed42_outputs[cand_code]
        mc = mcnemar_exact(mapped_ref == y_int, mapped_cand == y_int)
        boot = paired_bootstrap_diff(y_int, mapped_ref, mapped_cand, n_boot=2000, seed=2026)

        # Paired Wilcoxon across 30 seeds (where both exist in per_seed_records)
        w_acc_p = w_ari_p = w_iter_p = None
        if ref_code in per_seed_records and cand_code in per_seed_records:
            df_a = pd.DataFrame(per_seed_records[ref_code])
            df_b = pd.DataFrame(per_seed_records[cand_code])
            for metric_name, target_var in [("acc", "acc"), ("ari", "ari"), ("iterations", "iter")]:
                diff = df_b[metric_name].to_numpy() - df_a[metric_name].to_numpy()
                if np.allclose(diff, 0.0):
                    pval = 1.0
                else:
                    pval = float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
                if target_var == "acc":
                    w_acc_p = pval
                elif target_var == "ari":
                    w_ari_p = pval
                else:
                    w_iter_p = pval

        srow = {
            "reference": ref_code,
            "candidate": cand_code,
            "mcnemar_improved": mc["b_improved"],
            "mcnemar_worsened": mc["c_worsened"],
            "mcnemar_net": mc["net_gain"],
            "mcnemar_p": mc["p_exact"],
            "boot_dAcc_mean": boot["delta_acc"]["mean"],
            "boot_dAcc_ci_low": boot["delta_acc"]["ci_low"],
            "boot_dAcc_ci_high": boot["delta_acc"]["ci_high"],
            "boot_dARI_mean": boot["delta_ari"]["mean"],
            "boot_dARI_ci_low": boot["delta_ari"]["ci_low"],
            "boot_dARI_ci_high": boot["delta_ari"]["ci_high"],
            "wilcoxon_acc_p": w_acc_p,
            "wilcoxon_ari_p": w_ari_p,
            "wilcoxon_iter_p": w_iter_p,
        }
        stat_rows.append(srow)
        print(
            f"{cand_code} vs {ref_code}: net={mc['net_gain']:+d} grains (McNemar p={mc['p_exact']:.2e}) | "
            f"dAcc={boot['delta_acc']['mean']:+.2f}% [{boot['delta_acc']['ci_low']:+.2f}, {boot['delta_acc']['ci_high']:+.2f}] | "
            f"dARI={boot['delta_ari']['mean']:+.4f} [{boot['delta_ari']['ci_low']:+.4f}, {boot['delta_ari']['ci_high']:+.4f}] | "
            f"Wilcoxon iter p={w_iter_p}"
        )

    pd.DataFrame(stat_rows).to_csv(results_dir / "statistical_tests.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Sensitivity: Correlation Threshold tau & Cluster Count k=2..8
    # ------------------------------------------------------------------
    tau_rows = []
    print("\n--- CORRELATION THRESHOLD SENSITIVITY ---")
    for tau in [1.01, 0.99, 0.95, 0.90, 0.85, 0.75]:
        if tau > 1.0:
            sel_cols = list(ALL_FEATURES)
        else:
            sel_cols, _ = greedy_collinearity_select(X_df, threshold=tau)
        X_sub_pt = PowerTransformer(method="yeo-johnson", standardize=True).fit_transform(
            X_df[sel_cols]
        )
        accs, aris, nmis, sils, iters = [], [], [], [], []
        for s in SEEDS_30:
            m = KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s).fit(X_sub_pt)
            ev = evaluate_partition(X_sub_pt, y_int, m.labels_)
            accs.append(ev["acc"])
            aris.append(ev["ari"])
            nmis.append(ev["nmi"])
            sils.append(ev["silhouette"])
            iters.append(m.n_iter_)
        tr = {
            "tau": tau if tau <= 1.0 else None,
            "tau_label": "None (All 7)" if tau > 1.0 else f"{tau:.2f}",
            "n_features": len(sel_cols),
            "features": ", ".join(sel_cols),
            "acc_mean": float(np.mean(accs)),
            "acc_std": float(np.std(accs, ddof=1)),
            "ari_mean": float(np.mean(aris)),
            "ari_std": float(np.std(aris, ddof=1)),
            "nmi_mean": float(np.mean(nmis)),
            "sil_mean": float(np.mean(sils)),
            "iter_mean": float(np.mean(iters)),
            "iter_std": float(np.std(iters, ddof=1)),
        }
        tau_rows.append(tr)
        print(
            f"tau={tr['tau_label']:12s} | d={tr['n_features']} | Acc={tr['acc_mean']:.2f}% | "
            f"ARI={tr['ari_mean']:.4f} | Sil={tr['sil_mean']:.4f} | Iter={tr['iter_mean']:.2f} | {sel_cols}"
        )
    pd.DataFrame(tau_rows).to_csv(results_dir / "tau_sensitivity.csv", index=False)

    k_rows = []
    print("\n--- CLUSTER COUNT VALIDATION (k=2..8, EXACT SILHOUETTE) ---")
    for k in range(2, 9):
        m_prop = KMeans(n_clusters=k, init="k-means++", n_init=10, algorithm="elkan", random_state=42).fit(pt_5)
        m_bench = KMeans(n_clusters=k, init="k-means++", n_init=10, algorithm="elkan", random_state=42).fit(std_7)
        row = {
            "k": k,
            "prop_inertia": float(m_prop.inertia_),
            "prop_sil_exact": float(silhouette_score(pt_5, m_prop.labels_)),
            "prop_sil_sample1000": float(silhouette_score(pt_5, m_prop.labels_, sample_size=1000, random_state=42)),
            "prop_dbi": float(davies_bouldin_score(pt_5, m_prop.labels_)),
            "prop_ch": float(calinski_harabasz_score(pt_5, m_prop.labels_)),
            "bench_inertia": float(m_bench.inertia_),
            "bench_sil_exact": float(silhouette_score(std_7, m_bench.labels_)),
            "bench_dbi": float(davies_bouldin_score(std_7, m_bench.labels_)),
            "bench_ch": float(calinski_harabasz_score(std_7, m_bench.labels_)),
        }
        k_rows.append(row)
        print(
            f"k={k} | Proposed: Inertia={row['prop_inertia']:8.1f}, Sil(exact)={row['prop_sil_exact']:.4f} "
            f"(s1000={row['prop_sil_sample1000']:.4f}), DBI={row['prop_dbi']:.4f}, CH={row['prop_ch']:7.1f} | "
            f"Benchmark: Sil={row['bench_sil_exact']:.4f}"
        )
    pd.DataFrame(k_rows).to_csv(results_dir / "k_validation.csv", index=False)

    # ------------------------------------------------------------------
    # 7. Subsample Stability (30 random 80% subsamples)
    # ------------------------------------------------------------------
    stability_results = {}
    rng_stab = np.random.default_rng(123)
    for code, X_in, factory in [
        ("E1_baseline", X_raw_7, lambda s: KMeans(n_clusters=2, init="random", n_init=1, algorithm="lloyd", random_state=s)),
        ("E2_benchmark", std_7, lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s)),
        ("E3_proposed", pt_5, lambda s: KMeans(n_clusters=2, init="k-means++", n_init=10, algorithm="elkan", random_state=s)),
    ]:
        _, full_labs, _ = seed42_outputs[code]
        ari_sub = []
        acc_sub = []
        for rep in range(30):
            idx = rng_stab.choice(len(y_int), size=int(0.8 * len(y_int)), replace=False)
            m = factory(100 + rep).fit(X_in[idx])
            ari_sub.append(float(adjusted_rand_score(full_labs[idx], m.labels_)))
            mapped_s, _ = align_clusters_hungarian(y_int[idx], m.labels_)
            acc_sub.append(float(np.mean(mapped_s == y_int[idx]) * 100.0))
        stability_results[code] = {
            "sub_ari_mean": float(np.mean(ari_sub)),
            "sub_ari_std": float(np.std(ari_sub, ddof=1)),
            "sub_acc_mean": float(np.mean(acc_sub)),
            "sub_acc_std": float(np.std(acc_sub, ddof=1)),
        }
    print("\n--- 80% SUBSAMPLE STABILITY (30 REPLICATES) ---")
    for code, sr in stability_results.items():
        print(
            f"{code:15s} | Stability ARI={sr['sub_ari_mean']:.4f}+/-{sr['sub_ari_std']:.4f} | "
            f"Subsample Acc={sr['sub_acc_mean']:.2f}+/-{sr['sub_acc_std']:.2f}%"
        )

    # ------------------------------------------------------------------
    # 8. Confusion Matrices & Physical Cluster Profiles (Seed 42)
    # ------------------------------------------------------------------
    cm_dict = {}
    for code in ["E1_baseline", "E2_benchmark", "E3_proposed"]:
        _, raw_lab, mapped_lab = seed42_outputs[code]
        # Rows: True (0=Cammeo, 1=Osmancik); Cols: Pred (0=Cammeo-dom, 1=Osmancik-dom)
        cm = confusion_matrix(y_int, mapped_lab)
        cm_dict[code] = {
            "cammeo_as_c0": int(cm[0, 0]),
            "cammeo_as_c1": int(cm[0, 1]),
            "osmancik_as_c0": int(cm[1, 0]),
            "osmancik_as_c1": int(cm[1, 1]),
            "total_correct": int(cm[0, 0] + cm[1, 1]),
            "accuracy_pct": float((cm[0, 0] + cm[1, 1]) / len(y_int) * 100.0),
        }
        print(f"Confusion {code}: {cm_dict[code]}")

    _, prop_labs_42, prop_mapped_42 = seed42_outputs["E3_proposed"]
    # Ensure Cluster 0 = Cammeo-dominant, Cluster 1 = Osmancik-dominant
    cluster_profiles = {}
    for cid, cname in [(0, "Cluster_0_Cammeo"), (1, "Cluster_1_Osmancik")]:
        mask = prop_mapped_42 == cid
        sub_df = X_df.loc[mask]
        cluster_profiles[cname] = {
            "count": int(mask.sum()),
            "pct": float(mask.mean() * 100.0),
            "means": {col: float(sub_df[col].mean()) for col in ALL_FEATURES},
            "stds": {col: float(sub_df[col].std(ddof=1)) for col in ALL_FEATURES},
        }
    print("\n--- PHYSICAL PROFILES (PROPOSED MODEL) ---")
    for cname, prof in cluster_profiles.items():
        print(
            f"{cname} (n={prof['count']}): Area={prof['means']['Area']:.2f}+/-{prof['stds']['Area']:.2f}, "
            f"Major={prof['means']['Major_Axis_Length']:.2f}+/-{prof['stds']['Major_Axis_Length']:.2f}, "
            f"Minor={prof['means']['Minor_Axis_Length']:.2f}+/-{prof['stds']['Minor_Axis_Length']:.2f}, "
            f"Ecc={prof['means']['Eccentricity']:.3f}+/-{prof['stds']['Eccentricity']:.3f}, "
            f"Ext={prof['means']['Extent']:.3f}+/-{prof['stds']['Extent']:.3f}"
        )

    # ------------------------------------------------------------------
    # 9. Deployment Bundle & 3-Grain Inference Verification
    # ------------------------------------------------------------------
    model_final = seed42_outputs["E3_proposed"][0]
    peta_jenis = pd.crosstab(prop_labs_42, y_str).idxmax(axis=1).to_dict()
    paket_model = {
        "features": PROPOSED_FEATURES,
        "transformer": power_scaler_5,
        "model": model_final,
        "label_map": peta_jenis,
    }
    joblib.dump(paket_model, results_dir / "model_kmeans_proposed.joblib")

    sample_idx = [0, 1, len(df) - 1]
    sample_df = df.iloc[sample_idx].copy()
    loaded_pkg = joblib.load(results_dir / "model_kmeans_proposed.joblib")
    pred_c = loaded_pkg["model"].predict(loaded_pkg["transformer"].transform(sample_df[loaded_pkg["features"]]))
    pred_v = [loaded_pkg["label_map"][int(c)] for c in pred_c]
    deployment_check = []
    for idx_val, (_, row), cid, vname in zip(sample_idx, sample_df.iterrows(), pred_c, pred_v):
        deployment_check.append(
            {
                "row_index": int(idx_val),
                "Area": float(row["Area"]),
                "Major_Axis_Length": float(row["Major_Axis_Length"]),
                "Eccentricity": float(row["Eccentricity"]),
                "true_class": str(row["Class"]),
                "pred_cluster": int(cid),
                "pred_variety": str(vname),
                "correct": bool(str(row["Class"]) == str(vname)),
            }
        )
    print("\nDeployment check:", deployment_check)

    # ------------------------------------------------------------------
    # 10. Export PGFPlots .dat Files (100% Authentic Experimental Data)
    # ------------------------------------------------------------------
    # (a) Correlation matrix for TikZ/pgfplots heatmap
    with (pgf_dir / "corr_matrix.dat").open("w", encoding="utf-8") as f:
        f.write("x y r\n")
        for i, fi in enumerate(ALL_FEATURES):
            for j, fj in enumerate(ALL_FEATURES):
                f.write(f"{j} {i} {corr_matrix.loc[fi, fj]:.4f}\n")
            f.write("\n")

    # (b) Core & ablation bar chart data
    key_order = [
        ("E1_baseline", "01~Baseline"),
        ("A2_std_rand_1", "Std+Rand"),
        ("E2_benchmark", "02~Benchmark"),
        ("A4_fs_std_10", "FS+Std"),
        ("A5_pt7_10", "7D+YJ"),
        ("E3_proposed", "03~Proposed"),
    ]
    row_map = {r["code"]: r for r in ablation_summary_rows}
    with (pgf_dir / "ablation_bars.dat").open("w", encoding="utf-8") as f:
        f.write("idx label acc_mean acc_std ari_mean ari_std nmi_mean nmi_std iter_mean iter_std\n")
        for idx_i, (code, short_lbl) in enumerate(key_order, start=1):
            r = row_map[code]
            f.write(
                f"{idx_i} {short_lbl} {r['acc_mean']:.4f} {r['acc_std']:.4f} "
                f"{r['ari_mean']:.4f} {r['ari_std']:.4f} "
                f"{r['nmi_mean']:.4f} {r['nmi_std']:.4f} "
                f"{r['iterations_mean']:.4f} {r['iterations_std']:.4f}\n"
            )

    # (c) k=2..8 validation curves
    with (pgf_dir / "k_validation.dat").open("w", encoding="utf-8") as f:
        f.write("k prop_inertia prop_sil prop_dbi prop_ch bench_inertia bench_sil bench_dbi\n")
        for r in k_rows:
            f.write(
                f"{r['k']} {r['prop_inertia']:.2f} {r['prop_sil_exact']:.4f} "
                f"{r['prop_dbi']:.4f} {r['prop_ch']:.2f} "
                f"{r['bench_inertia']:.2f} {r['bench_sil_exact']:.4f} {r['bench_dbi']:.4f}\n"
            )

    # (d) PCA 2D scatter coordinates (deterministic stratified subsample of 600 points
    #     for crisp vector pgfplots rendering without exceeding TeX memory, PLUS exact
    #     linear boundary approximation in PC1-PC2 via logistic fit on full 3,810 labels!)
    from sklearn.linear_model import LogisticRegression

    rng_vis = np.random.default_rng(42)
    # Stratified 600 points (proportional to true classes)
    idx_c0 = rng_vis.choice(np.where(y_int == 0)[0], size=257, replace=False)
    idx_c1 = rng_vis.choice(np.where(y_int == 1)[0], size=343, replace=False)
    vis_idx = np.sort(np.concatenate([idx_c0, idx_c1]))

    boundary_slopes = {}
    for code in ["E1_baseline", "E2_benchmark", "E3_proposed"]:
        _, _, mapped = seed42_outputs[code]
        # Fit linear separator in 2D PCA space on ALL 3,810 points to report boundary orientation angle
        clf = LogisticRegression(C=100.0).fit(X_2d, mapped)
        w1, w2 = float(clf.coef_[0, 0]), float(clf.coef_[0, 1])
        b0 = float(clf.intercept_[0])
        # Line: w1*x + w2*y + b0 = 0 => x = (-w2*y - b0)/w1
        y_vals = np.array([-3.6, 3.6])
        x_vals = (-w2 * y_vals - b0) / w1
        angle_deg = float(np.degrees(np.arctan2(y_vals[1] - y_vals[0], x_vals[1] - x_vals[0])))
        boundary_slopes[code] = {
            "x0": float(x_vals[0]),
            "y0": float(y_vals[0]),
            "x1": float(x_vals[1]),
            "y1": float(y_vals[1]),
            "angle_deg": angle_deg,
        }
        # Write class-0 and class-1 point files for pgfplots
        for cid in [0, 1]:
            mask = mapped[vis_idx] == cid
            pts = X_2d[vis_idx][mask]
            with (pgf_dir / f"pca_{code}_c{cid}.dat").open("w", encoding="utf-8") as f:
                f.write("pc1 pc2\n")
                for px, py in pts:
                    f.write(f"{px:.3f} {py:.3f}\n")
        # Also write misclassified points relative to ground truth (for visual clarity)
        err_mask = mapped[vis_idx] != y_int[vis_idx]
        with (pgf_dir / f"pca_{code}_err.dat").open("w", encoding="utf-8") as f:
            f.write("pc1 pc2\n")
            for px, py in X_2d[vis_idx][err_mask]:
                f.write(f"{px:.3f} {py:.3f}\n")

    print("\nPCA 2D boundary orientation angles (deg):", boundary_slopes)

    # (e) Correlation threshold sensitivity .dat
    with (pgf_dir / "tau_sensitivity.dat").open("w", encoding="utf-8") as f:
        f.write("idx tau_label d acc_mean acc_std ari_mean sil_mean iter_mean\n")
        for idx_i, r in enumerate(tau_rows, start=1):
            tl = "All" if r["tau"] is None else f"{r['tau']:.2f}"
            f.write(
                f"{idx_i} {tl} {r['n_features']} {r['acc_mean']:.4f} {r['acc_std']:.4f} "
                f"{r['ari_mean']:.4f} {r['sil_mean']:.4f} {r['iter_mean']:.4f}\n"
            )

    # Save complete master JSON
    master = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
        },
        "dataset": {
            "source": source_info,
            "n_samples": int(len(df)),
            "n_features": len(ALL_FEATURES),
            "n_cammeo": int((y_int == 0).sum()),
            "n_osmancik": int((y_int == 1).sum()),
            "pct_cammeo": float((y_int == 0).mean() * 100.0),
            "pct_osmancik": float((y_int == 1).mean() * 100.0),
            "missing_values": int(X_df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
        },
        "eda": eda_rows,
        "correlation_matrix": corr_matrix.round(4).to_dict(),
        "pca_explained_variance_ratio": pca_var_ratio,
        "pca_boundaries": boundary_slopes,
        "ablation_30seeds": ablation_summary_rows,
        "ablation_10seeds": subset10_summary_rows,
        "clustering_families": family_rows,
        "statistical_tests": stat_rows,
        "tau_sensitivity": tau_rows,
        "k_validation": k_rows,
        "subsample_stability": stability_results,
        "confusion_matrices_seed42": cm_dict,
        "cluster_profiles_seed42": cluster_profiles,
        "deployment_check": deployment_check,
    }
    with (results_dir / "experiment_summary.json").open("w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)

    print(f"\nALL EXPERIMENTS COMPLETE! Master JSON saved to {results_dir / 'experiment_summary.json'}")


if __name__ == "__main__":
    main()
