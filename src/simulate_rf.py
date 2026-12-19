"""Group 11: AI Simulation Experiment replicating Paganini et al. (2025) RF workflow."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BENCHMARK_RF_ACC = 0.737  # Paganini et al. (2025) RF-Accuracy test benchmark

SIM_ID_COL = "SRA"
SIM_LABEL_COL = "outcome"
SIM_GROUP_COL = "group"

FEATURE_GROUP_COLORS = {
    "Planted Outcome Signal": "#2a9d8f",
    "Lineage Confounder": "#e76f51",
    "Background Noise": "#6c757d",
}


def _strip_string_series(series: pd.Series) -> pd.Series:
    """Strip surrounding whitespace on string values while preserving nulls."""
    cleaned = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    return cleaned.replace("", pd.NA)


def generate_simulated_data(
    n_samples: int = 300, n_kmers: int = 400, seed: int = RANDOM_SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic STEC O157:H7 metadata and binary k-mer matrix."""
    rng = np.random.default_rng(seed)
    lineages = ["Ia", "Ib", "Ic", "I/II", "IIa", "IIb", "IIc"]
    outcomes = rng.choice(["BD", "D", "HUS"], size=n_samples, p=[0.63, 0.30, 0.07])
    sample_lineages = rng.choice(lineages, size=n_samples)
    groups = [f"CLUST_{g:02d}" for g in rng.integers(1, 61, size=n_samples)]

    meta = pd.DataFrame(
        {
            SIM_ID_COL: [f"SRR_SYN_{i + 1:04d}" for i in range(n_samples)],
            SIM_LABEL_COL: outcomes,
            SIM_GROUP_COL: groups,
            "LINEAGE": sample_lineages,
        }
    )

    X = rng.binomial(1, 0.28, size=(n_samples, n_kmers))
    kmer_cols = [f"kmer_{j + 1:03d}" for j in range(n_kmers)]

    # Plant outcome-associated k-mer patterns with realistic overlap and noise
    for i, out in enumerate(outcomes):
        if out == "BD":
            X[i, 0:12] = rng.binomial(1, 0.56, size=12)
            X[i, 12:22] = rng.binomial(1, 0.20, size=10)
        elif out == "D":
            X[i, 0:12] = rng.binomial(1, 0.24, size=12)
            X[i, 12:22] = rng.binomial(1, 0.54, size=10)
        else:  # Rare severe outcome (HUS)
            X[i, 22:30] = rng.binomial(1, 0.45, size=8)
            X[i, 0:12] = rng.binomial(1, 0.42, size=12)

    # Plant lineage-confounded background k-mers
    for i, lin in enumerate(sample_lineages):
        lin_idx = lineages.index(lin)
        X[i, 30 + lin_idx * 2 : 32 + lin_idx * 2] = rng.binomial(1, 0.80, size=2)

    feat_df = pd.DataFrame(X, columns=kmer_cols)
    feat_df.insert(0, "sample_id", meta[SIM_ID_COL])
    return meta, feat_df


def validate_and_clean_sim_data(
    meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    id_col: str = SIM_ID_COL,
    label_col: str = SIM_LABEL_COL,
    group_col: str = SIM_GROUP_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | bool]]:
    """Validate and clean simulated metadata and binary k-mer tables without mutating inputs."""
    meta = meta_df.copy()
    feat = feat_df.copy()
    rows_in = int(len(meta))

    required_meta_cols = {id_col, label_col, group_col}
    missing_meta_cols = required_meta_cols - set(meta.columns)
    if missing_meta_cols:
        raise ValueError(
            f"Missing required metadata column(s): {sorted(missing_meta_cols)}"
        )
    if feat.shape[1] < 2:
        raise ValueError(
            "Feature table must contain a sample ID column and at least one k-mer column."
        )

    feat_id_col = feat.columns[0]
    feature_cols = list(feat.columns[1:])

    meta[id_col] = _strip_string_series(meta[id_col])
    meta[label_col] = _strip_string_series(meta[label_col])
    meta[group_col] = _strip_string_series(meta[group_col])
    feat[feat_id_col] = _strip_string_series(feat[feat_id_col])

    missing_found = int(
        meta[[id_col, label_col, group_col]].isna().sum().sum()
        + feat.isna().sum().sum()
    )
    meta = meta.dropna(subset=[id_col, label_col, group_col])
    feat = feat.dropna(subset=[feat_id_col, *feature_cols])

    meta_dups = int(meta.duplicated(subset=[id_col], keep="first").sum())
    feat_dups = int(feat.duplicated(subset=[feat_id_col], keep="first").sum())
    duplicates_removed = meta_dups + feat_dups
    meta = meta.drop_duplicates(subset=[id_col], keep="first")
    feat = feat.drop_duplicates(subset=[feat_id_col], keep="first")

    meta_indexed = meta.set_index(id_col)
    feat_indexed = feat.set_index(feat_id_col)
    common_ids = meta_indexed.index.intersection(feat_indexed.index)
    if len(common_ids) == 0:
        raise ValueError(
            "No overlapping sample IDs found between simulated metadata and features."
        )

    meta_aligned = meta_indexed.loc[common_ids].reset_index()
    feat_aligned = feat_indexed.loc[common_ids].reset_index()

    feature_values = feat_aligned[feature_cols]
    non_binary_flagged = int((~feature_values.isin([0, 1])).sum().sum())
    if non_binary_flagged > 0:
        raise ValueError(
            f"Found {non_binary_flagged} non-binary feature value(s) outside {{0, 1}}."
        )

    feat_aligned[feature_cols] = feature_values.astype(int)

    cleaning_log: dict[str, int | bool] = {
        "rows_in": rows_in,
        "rows_out": int(len(feat_aligned)),
        "duplicates_removed": duplicates_removed,
        "missing_found": missing_found,
        "non_binary_flagged": non_binary_flagged,
        "validation_passed": True,
    }
    return meta_aligned, feat_aligned, cleaning_log


def categorize_sim_kmer(feature_name: str) -> str:
    """Map simulated k-mer names (kmer_001..kmer_400) to ground-truth signal groups."""
    idx = int(feature_name.split("_")[-1])
    if 1 <= idx <= 30:
        return "Planted Outcome Signal"
    if 31 <= idx <= 44:
        return "Lineage Confounder"
    return "Background Noise"


def build_models(
    k_best: int = 50, seed: int = RANDOM_SEED
) -> dict[str, DummyClassifier | Pipeline]:
    """Construct baseline and leakage-free scikit-learn model pipelines."""
    return {
        "Majority Baseline": DummyClassifier(
            strategy="most_frequent", random_state=seed
        ),
        "Logistic Regression": make_pipeline(
            SelectKBest(chi2, k=k_best),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
        "RF-Accuracy (Default)": make_pipeline(
            SelectKBest(chi2, k=k_best),
            RandomForestClassifier(n_estimators=200, random_state=seed),
        ),
        "RF-Balanced (Weighted)": make_pipeline(
            SelectKBest(chi2, k=k_best),
            RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=seed
            ),
        ),
    }


def main() -> None:
    """Run leakage-free grouped CV and evaluate Random Forest on simulated data."""
    meta_raw, feat_raw = generate_simulated_data(
        n_samples=300, n_kmers=400, seed=RANDOM_SEED
    )
    meta_df, feat_df, cleaning_log = validate_and_clean_sim_data(meta_raw, feat_raw)
    pd.DataFrame([cleaning_log]).to_csv(
        RESULTS_DIR / "sim_cleaning_log.csv", index=False
    )

    X = feat_df.drop(columns=["sample_id"])
    y = meta_df[SIM_LABEL_COL]
    groups = meta_df[SIM_GROUP_COL]

    print(f"Simulated {len(X)} isolates with {X.shape[1]} binary k-mer features.")
    print(f"Validation & cleaning log: {cleaning_log}")
    print("Simulated class distribution:")
    print(y.value_counts().to_string())
    print()

    # Phylogeny/cluster-aware train-test split to prevent data leakage
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    models = build_models(k_best=min(50, X.shape[1]), seed=RANDOM_SEED)

    summary_rows = []
    for name, clf in models.items():
        cv_scores = cross_val_score(
            clf, X_train, y_train, groups=groups_train, cv=cv, scoring="accuracy"
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        summary_rows.append(
            {
                "Model": name,
                "CV_Accuracy_Mean": round(float(cv_scores.mean()), 3),
                "CV_Accuracy_SD": round(float(cv_scores.std()), 3),
                "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
                "Balanced_Accuracy": round(
                    float(balanced_accuracy_score(y_test, y_pred)), 3
                ),
                "Macro_Precision": round(
                    float(
                        precision_score(
                            y_test, y_pred, average="macro", zero_division=0
                        )
                    ),
                    3,
                ),
                "Macro_Recall": round(
                    float(
                        recall_score(y_test, y_pred, average="macro", zero_division=0)
                    ),
                    3,
                ),
                "Macro_F1": round(
                    float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
                    3,
                ),
            }
        )

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(RESULTS_DIR / "sim_metrics.csv", index=False)
    print("=== Simulation Evaluation Summary ===")
    print(res_df.to_string(index=False))

    best_rf = models["RF-Accuracy (Default)"]
    y_pred_rf = best_rf.predict(X_test)
    print("\n=== Classification Report (Simulated RF-Accuracy) ===")
    print(classification_report(y_test, y_pred_rf, zero_division=0))

    # Figure 1: Accuracy comparison against Paganini et al. (2025) benchmark line
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    x = np.arange(len(res_df))
    w = 0.35
    ax.bar(
        x - w / 2,
        res_df["CV_Accuracy_Mean"],
        w,
        yerr=res_df["CV_Accuracy_SD"],
        capsize=3,
        label="5-Fold Group CV Accuracy",
        color="#2b5c8f",
    )
    ax.bar(
        x + w / 2,
        res_df["Test_Accuracy"],
        w,
        label="Held-out Test Accuracy",
        color="#e07a5f",
    )
    ax.axhline(
        BENCHMARK_RF_ACC,
        color="#2a9d8f",
        linestyle="--",
        linewidth=1.6,
        label=f"Paganini et al. (2025) RF Benchmark ({BENCHMARK_RF_ACC})",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Majority\nBaseline",
            "Logistic\nRegression",
            "RF-Accuracy\n(Default)",
            "RF-Balanced\n(Weighted)",
        ]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("AI Simulation Experiment: K-mer Random Forest vs. Benchmark")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "sim_accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: Confusion matrix for simulated Random Forest
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, ax=ax_cm, cmap="Blues", xticks_rotation=20
    )
    ax_cm.set_title("Confusion Matrix (Simulated RF)")
    plt.tight_layout()
    fig_cm.savefig(RESULTS_DIR / "sim_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    # Figure 3 + CSV: Top 15 predictive k-mer features (Signal vs. Confounder vs. Noise)
    selector = best_rf.named_steps["selectkbest"]
    rf_clf = best_rf.named_steps["randomforestclassifier"]
    selected_features = X.columns[selector.get_support()]
    importances = (
        pd.Series(rf_clf.feature_importances_, index=selected_features)
        .sort_values(ascending=False)
        .head(15)
    )
    top15_df = pd.DataFrame(
        {
            "feature": importances.index,
            "importance": importances.values.round(6),
            "feature_group": [categorize_sim_kmer(f) for f in importances.index],
        }
    )
    top15_df.to_csv(RESULTS_DIR / "sim_top15_features.csv", index=False)

    plot_df = top15_df.iloc[::-1]
    bar_colors = [FEATURE_GROUP_COLORS[grp] for grp in plot_df["feature_group"]]
    fig_fi, ax_fi = plt.subplots(figsize=(8.2, 5.0))
    ax_fi.barh(plot_df["feature"], plot_df["importance"], color=bar_colors)
    ax_fi.set_xlabel("Gini Feature Importance")
    ax_fi.set_title("Top 15 Predictive K-mer Features (Simulated RF: Signal vs. Noise)")
    legend_handles = [
        Patch(
            facecolor=FEATURE_GROUP_COLORS["Planted Outcome Signal"],
            label="Planted Outcome Signal (kmer_001–kmer_030)",
        ),
        Patch(
            facecolor=FEATURE_GROUP_COLORS["Lineage Confounder"],
            label="Lineage Confounder (kmer_031–kmer_044)",
        ),
        Patch(
            facecolor=FEATURE_GROUP_COLORS["Background Noise"],
            label="Background Noise (kmer_045–kmer_400)",
        ),
    ]
    ax_fi.legend(handles=legend_handles, loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig_fi.savefig(RESULTS_DIR / "sim_top15_features.png", dpi=150)
    plt.close(fig_fi)

    print(
        "\nSaved simulation metrics, cleaning log, feature importances, and figures to results/."
    )


if __name__ == "__main__":
    main()
