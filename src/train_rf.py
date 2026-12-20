"""Group 11: E. coli O157:H7 Two-Stage Pathogen Sequence Feature Classification."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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

# Resolve project directories relative to this script location
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Real E. coli O157:H7 dataset paths (jpaganini/rf_0157, strictly read-only)
FEAT_FILENAME = "2023_jp_complete_muvr_rf_max.tsv"
TRAIN_META_FILENAME = "2023_train_set_jp.tsv"
TEST_META_FILENAME = "2023_test_set_jp.tsv"

# Dataset column configuration
ID_COL = "SRA"
GROUP_COL = "t5"
TARGET_3CLASS = "SYMP"
TARGET_BINARY = "SYMP H/L"
REQUIRED_META_COLS = (ID_COL, GROUP_COL, TARGET_3CLASS, TARGET_BINARY)
RANDOM_SEED = 42


def _strip_string_series(series: pd.Series) -> pd.Series:
    """Strip surrounding whitespace on string values while preserving nulls."""
    cleaned = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    return cleaned.replace("", pd.NA)


def _format_kmer_label(kmer: str, rank: int, prefix_len: int = 12) -> str:
    """Format long DNA k-mer sequences into compact, readable plot labels."""
    if len(kmer) <= prefix_len:
        return f"kmer_{rank:02d} ({kmer})"
    return f"kmer_{rank:02d} ({kmer[:prefix_len]}...)"


def validate_and_clean_data(
    train_meta_df: pd.DataFrame,
    test_meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    id_col: str = ID_COL,
    group_col: str = GROUP_COL,
    target_cols: tuple[str, ...] = (TARGET_3CLASS, TARGET_BINARY),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | bool]]:
    """Validate and clean E. coli train/test metadata and binary k-mer matrix.

    Operates strictly on `.copy()` DataFrames so input tables are never mutated.
    Expects `feat_df` to hold sample IDs in its index (e.g., read with `index_col=0`).
    """
    train_meta = train_meta_df.copy()
    test_meta = test_meta_df.copy()
    feat = feat_df.copy()

    rows_in = int(len(train_meta) + len(test_meta))
    required_cols = [id_col, group_col, *target_cols]

    for split_name, df in (("train", train_meta), ("test", test_meta)):
        missing_cols = set(required_cols) - set(df.columns)
        if missing_cols:
            raise ValueError(
                f"Missing required {split_name} metadata column(s): "
                f"{sorted(missing_cols)}"
            )

    if feat.shape[1] < 1:
        raise ValueError("Feature matrix must contain at least one k-mer column.")

    # Normalize string IDs, cluster labels, and clinical targets
    for df in (train_meta, test_meta):
        for col in required_cols:
            df[col] = _strip_string_series(df[col])

    feat_index_series = _strip_string_series(pd.Series(feat.index, index=feat.index))
    feat_index_missing = int(feat_index_series.isna().sum())
    feat.index = pd.Index(feat_index_series, name=id_col)

    # Count missing values across required metadata fields and feature matrix
    missing_found = int(
        train_meta[required_cols].isna().sum().sum()
        + test_meta[required_cols].isna().sum().sum()
        + feat_index_missing
        + feat.isna().sum().sum()
    )

    train_meta = train_meta.dropna(subset=required_cols)
    test_meta = test_meta.dropna(subset=required_cols)
    feat = feat.loc[feat.index.notna()].dropna(axis=0, how="any")

    # Remove duplicate sample IDs consistently (keep first occurrence)
    train_dups = int(train_meta.duplicated(subset=[id_col], keep="first").sum())
    test_dups = int(test_meta.duplicated(subset=[id_col], keep="first").sum())
    feat_dups = int(feat.index.duplicated(keep="first").sum())
    duplicates_removed = train_dups + test_dups + feat_dups

    train_meta = train_meta.drop_duplicates(subset=[id_col], keep="first")
    test_meta = test_meta.drop_duplicates(subset=[id_col], keep="first")
    feat = feat.loc[~feat.index.duplicated(keep="first")]

    # Enforce strict train/test isolation on both sample IDs and phylogenetic clusters
    train_ids = set(train_meta[id_col])
    test_ids = set(test_meta[id_col])
    overlapping_ids = train_ids & test_ids
    if overlapping_ids:
        raise ValueError(
            f"Found {len(overlapping_ids)} overlapping {id_col} ID(s) between "
            "train and test sets."
        )

    train_clusters = set(train_meta[group_col])
    test_clusters = set(test_meta[group_col])
    overlapping_clusters = train_clusters & test_clusters
    if overlapping_clusters:
        raise ValueError(
            f"Found {len(overlapping_clusters)} overlapping {group_col} cluster(s) "
            "between train and test sets."
        )

    # Verify 100% ID alignment for both train and test sets against the feature matrix
    feat_ids = set(feat.index)
    missing_train_ids = train_ids - feat_ids
    missing_test_ids = test_ids - feat_ids
    if missing_train_ids or missing_test_ids:
        raise ValueError(
            f"Incomplete ID alignment with feature matrix: "
            f"{len(missing_train_ids)} train ID(s) and "
            f"{len(missing_test_ids)} test ID(s) missing."
        )
    if len(train_meta) == 0 or len(test_meta) == 0:
        raise ValueError("Train and test sets must both be non-empty after cleaning.")

    train_meta_clean = train_meta.reset_index(drop=True)
    test_meta_clean = test_meta.reset_index(drop=True)

    ordered_ids = list(train_meta_clean[id_col]) + list(test_meta_clean[id_col])
    feat_aligned = feat.loc[ordered_ids].copy()
    feat_aligned.index.name = id_col

    # Verify all k-mer features are strictly binary {0, 1}
    non_binary_flagged = int((~feat_aligned.isin([0, 1])).sum().sum())
    if non_binary_flagged > 0:
        raise ValueError(
            f"Found {non_binary_flagged} non-binary feature value(s) outside {{0, 1}}."
        )
    feat_aligned = feat_aligned.astype(int)

    cleaning_log: dict[str, int | bool] = {
        "rows_in": rows_in,
        "rows_out": int(len(train_meta_clean) + len(test_meta_clean)),
        "duplicates_removed": duplicates_removed,
        "missing_found": missing_found,
        "non_binary_flagged": non_binary_flagged,
        "validation_passed": True,
    }
    return train_meta_clean, test_meta_clean, feat_aligned, cleaning_log


def load_and_align_data(
    train_meta_path: Path = DATA_DIR / TRAIN_META_FILENAME,
    test_meta_path: Path = DATA_DIR / TEST_META_FILENAME,
    feat_path: Path = DATA_DIR / FEAT_FILENAME,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, int | bool],
]:
    """Load read-only E. coli TSVs, validate/clean, and return aligned splits."""
    train_meta_raw = pd.read_csv(train_meta_path, sep="\t")
    test_meta_raw = pd.read_csv(test_meta_path, sep="\t")
    # R-style export has an unnamed first column ("") holding SRA row IDs
    feat_raw = pd.read_csv(feat_path, sep="\t", index_col=0)
    feat_raw.index.name = ID_COL

    train_meta, test_meta, feat_clean, cleaning_log = validate_and_clean_data(
        train_meta_raw, test_meta_raw, feat_raw
    )

    X_train = feat_clean.loc[train_meta[ID_COL]].copy()
    X_test = feat_clean.loc[test_meta[ID_COL]].copy()
    return X_train, X_test, train_meta, test_meta, cleaning_log


def build_models(k_best: int, seed: int = RANDOM_SEED) -> dict[str, Pipeline]:
    """Construct all 4 baseline and supervised models inside leakage-free Pipelines."""
    return {
        "Majority Baseline": make_pipeline(
            SelectKBest(chi2, k=k_best),
            DummyClassifier(strategy="most_frequent", random_state=seed),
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
        "Logistic Regression": make_pipeline(
            SelectKBest(chi2, k=k_best),
            LogisticRegression(max_iter=1000, random_state=seed),
        ),
    }


def evaluate_stage(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    groups_train: pd.Series,
    stage_prefix: str,
    stage_title: str,
    focus_class: str,
    focus_metric_prefix: str,
    results_dir: Path = RESULTS_DIR,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Run grouped 5-fold CV, held-out test evaluation, plots, and CSV exports."""
    k_best = min(100, X_train.shape[1])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    models = build_models(k_best=k_best, seed=seed)

    summary_rows = []
    for name, clf in models.items():
        cv_scores = cross_val_score(
            clf, X_train, y_train, groups=groups_train, cv=cv, scoring="accuracy"
        )
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        focus_recall = float(
            recall_score(
                y_test,
                y_pred,
                labels=[focus_class],
                average=None,
                zero_division=0,
            )[0]
        )
        focus_f1 = float(
            f1_score(
                y_test,
                y_pred,
                labels=[focus_class],
                average=None,
                zero_division=0,
            )[0]
        )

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
                f"{focus_metric_prefix}_Recall": round(focus_recall, 3),
                f"{focus_metric_prefix}_F1": round(focus_f1, 3),
            }
        )

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(results_dir / f"{stage_prefix}_metrics.csv", index=False)

    print(f"=== {stage_title}: Model Evaluation Summary ===")
    print(res_df.to_string(index=False))

    # Detailed per-class metrics for default Random Forest
    best_rf = models["RF-Accuracy (Default)"]
    y_pred_rf = best_rf.predict(X_test)
    print(f"\n=== {stage_title}: Classification Report (RF-Accuracy) ===")
    print(classification_report(y_test, y_pred_rf, zero_division=0))

    # Figure 1: Cross-validation vs. held-out test accuracy comparison
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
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
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Majority\nBaseline",
            "RF-Accuracy\n(Default)",
            "RF-Balanced\n(Weighted)",
            "Logistic\nRegression",
        ]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{stage_title}: Random Forest vs. Baselines")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(results_dir / f"{stage_prefix}_accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: Confusion matrix for RF-Accuracy
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.6))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, ax=ax_cm, cmap="Blues", xticks_rotation=20
    )
    ax_cm.set_title(f"{stage_title}: Confusion Matrix (RF-Accuracy)")
    plt.tight_layout()
    fig_cm.savefig(results_dir / f"{stage_prefix}_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    # Figure 3 + CSV: Top 15 predictive k-mer features (full sequence in CSV, truncated on plot)
    selector = best_rf.named_steps["selectkbest"]
    rf_clf = best_rf.named_steps["randomforestclassifier"]
    selected_features = X_train.columns[selector.get_support()]
    importances = (
        pd.Series(rf_clf.feature_importances_, index=selected_features)
        .sort_values(ascending=False)
        .head(15)
    )
    top15_df = pd.DataFrame(
        {
            "rank": np.arange(1, len(importances) + 1),
            "feature": importances.index,
            "importance": importances.values.round(6),
        }
    )
    top15_df.to_csv(results_dir / f"{stage_prefix}_top15_features.csv", index=False)

    plot_labels = [
        _format_kmer_label(seq, rank)
        for rank, seq in enumerate(importances.index, start=1)
    ]
    plot_series = pd.Series(importances.values, index=plot_labels)

    fig_fi, ax_fi = plt.subplots(figsize=(8.2, 5.2))
    plot_series.iloc[::-1].plot(kind="barh", ax=ax_fi, color="#2a9d8f")
    ax_fi.set_xlabel("Gini Feature Importance")
    ax_fi.set_title(f"{stage_title}: Top 15 Predictive K-mer Features (RF-Accuracy)")
    plt.tight_layout()
    fig_fi.savefig(results_dir / f"{stage_prefix}_top15_features.png", dpi=150)
    plt.close(fig_fi)

    return res_df


def build_stage_comparison(
    res_3class: pd.DataFrame, res_binary: pd.DataFrame
) -> pd.DataFrame:
    """Build side-by-side comparison table between 3-class and binary evaluation."""
    merged = pd.merge(
        res_3class[
            [
                "Model",
                "CV_Accuracy_Mean",
                "Test_Accuracy",
                "Balanced_Accuracy",
                "Macro_F1",
                "HUS_Recall",
                "HUS_F1",
            ]
        ],
        res_binary[
            [
                "Model",
                "CV_Accuracy_Mean",
                "Test_Accuracy",
                "Balanced_Accuracy",
                "Macro_F1",
                "High_Risk_H_Recall",
                "High_Risk_H_F1",
            ]
        ],
        on="Model",
        suffixes=("_3Class", "_Binary"),
    )
    merged["Test_Accuracy_Gain"] = (
        merged["Test_Accuracy_Binary"] - merged["Test_Accuracy_3Class"]
    ).round(3)
    merged["Balanced_Accuracy_Gain"] = (
        merged["Balanced_Accuracy_Binary"] - merged["Balanced_Accuracy_3Class"]
    ).round(3)
    merged["Macro_F1_Gain"] = (
        merged["Macro_F1_Binary"] - merged["Macro_F1_3Class"]
    ).round(3)
    return merged


def main() -> None:
    """Run two-stage leakage-free E. coli O157:H7 evaluation (3-class -> binary)."""
    X_train, X_test, train_meta, test_meta, cleaning_log = load_and_align_data()
    pd.DataFrame([cleaning_log]).to_csv(
        RESULTS_DIR / "rf_cleaning_log.csv", index=False
    )

    groups_train = train_meta.set_index(ID_COL)[GROUP_COL]
    train_t5_count = int(train_meta[GROUP_COL].nunique())
    test_t5_count = int(test_meta[GROUP_COL].nunique())

    print(
        f"Loaded E. coli O157:H7 dataset: {len(X_train)} train / {len(X_test)} test "
        f"isolates x {X_train.shape[1]} k-mer features."
    )
    print(
        f"Phylogenetic t5 clusters: {train_t5_count} train, {test_t5_count} test "
        f"(0 overlap, {train_t5_count + test_t5_count} total)."
    )
    print(f"Validation & cleaning log: {cleaning_log}\n")

    # Stage 1: 3-Class Clinical Outcome (SYMP: BD, D, HUS)
    y_train_3c = train_meta.set_index(ID_COL)[TARGET_3CLASS]
    y_test_3c = test_meta.set_index(ID_COL)[TARGET_3CLASS]
    print("Stage 1 (3-Class SYMP) distribution — Train:")
    print(y_train_3c.value_counts().to_string())
    print("Stage 1 (3-Class SYMP) distribution — Test:")
    print(y_test_3c.value_counts().to_string())
    print()

    res_3class = evaluate_stage(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_3c,
        y_test=y_test_3c,
        groups_train=groups_train,
        stage_prefix="rf_3class",
        stage_title="Stage 1 — 3-Class Clinical Outcome (SYMP)",
        focus_class="HUS",
        focus_metric_prefix="HUS",
    )

    # Stage 2: Binary Risk Assessment (SYMP H/L: H vs L)
    y_train_bin = train_meta.set_index(ID_COL)[TARGET_BINARY]
    y_test_bin = test_meta.set_index(ID_COL)[TARGET_BINARY]
    print("Stage 2 (Binary SYMP H/L) distribution — Train:")
    print(y_train_bin.value_counts().to_string())
    print("Stage 2 (Binary SYMP H/L) distribution — Test:")
    print(y_test_bin.value_counts().to_string())
    print()

    res_binary = evaluate_stage(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train_bin,
        y_test=y_test_bin,
        groups_train=groups_train,
        stage_prefix="rf_binary",
        stage_title="Stage 2 — Binary Risk Assessment (SYMP H/L)",
        focus_class="H",
        focus_metric_prefix="High_Risk_H",
    )

    # Side-by-side comparison summary
    comparison_df = build_stage_comparison(res_3class, res_binary)
    comparison_df.to_csv(RESULTS_DIR / "rf_3class_vs_binary_summary.csv", index=False)
    print("=== 3-Class vs. Binary Comparison Summary ===")
    print(comparison_df.to_string(index=False))
    print(
        "\nSaved cleaning log, 3-class & binary metrics, comparison summary, "
        "feature importances, and figures to results/."
    )


if __name__ == "__main__":
    main()
