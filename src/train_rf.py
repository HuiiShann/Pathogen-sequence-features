"""Group 11: Pathogen Sequence Feature Classification using Random Forest."""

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

# Dataset column configuration (matches MaGeneLearn test/dataset1_multiclass)
ID_COL = "Sample.ID"
LABEL_COL = "source_summary"
GROUP_COL = "cluster5"
RANDOM_SEED = 42


def _strip_string_series(series: pd.Series) -> pd.Series:
    """Strip surrounding whitespace on string values while preserving nulls."""
    cleaned = series.map(lambda v: v.strip() if isinstance(v, str) else v)
    return cleaned.replace("", pd.NA)


def validate_and_clean_data(
    meta_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    id_col: str = ID_COL,
    label_col: str = LABEL_COL,
    group_col: str = GROUP_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int | bool]]:
    """Validate and clean metadata and binary k-mer tables without mutating inputs."""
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

    # Normalize string IDs and labels without converting nulls to literal 'nan'
    meta[id_col] = _strip_string_series(meta[id_col])
    meta[label_col] = _strip_string_series(meta[label_col])
    meta[group_col] = _strip_string_series(meta[group_col])
    feat[feat_id_col] = _strip_string_series(feat[feat_id_col])

    # Count missing values across required metadata fields and feature matrix
    missing_found = int(
        meta[[id_col, label_col, group_col]].isna().sum().sum()
        + feat.isna().sum().sum()
    )
    meta = meta.dropna(subset=[id_col, label_col, group_col])
    feat = feat.dropna(subset=[feat_id_col, *feature_cols])

    # Remove duplicate sample IDs consistently (keep first occurrence)
    meta_dups = int(meta.duplicated(subset=[id_col], keep="first").sum())
    feat_dups = int(feat.duplicated(subset=[feat_id_col], keep="first").sum())
    duplicates_removed = meta_dups + feat_dups
    meta = meta.drop_duplicates(subset=[id_col], keep="first")
    feat = feat.drop_duplicates(subset=[feat_id_col], keep="first")

    # Align strictly on overlapping sample IDs
    meta_indexed = meta.set_index(id_col)
    feat_indexed = feat.set_index(feat_id_col)
    common_ids = meta_indexed.index.intersection(feat_indexed.index)
    if len(common_ids) == 0:
        raise ValueError(
            "No overlapping sample IDs found between metadata and features."
        )

    meta_aligned = meta_indexed.loc[common_ids].reset_index()
    feat_aligned = feat_indexed.loc[common_ids].reset_index()

    # Verify all k-mer features are binary {0, 1}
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


def load_and_align_data(
    meta_path: Path, feat_path: Path
) -> tuple[pd.DataFrame, pd.Series, pd.Series, dict[str, int | bool]]:
    """Load read-only TSVs, validate/clean, and return aligned X, y, groups, and log."""
    meta_raw = pd.read_csv(meta_path, sep="\t")
    feat_raw = pd.read_csv(feat_path, sep="\t")

    meta_clean, feat_clean, cleaning_log = validate_and_clean_data(meta_raw, feat_raw)

    feat_id_col = feat_clean.columns[0]
    X = feat_clean.set_index(feat_id_col)
    meta_idx = meta_clean.set_index(ID_COL)
    y = meta_idx[LABEL_COL]
    groups = meta_idx[GROUP_COL]
    return X, y, groups, cleaning_log


def build_models(
    k_best: int, seed: int = RANDOM_SEED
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
    """Run leakage-free grouped cross-validation and evaluate Random Forest models."""
    meta_path = DATA_DIR / "metadata.tsv"
    feat_path = DATA_DIR / "features.tsv"

    X, y, groups, cleaning_log = load_and_align_data(meta_path, feat_path)
    pd.DataFrame([cleaning_log]).to_csv(
        RESULTS_DIR / "rf_cleaning_log.csv", index=False
    )

    print(f"Loaded {len(X)} isolates with {X.shape[1]} k-mer features.")
    print(f"Validation & cleaning log: {cleaning_log}")
    print("Class distribution:")
    print(y.value_counts().to_string())
    print()

    # Phylogeny/cluster-aware train-test split to prevent data leakage
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    # Define baseline and supervised classifiers with in-fold Chi-square selection
    k_best = min(100, X.shape[1])
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    models = build_models(k_best=k_best, seed=RANDOM_SEED)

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
    res_df.to_csv(RESULTS_DIR / "rf_metrics.csv", index=False)
    print("=== Model Evaluation Summary ===")
    print(res_df.to_string(index=False))

    # Detailed per-class metrics for default Random Forest
    best_rf = models["RF-Accuracy (Default)"]
    y_pred_rf = best_rf.predict(X_test)
    print("\n=== Classification Report (RF-Accuracy) ===")
    print(classification_report(y_test, y_pred_rf, zero_division=0))

    # Figure 1: Cross-validation vs. held-out test accuracy comparison
    fig, ax = plt.subplots(figsize=(8, 4.5))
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
            "Logistic\nRegression",
            "RF-Accuracy\n(Default)",
            "RF-Balanced\n(Weighted)",
        ]
    )
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy")
    ax.set_title("Pathogen K-mer Classification: Random Forest vs. Baselines")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "rf_accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # Figure 2: Confusion matrix for Random Forest
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, ax=ax_cm, cmap="Blues", xticks_rotation=20
    )
    ax_cm.set_title("Confusion Matrix (Random Forest)")
    plt.tight_layout()
    fig_cm.savefig(RESULTS_DIR / "rf_confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    # Figure 3 + CSV: Top 15 predictive k-mer features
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
        }
    )
    top15_df.to_csv(RESULTS_DIR / "rf_top15_features.csv", index=False)

    fig_fi, ax_fi = plt.subplots(figsize=(7.5, 4.8))
    importances.iloc[::-1].plot(kind="barh", ax=ax_fi, color="#2a9d8f")
    ax_fi.set_xlabel("Gini Feature Importance")
    ax_fi.set_title("Top 15 Predictive K-mer Features (Random Forest)")
    plt.tight_layout()
    fig_fi.savefig(RESULTS_DIR / "rf_top15_features.png", dpi=150)
    plt.close(fig_fi)

    print(
        "\nSaved metrics, cleaning log, feature importances, and figures to results/."
    )


if __name__ == "__main__":
    main()
