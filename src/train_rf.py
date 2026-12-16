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
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline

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


def load_and_align_data(
    meta_path: Path, feat_path: Path
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load metadata and k-mer feature tables and align rows by sample ID."""
    meta = pd.read_csv(meta_path, sep="\t")
    feat = pd.read_csv(feat_path, sep="\t")

    feat = feat.set_index(feat.columns[0])
    meta = meta.set_index(ID_COL)
    common_ids = meta.index.intersection(feat.index)

    if len(common_ids) == 0:
        raise ValueError("No overlapping sample IDs found between metadata and features.")

    X = feat.loc[common_ids]
    y = meta.loc[common_ids, LABEL_COL]
    groups = meta.loc[common_ids, GROUP_COL]
    return X, y, groups


def main() -> None:
    """Run leakage-free grouped cross-validation and evaluate Random Forest models."""
    meta_path = DATA_DIR / "metadata.tsv"
    feat_path = DATA_DIR / "features.tsv"

    X, y, groups = load_and_align_data(meta_path, feat_path)
    print(f"Loaded {len(X)} isolates with {X.shape[1]} k-mer features.")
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

    models = {
        "Majority Baseline": DummyClassifier(
            strategy="most_frequent", random_state=RANDOM_SEED
        ),
        "Logistic Regression": make_pipeline(
            SelectKBest(chi2, k=k_best),
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        ),
        "RF-Accuracy (Default)": make_pipeline(
            SelectKBest(chi2, k=k_best),
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
        ),
        "RF-Balanced (Weighted)": make_pipeline(
            SelectKBest(chi2, k=k_best),
            RandomForestClassifier(
                n_estimators=200, class_weight="balanced", random_state=RANDOM_SEED
            ),
        ),
    }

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

    # Figure 2: Confusion matrix for Random Forest
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, ax=ax_cm, cmap="Blues", xticks_rotation=20
    )
    ax_cm.set_title("Confusion Matrix (Random Forest)")
    plt.tight_layout()
    fig_cm.savefig(RESULTS_DIR / "rf_confusion_matrix.png", dpi=150)

    # Figure 3: Top 15 predictive k-mer features
    selector = best_rf.named_steps["selectkbest"]
    rf_clf = best_rf.named_steps["randomforestclassifier"]
    selected_features = X.columns[selector.get_support()]
    importances = (
        pd.Series(rf_clf.feature_importances_, index=selected_features)
        .sort_values(ascending=False)
        .head(15)
    )

    fig_fi, ax_fi = plt.subplots(figsize=(7.5, 4.8))
    importances.iloc[::-1].plot(kind="barh", ax=ax_fi, color="#2a9d8f")
    ax_fi.set_xlabel("Gini Feature Importance")
    ax_fi.set_title("Top 15 Predictive K-mer Features (Random Forest)")
    plt.tight_layout()
    fig_fi.savefig(RESULTS_DIR / "rf_top15_features.png", dpi=150)

    print("\nSaved metrics and figures to results/.")


if __name__ == "__main__":
    main()