"""Group 11: AI Simulation Experiment replicating Paganini et al. (2025) RF workflow."""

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

ROOT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
BENCHMARK_RF_ACC = 0.737  # Paganini et al. (2025) RF-Accuracy test benchmark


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
            "SRA": [f"SRR_SYN_{i + 1:04d}" for i in range(n_samples)],
            "outcome": outcomes,
            "group": groups,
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
    feat_df.insert(0, "sample_id", meta["SRA"])
    return meta, feat_df


def main() -> None:
    """Run leakage-free grouped CV and evaluate Random Forest on simulated data."""
    meta_df, feat_df = generate_simulated_data(
        n_samples=300, n_kmers=400, seed=RANDOM_SEED
    )

    X = feat_df.drop(columns=["sample_id"])
    y = meta_df["outcome"]
    groups = meta_df["group"]

    print(f"Simulated {len(X)} isolates with {X.shape[1]} binary k-mer features.")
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
    models = {
        "Majority Baseline": DummyClassifier(
            strategy="most_frequent", random_state=RANDOM_SEED
        ),
        "Logistic Regression": make_pipeline(
            SelectKBest(chi2, k=50),
            LogisticRegression(max_iter=1000, random_state=RANDOM_SEED),
        ),
        "RF-Accuracy (Default)": make_pipeline(
            SelectKBest(chi2, k=50),
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_SEED),
        ),
        "RF-Balanced (Weighted)": make_pipeline(
            SelectKBest(chi2, k=50),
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

    # Figure 2: Confusion matrix for simulated Random Forest
    fig_cm, ax_cm = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred_rf, ax=ax_cm, cmap="Blues", xticks_rotation=20
    )
    ax_cm.set_title("Confusion Matrix (Simulated RF)")
    plt.tight_layout()
    fig_cm.savefig(RESULTS_DIR / "sim_confusion_matrix.png", dpi=150)

    print("\nSaved simulation metrics and figures to results/.")


if __name__ == "__main__":
    main()