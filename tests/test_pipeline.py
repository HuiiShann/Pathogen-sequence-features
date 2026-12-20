"""Unit tests for SECB3203 Group 11 leakage-free Random Forest pipelines."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.feature_selection import SelectKBest
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

import simulate_rf
import train_rf

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_load_and_align_ecoli_data_valid_and_read_only() -> None:
    """Loading E. coli TSVs handles R-style index, aligns splits, and leaves data/ untouched."""
    train_path = DATA_DIR / train_rf.TRAIN_META_FILENAME
    test_path = DATA_DIR / train_rf.TEST_META_FILENAME
    feat_path = DATA_DIR / train_rf.FEAT_FILENAME

    train_hash_before = _file_sha256(train_path)
    test_hash_before = _file_sha256(test_path)
    feat_hash_before = _file_sha256(feat_path)

    X_train, X_test, train_meta, test_meta, log = train_rf.load_and_align_data(
        train_path, test_path, feat_path
    )

    assert X_train.shape == (817, 1665)
    assert X_test.shape == (213, 1665)
    assert X_train.index.name == "SRA"
    assert X_test.index.name == "SRA"
    assert list(X_train.index) == list(train_meta["SRA"])
    assert list(X_test.index) == list(test_meta["SRA"])
    assert set(train_meta["SRA"]).isdisjoint(set(test_meta["SRA"]))
    assert set(train_meta["t5"]).isdisjoint(set(test_meta["t5"]))
    assert train_meta["t5"].nunique() == 508
    assert test_meta["t5"].nunique() == 119
    assert set(np.unique(X_train.to_numpy())).issubset({0, 1})
    assert set(np.unique(X_test.to_numpy())).issubset({0, 1})
    assert log == {
        "rows_in": 1030,
        "rows_out": 1030,
        "duplicates_removed": 0,
        "missing_found": 0,
        "non_binary_flagged": 0,
        "validation_passed": True,
    }

    assert _file_sha256(train_path) == train_hash_before
    assert _file_sha256(test_path) == test_hash_before
    assert _file_sha256(feat_path) == feat_hash_before


def test_validate_and_clean_immutability_and_counts() -> None:
    """Validation strips whitespace, removes duplicates/nulls, and never mutates inputs."""
    train_raw = pd.DataFrame(
        {
            "SRA": [" SRR1 ", "SRR1", "SRR2", "SRR3"],
            "t5": [" C1 ", "C1", "C2", "C3"],
            "SYMP": [" BD ", "BD", "D", None],
            "SYMP H/L": [" H ", "H", "L", "H"],
        }
    )
    test_raw = pd.DataFrame(
        {
            "SRA": [" SRR4 ", "SRR4"],
            "t5": [" C4 ", "C4"],
            "SYMP": [" HUS ", "HUS"],
            "SYMP H/L": [" H ", "H"],
        }
    )
    feat_raw = pd.DataFrame(
        {"k1": [1, 0, 0, 1, 1], "k2": [0, 1, 1, 0, 1]},
        index=pd.Index(["SRR1", " SRR2 ", "SRR2", "SRR3", "SRR4"], name="SRA"),
    )

    train_snapshot = train_raw.copy(deep=True)
    test_snapshot = test_raw.copy(deep=True)
    feat_snapshot = feat_raw.copy(deep=True)

    train_clean, test_clean, feat_clean, log = train_rf.validate_and_clean_data(
        train_raw, test_raw, feat_raw
    )

    # Input DataFrames must remain completely unchanged
    assert train_raw.equals(train_snapshot)
    assert test_raw.equals(test_snapshot)
    assert feat_raw.equals(feat_snapshot)

    assert list(train_clean["SRA"]) == ["SRR1", "SRR2"]
    assert list(train_clean["SYMP"]) == ["BD", "D"]
    assert list(test_clean["SRA"]) == ["SRR4"]
    assert list(test_clean["SYMP"]) == ["HUS"]
    assert list(feat_clean.index) == ["SRR1", "SRR2", "SRR4"]
    assert log == {
        "rows_in": 6,
        "rows_out": 3,
        "duplicates_removed": 3,
        "missing_found": 1,
        "non_binary_flagged": 0,
        "validation_passed": True,
    }


def test_cleaning_idempotency_ecoli_and_simulation() -> None:
    """Running validation/cleaning twice produces identical DataFrames."""
    train_raw = pd.DataFrame(
        {
            "SRA": [" SRR1 ", "SRR1", "SRR2"],
            "t5": [" C1 ", "C1", "C2"],
            "SYMP": [" BD ", "BD", "D"],
            "SYMP H/L": [" H ", "H", "L"],
        }
    )
    test_raw = pd.DataFrame(
        {
            "SRA": [" SRR3 "],
            "t5": [" C3 "],
            "SYMP": [" HUS "],
            "SYMP H/L": [" H "],
        }
    )
    feat_raw = pd.DataFrame(
        {"k1": [1, 0, 1], "k2": [0, 1, 0]},
        index=pd.Index(["SRR1", "SRR2", "SRR3"], name="SRA"),
    )

    tr1, te1, f1, log1 = train_rf.validate_and_clean_data(train_raw, test_raw, feat_raw)
    tr2, te2, f2, log2 = train_rf.validate_and_clean_data(tr1, te1, f1)

    assert tr2.equals(tr1)
    assert te2.equals(te1)
    assert f2.equals(f1)
    assert log1["validation_passed"] is True
    assert log2["duplicates_removed"] == 0
    assert log2["missing_found"] == 0
    assert log2["rows_in"] == log2["rows_out"] == 3

    meta_sim, feat_sim = simulate_rf.generate_simulated_data(
        n_samples=60, n_kmers=50, seed=42
    )
    meta_once, feat_once, log_once = simulate_rf.validate_and_clean_sim_data(
        meta_sim, feat_sim
    )
    meta_twice, feat_twice, log_twice = simulate_rf.validate_and_clean_sim_data(
        meta_once, feat_once
    )

    assert meta_twice.equals(meta_once)
    assert feat_twice.equals(feat_once)
    assert log_once["validation_passed"] is True
    assert log_twice["duplicates_removed"] == 0
    assert log_twice["missing_found"] == 0
    assert log_twice["rows_in"] == log_twice["rows_out"] == 60


def test_boundary_t5_cluster_overlap_raises_value_error() -> None:
    """Shared t5 phylogenetic cluster between train and test raises ValueError."""
    train_meta = pd.DataFrame(
        {
            "SRA": ["SRR1"],
            "t5": ["C_SHARED"],
            "SYMP": ["BD"],
            "SYMP H/L": ["H"],
        }
    )
    test_meta = pd.DataFrame(
        {
            "SRA": ["SRR2"],
            "t5": ["C_SHARED"],
            "SYMP": ["D"],
            "SYMP H/L": ["L"],
        }
    )
    feat = pd.DataFrame({"k1": [1, 0]}, index=pd.Index(["SRR1", "SRR2"], name="SRA"))

    with pytest.raises(ValueError, match="overlapping t5 cluster"):
        train_rf.validate_and_clean_data(train_meta, test_meta, feat)


def test_boundary_sra_id_overlap_raises_value_error() -> None:
    """Shared SRA ID between train and test raises ValueError."""
    train_meta = pd.DataFrame(
        {"SRA": ["SRR1"], "t5": ["C1"], "SYMP": ["BD"], "SYMP H/L": ["H"]}
    )
    test_meta = pd.DataFrame(
        {"SRA": ["SRR1"], "t5": ["C2"], "SYMP": ["D"], "SYMP H/L": ["L"]}
    )
    feat = pd.DataFrame({"k1": [1]}, index=pd.Index(["SRR1"], name="SRA"))

    with pytest.raises(ValueError, match="overlapping SRA ID"):
        train_rf.validate_and_clean_data(train_meta, test_meta, feat)


def test_boundary_incomplete_id_alignment_raises_value_error() -> None:
    """Metadata SRA IDs missing from the feature matrix raise ValueError."""
    train_meta = pd.DataFrame(
        {"SRA": ["SRR1"], "t5": ["C1"], "SYMP": ["BD"], "SYMP H/L": ["H"]}
    )
    test_meta = pd.DataFrame(
        {"SRA": ["SRR_MISSING"], "t5": ["C2"], "SYMP": ["D"], "SYMP H/L": ["L"]}
    )
    feat = pd.DataFrame({"k1": [1]}, index=pd.Index(["SRR1"], name="SRA"))

    with pytest.raises(ValueError, match="Incomplete ID alignment"):
        train_rf.validate_and_clean_data(train_meta, test_meta, feat)


def test_boundary_missing_required_columns_raises_value_error() -> None:
    """Missing required metadata columns raises ValueError."""
    train_meta = pd.DataFrame({"SRA": ["SRR1"], "t5": ["C1"], "SYMP": ["BD"]})
    test_meta = pd.DataFrame(
        {"SRA": ["SRR2"], "t5": ["C2"], "SYMP": ["D"], "SYMP H/L": ["L"]}
    )
    feat = pd.DataFrame({"k1": [1, 0]}, index=pd.Index(["SRR1", "SRR2"], name="SRA"))

    with pytest.raises(ValueError, match="Missing required train metadata column"):
        train_rf.validate_and_clean_data(train_meta, test_meta, feat)


def test_boundary_non_binary_features_raises_value_error() -> None:
    """Feature values outside {0, 1} are flagged and raise ValueError."""
    train_meta = pd.DataFrame(
        {"SRA": ["SRR1"], "t5": ["C1"], "SYMP": ["BD"], "SYMP H/L": ["H"]}
    )
    test_meta = pd.DataFrame(
        {"SRA": ["SRR2"], "t5": ["C2"], "SYMP": ["D"], "SYMP H/L": ["L"]}
    )
    feat = pd.DataFrame({"k1": [0, 2]}, index=pd.Index(["SRR1", "SRR2"], name="SRA"))

    with pytest.raises(ValueError, match="non-binary feature value"):
        train_rf.validate_and_clean_data(train_meta, test_meta, feat)


def test_leakage_free_pipeline_structure_unfitted_selector() -> None:
    """All E. coli models and supervised simulation models wrap an unfitted SelectKBest."""
    for name, clf in train_rf.build_models(k_best=100, seed=42).items():
        assert isinstance(clf, Pipeline), f"{name} must be a Pipeline"
        selector = clf.named_steps["selectkbest"]
        assert isinstance(selector, SelectKBest)
        with pytest.raises(NotFittedError):
            check_is_fitted(selector)

    for name, clf in simulate_rf.build_models(k_best=50, seed=42).items():
        if name == "Majority Baseline":
            continue
        assert isinstance(clf, Pipeline)
        selector = clf.named_steps["selectkbest"]
        assert isinstance(selector, SelectKBest)
        with pytest.raises(NotFittedError):
            check_is_fitted(selector)


def test_categorize_sim_kmer_groups() -> None:
    """Simulated k-mer index ranges map cleanly to Signal, Confounder, and Noise."""
    assert simulate_rf.categorize_sim_kmer("kmer_001") == "Planted Outcome Signal"
    assert simulate_rf.categorize_sim_kmer("kmer_030") == "Planted Outcome Signal"
    assert simulate_rf.categorize_sim_kmer("kmer_031") == "Lineage Confounder"
    assert simulate_rf.categorize_sim_kmer("kmer_044") == "Lineage Confounder"
    assert simulate_rf.categorize_sim_kmer("kmer_045") == "Background Noise"
    assert simulate_rf.categorize_sim_kmer("kmer_400") == "Background Noise"
