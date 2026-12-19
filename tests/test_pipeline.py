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


def test_load_and_align_data_valid_and_read_only() -> None:
    """Loading benchmark TSVs returns aligned matrices, clean log, and leaves data/ untouched."""
    meta_path = DATA_DIR / "metadata.tsv"
    feat_path = DATA_DIR / "features.tsv"

    meta_hash_before = _file_sha256(meta_path)
    feat_hash_before = _file_sha256(feat_path)

    X, y, groups, log = train_rf.load_and_align_data(meta_path, feat_path)

    assert len(X) == 180
    assert X.shape[1] == 2471
    assert list(X.index) == list(y.index) == list(groups.index)
    assert set(np.unique(X.to_numpy())).issubset({0, 1})
    assert log == {
        "rows_in": 180,
        "rows_out": 180,
        "duplicates_removed": 0,
        "missing_found": 0,
        "non_binary_flagged": 0,
        "validation_passed": True,
    }
    assert _file_sha256(meta_path) == meta_hash_before
    assert _file_sha256(feat_path) == feat_hash_before


def test_validate_and_clean_counts_duplicates_and_missing() -> None:
    """Validation strips whitespace, removes duplicates/nulls, and logs exact counts."""
    meta_raw = pd.DataFrame(
        {
            "Sample.ID": [" S1 ", "S1", "S2", "S3"],
            "source_summary": [" Swine ", "Swine", "Poultry", None],
            "cluster5": ["C1", "C1", "C2", "C3"],
        }
    )
    feat_raw = pd.DataFrame(
        {
            "Sample.ID": ["S1", " S2 ", "S2", "S3"],
            "k1": [1, 0, 0, 1],
            "k2": [0, 1, 1, 0],
        }
    )

    meta_snapshot = meta_raw.copy(deep=True)
    feat_snapshot = feat_raw.copy(deep=True)

    meta_clean, feat_clean, log = train_rf.validate_and_clean_data(meta_raw, feat_raw)

    # Input DataFrames must remain completely unchanged
    assert meta_raw.equals(meta_snapshot)
    assert feat_raw.equals(feat_snapshot)

    assert list(meta_clean["Sample.ID"]) == ["S1", "S2"]
    assert list(meta_clean["source_summary"]) == ["Swine", "Poultry"]
    assert list(feat_clean["Sample.ID"]) == ["S1", "S2"]
    assert log == {
        "rows_in": 4,
        "rows_out": 2,
        "duplicates_removed": 2,
        "missing_found": 1,
        "non_binary_flagged": 0,
        "validation_passed": True,
    }


def test_cleaning_idempotency_benchmark_and_simulation() -> None:
    """Running validation/cleaning twice produces identical DataFrames (clean(clean(df)) == clean(df))."""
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


def test_boundary_empty_overlap_raises_value_error() -> None:
    """Empty Sample.ID overlap between metadata and features raises ValueError."""
    meta = pd.DataFrame(
        {
            "Sample.ID": ["A1", "A2"],
            "source_summary": ["Swine", "Bovine"],
            "cluster5": ["1", "2"],
        }
    )
    feat = pd.DataFrame({"Sample.ID": ["B1", "B2"], "k1": [0, 1]})

    with pytest.raises(ValueError, match="No overlapping sample IDs"):
        train_rf.validate_and_clean_data(meta, feat)


def test_boundary_missing_required_columns_raises_value_error() -> None:
    """Missing required metadata columns raises ValueError."""
    meta = pd.DataFrame({"Sample.ID": ["A1"], "cluster5": ["1"]})
    feat = pd.DataFrame({"Sample.ID": ["A1"], "k1": [1]})

    with pytest.raises(ValueError, match="Missing required metadata column"):
        train_rf.validate_and_clean_data(meta, feat)


def test_boundary_non_binary_features_raises_value_error() -> None:
    """Feature values outside {0, 1} are flagged and raise ValueError."""
    meta = pd.DataFrame(
        {
            "Sample.ID": ["A1", "A2"],
            "source_summary": ["Swine", "Bovine"],
            "cluster5": ["1", "2"],
        }
    )
    feat = pd.DataFrame({"Sample.ID": ["A1", "A2"], "k1": [0, 2]})

    with pytest.raises(ValueError, match="non-binary feature value"):
        train_rf.validate_and_clean_data(meta, feat)


def test_leakage_free_pipeline_structure_unfitted_selector() -> None:
    """Supervised models wrap an unfitted SelectKBest inside a sklearn Pipeline."""
    for models in (
        train_rf.build_models(k_best=100, seed=42),
        simulate_rf.build_models(k_best=50, seed=42),
    ):
        for name, clf in models.items():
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
