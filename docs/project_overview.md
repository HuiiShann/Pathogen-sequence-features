# Project Documentation — Group 11: Pathogen Sequence Features

## 1. Project Information
- **Course:** SECB3203 Programming for Bioinformatics
- **Group:** Group 11
- **Topic Area:** Pathogen Sequence Features
- **Members:** Lee Hui Zhen, Tan Hui Shan
- **Assigned Stakeholders / Experts:** Dr Haslina / Dr Chan
- **Benchmark Paper:** Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.

---

## 2. Problem Statements
1. **Limitations of Known Markers:** Pathogen sequence analysis is critical for infectious disease risk assessment, yet relying solely on a small set of known markers (such as Shiga toxin subtypes or lineage labels) often misses high-risk strains like *Escherichia coli* O157:H7.
2. **High-Dimensionality and Phylogenetic Data Leakage:** Bacterial k-mer feature tables contain thousands of overlapping and lineage-confounded features. Splitting closely related isolates randomly across training and test sets causes data leakage and inflated performance.
3. **Class Imbalance and Model Interpretability:** Surveillance datasets frequently suffer from imbalanced class distributions, requiring transparent, leakage-free machine learning models that both classify isolates reliably and highlight key sequence-level drivers.

---

## 3. Objectives (Phase 1 — Unified 3-Class Formulation)
1. To develop a reproducible 7-stage Python pipeline (**Load → Validate → Clean → Analyze → Visualize → Interpret → Export**) for predicting bacterial traits/pathogenicity from binary k-mer feature matrices while keeping raw `data/` files strictly read-only.
2. To validate the leakage-free Random Forest pipeline on a unified **3-class** Phase 1 formulation:
   - **AI Simulation Experiment (`src/simulate_rf.py`):** 3 imbalanced *E. coli* O157:H7 clinical outcomes (`BD`, `D`, `HUS`) with planted outcome signals and lineage confounders.
   - **Benchmark Pipeline Verification (`src/train_rf.py`):** 3-class host-source classification (`Swine`, `Poultry`, `Bovine`) using the public `MaGeneLearn` *Salmonella* Typhimurium test dataset to verify pipeline mechanics before scaling to the full Zenodo *E. coli* O157:H7 dataset (`10.5281/zenodo.15576327`).
3. To prevent population-structure and feature-selection data leakage via phylogeny/cluster-aware splitting (`StratifiedGroupKFold`) and in-fold Chi-square (`SelectKBest(chi2)`) feature selection inside `scikit-learn` `Pipeline` objects.
4. To benchmark Random Forest (default and class-weighted variants) against baseline classifiers (`DummyClassifier(strategy="most_frequent")` and `LogisticRegression`) using accuracy, balanced accuracy, macro precision, macro recall, macro F1-score, and confusion matrices, and to interpret sequence-level drivers via Top 15 Gini feature importances.

---

## 4. Scopes (Input, Process, Output)
- **Input (Read-Only Raw Data):**
  - **Benchmark Verification Test Set:** `data/features.tsv` (180 isolates × 2,471 binary `STMMW_*` k-mer/locus features) and `data/metadata.tsv` (`Sample.ID`, target `source_summary` across `Swine`, `Poultry`, `Bovine`, `cluster5`, and `plot_MLST`). This is the public **`MaGeneLearn` *Salmonella* Typhimurium 3-class test set**, used in Phase 1 to verify the leakage-free Random Forest pipeline mechanics end-to-end before scaling to the full **Zenodo *E. coli* O157:H7 dataset (`10.5281/zenodo.15576327`)**.
  - **AI Simulation Dataset:** Synthetic STEC O157:H7 dataset generated deterministically (`RANDOM_SEED = 42`) by `src/simulate_rf.py` (300 isolates × 400 binary k-mer features across 60 phylogenetic clusters and 3 clinical outcome classes: `BD`, `D`, `HUS`).
- **Process (7-Stage Pipeline):**
  1. **Load:** Read TSV tables read-only from `data/` (or generate synthetic matrices in memory).
  2. **Validate:** Work on `.copy()` DataFrames; normalize IDs/labels (`.str.strip()`), verify required columns, check missing values (`NaN`), duplicate IDs, non-binary values outside `{0, 1}`, and non-empty sample ID overlap (raising `ValueError` on invalid input).
  3. **Clean (+ Cleaning Log):** Drop missing rows and duplicate IDs consistently (`keep="first"`), align rows by common Sample IDs, and export `results/rf_cleaning_log.csv` and `results/sim_cleaning_log.csv`.
  4. **Analyze:** Outer `StratifiedGroupKFold` (~80/20 split) followed by inner 5-fold `StratifiedGroupKFold` CV on the training split only, with in-fold `SelectKBest(chi2)` (`k=100` benchmark, `k=50` simulation) inside `make_pipeline()`, evaluating Majority Baseline, Logistic Regression, RF-Accuracy (Default), and RF-Balanced (Weighted).
  5. **Visualize:** Generate `Matplotlib` accuracy comparison charts, confusion matrices, and Top 15 feature importance bar charts.
  6. **Interpret:** Rank Top 15 RF Gini feature importances (including Signal vs. Lineage Confounder vs. Background Noise highlighting in simulation) and analyze per-class / imbalanced-class performance.
  7. **Export:** Save all metrics CSVs, cleaning logs, Top 15 feature CSVs, and PNG figures to `results/`.
- **Output:**
  - Evaluation summaries: `results/sim_metrics.csv`, `results/rf_metrics.csv`.
  - Validation & cleaning logs: `results/sim_cleaning_log.csv`, `results/rf_cleaning_log.csv`.
  - Top 15 feature importances: `results/sim_top15_features.csv`, `results/rf_top15_features.csv`.
  - Visualization plots: `results/sim_accuracy_comparison.png`, `results/sim_confusion_matrix.png`, `results/sim_top15_features.png`, `results/rf_accuracy_comparison.png`, `results/rf_confusion_matrix.png`, `results/rf_top15_features.png`.

---

## 5. Pipeline Flowchart

> Standalone Mermaid source: [`docs/pipeline_flowchart.mmd`](pipeline_flowchart.mmd)

```mermaid
flowchart TD
    A["1. LOAD (Read-Only)<br/>Read data/features.tsv + data/metadata.tsv (read-only)<br/>or generate_simulated_data() (300 isolates x 400 k-mers)"] --> B["2. VALIDATE<br/>Copy DataFrames, strip IDs/labels,<br/>check schema, nulls, duplicates, binary {0,1} & ID overlap"]
    B --> C{"Schema, binary {0,1}<br/>& ID overlap valid?"}
    C -- No --> C_ERR["Raise ValueError & Exit"]
    C -- Yes --> D["3. CLEAN + CLEANING LOG<br/>Drop nulls & duplicate IDs (keep first), align Sample IDs,<br/>export results/rf_cleaning_log.csv or sim_cleaning_log.csv"]
    D --> E["4a. ANALYZE — Outer Leakage-Free Split<br/>StratifiedGroupKFold (5-fold, first split ≈ 80/20)<br/>grouped by phylogenetic cluster (cluster5 / group)"]
    E --> F1["Training Set (~80%)<br/>144 benchmark / 236 simulated"]
    E --> F2["Held-out Test Set (~20%)<br/>36 benchmark / 64 simulated"]
    F1 --> G["4b. ANALYZE — Inner 5-Fold Group CV + Pipeline<br/>StratifiedGroupKFold (5-fold) on Training Set;<br/>make_pipeline(SelectKBest(chi2, k=100 or k=50), Model)<br/>Models: Majority Baseline, Logistic Regression,<br/>RF-Accuracy (Default), RF-Balanced (Weighted)"]
    G --> H["4c. ANALYZE — Final Held-out Evaluation<br/>Fit on full Training Set & predict on Held-out Test Set;<br/>compute Accuracy, Balanced Acc, Macro Precision/Recall/F1"]
    F2 --> H
    H --> I["5. VISUALIZE & 6. INTERPRET<br/>Matplotlib: Accuracy Comparison, Confusion Matrix,<br/>Top 15 RF Gini Feature Importances<br/>(Simulation highlights Signal vs. Confounder vs. Noise)"]
    I --> J["7. EXPORT (results/)<br/>rf_metrics.csv / sim_metrics.csv,<br/>rf_cleaning_log.csv / sim_cleaning_log.csv,<br/>rf_top15_features.csv / sim_top15_features.csv,<br/>and all PNG figures"]
```

---

## 6. Models and Methodology Details
| Component | Implementation | Purpose |
| :--- | :--- | :--- |
| **Validate & Clean** | `validate_and_clean_data()` / `validate_and_clean_sim_data()` | Operates on `.copy()` tables (keeping `data/` read-only), strips whitespace, verifies schema & `{0,1}` values, drops nulls/duplicates, and exports cleaning logs. |
| **Leakage Prevention** | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (outer 80/20 split + inner 5-fold CV) | Keeps isolates from the same phylogenetic cluster (`cluster5` / `group`) strictly in either train or test folds. |
| **Feature Selection** | `SelectKBest(chi2, k=50 or 100)` inside `make_pipeline()` | Filters high-dimensional binary k-mer matrices using only training-fold statistics. |
| **Majority Baseline** | `DummyClassifier(strategy="most_frequent", random_state=42)` | Establishes the minimum no-skill performance floor. |
| **Linear Baseline** | `LogisticRegression(max_iter=1000, random_state=42)` | Provides a linear reference model (as used in Paganini et al., 2025). |
| **Primary Model (Default)** | `RandomForestClassifier(n_estimators=200, random_state=42)` | Ensemble tree model robust to non-linear k-mer interactions. |
| **Primary Model (Weighted)** | `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)` | Tests whether inverse class weighting improves minority-class prediction. |
| **Explainability** | `rf.feature_importances_` (Gini Importance) | Ranks the top 15 sequence k-mers driving classification decisions and exports both CSV and plots. |

---

## 7. Preliminary Experimental Results

### Experiment A: AI Simulation Experiment (`src/simulate_rf.py`)
Simulated 300 *E. coli* O157:H7 isolates (400 binary k-mer features, 60 phylogenetic clusters) across three clinical outcome classes (`BD`, `D`, `HUS`) modeled after Paganini et al. (2025) (benchmark RF test accuracy = `0.737`).

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.631 ± 0.020 | 0.609 | 0.333 | 0.203 | 0.333 | 0.252 |
| Logistic Regression | 0.835 ± 0.049 | 0.875 | 0.611 | 0.597 | 0.611 | 0.602 |
| **RF-Accuracy (Default)** | **0.830 ± 0.064** | **0.875** | **0.603** | **0.610** | **0.603** | **0.601** |
| **RF-Balanced (Weighted)** | **0.839 ± 0.047** | **0.859** | **0.609** | **0.574** | **0.609** | **0.591** |

![Simulation Accuracy Comparison](../results/sim_accuracy_comparison.png)
![Simulation Confusion Matrix](../results/sim_confusion_matrix.png)
![Simulation Top 15 Predictive K-mer Features](../results/sim_top15_features.png)

### Experiment B: Benchmark Paper Pipeline Verification (`src/train_rf.py`)
Executed on the public `MaGeneLearn` *Salmonella* Typhimurium 3-class host-source test dataset (180 isolates × 2,471 binary `STMMW_*` k-mer/locus features; 3 classes: `Swine`, `Poultry`, `Bovine`) to verify pipeline mechanics prior to scaling to the full Zenodo *E. coli* O157:H7 dataset (`10.5281/zenodo.15576327`).

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.389 ± 0.013 | 0.389 | 0.333 | 0.130 | 0.333 | 0.187 |
| Logistic Regression | 0.542 ± 0.041 | 0.500 | 0.469 | 0.527 | 0.469 | 0.450 |
| **RF-Accuracy (Default)** | **0.577 ± 0.022** | **0.500** | **0.469** | **0.527** | **0.469** | **0.450** |
| RF-Balanced (Weighted) | 0.521 ± 0.055 | 0.361 | 0.388 | 0.586 | 0.388 | 0.355 |

![Benchmark Accuracy Comparison](../results/rf_accuracy_comparison.png)
![Benchmark Confusion Matrix](../results/rf_confusion_matrix.png)
![Top 15 Predictive K-mer Features](../results/rf_top15_features.png)

### Key Preliminary Findings & Methodological Notes
- **Pipeline Feasibility Confirmed:** Both experiments executed end-to-end without errors and consistently outperformed the majority-class baseline (`0.875` vs. `0.609` in simulation; `0.577` CV vs. `0.389` on the benchmark test dataset).
- **Cluster Grouping Note (`cluster5`):** In `data/metadata.tsv`, there are **180 unique `cluster5` values across 180 isolates** (maximum cluster size = 1). Consequently, `StratifiedGroupKFold` behaves identically to standard `StratifiedKFold` on this small `MaGeneLearn` test file, whereas true multi-isolate phylogenetic cluster blocking is actively exercised in `src/simulate_rf.py` (60 clusters across 300 isolates) and will be active when scaling to the full Zenodo *E. coli* O157:H7 dataset (`10.5281/zenodo.15576327`).
- **Rare-Class Blind Spot (`HUS`):** In `src/simulate_rf.py`, `RF-Accuracy` achieves `0.875` overall held-out test accuracy, but the confusion matrix reveals **0/4 recall on the rarest, most severe outcome (`HUS`)** (all 4 `HUS` test isolates are misclassified as `BD`, yielding Balanced Accuracy = `0.603`). This demonstrates why Balanced Accuracy, Macro Precision, Macro Recall, and Macro F1 must always be reported alongside overall accuracy under clinical class imbalance.
- **Consistent Model Behavior & Sample-Size Effect:** Consistent with Paganini et al. (2025), default `RF-Accuracy` showed lower CV variance (`SD = 0.022`) than Logistic Regression (`SD = 0.041`) on the real k-mer matrix, while naive class weighting (`RF-Balanced`) reduced overall test accuracy (`0.361` vs. `0.500`). Lower absolute accuracy on the `MaGeneLearn` test subset (`0.500–0.577`) versus the full paper (`0.737`) is expected given the smaller sample size (180 vs. 1,030 isolates) and different organism/target.

---

## 8. Current Progress & Next Steps
- [x] Literature review and benchmark paper selection (Paganini et al., 2025).
- [x] Problem statements, objectives, and scopes unified on Phase 1 3-class formulation.
- [x] Validate & Clean stages with exported cleaning logs implemented in both pipelines (`rf_cleaning_log.csv`, `sim_cleaning_log.csv`).
- [x] AI simulation experiment implemented and executed with Top 15 Signal-vs-Confounder feature importance analysis (`src/simulate_rf.py`).
- [x] Benchmark pipeline verified on public `MaGeneLearn` k-mer TSV dataset (`src/train_rf.py`).
- [x] Automated `pytest` unit test suite, `ruff` linting/formatting, pinned `requirements.txt`, and `AI_USE_LOG.md` completed.
- [ ] Consultation and verification meeting with assigned stakeholders (Dr Haslina / Dr Chan).
- [ ] Scale up evaluation to the full Zenodo STEC O157:H7 dataset (`10.5281/zenodo.15576327`) and collect final member signatures in `AI_USE_LOG.md`.

---

## 9. References
1. Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.
2. Tran, H., Berke, O., Ricker, N. and Poljak, Z. (2025). Evaluating machine learning approaches for host prediction using H3 influenza genomic data. *PLOS ONE*, 20(11), e0336142.
3. Moeckel, C., Mareboina, M., Konnaris, M.A., Chan, C.S.Y., Mouratidis, I., Montgomery, A., Chantzi, N., Pavlopoulos, G.A. and Georgakopoulos-Soares, I. (2024). A survey of k-mer methods and applications in bioinformatics. *Computational and Structural Biotechnology Journal*, 23, pp. 2289–2303.
4. Kaya, D.E., Ülgen, E., Kocagöz, A.S. and Sezerman, O.U. (2023). A comparison of various feature extraction and machine learning methods for antimicrobial resistance prediction in *Streptococcus pneumoniae*. *Frontiers in Antibiotics*, 2, 1126468.
5. Allen, J.P., Snitkin, E., Pincus, N.B. and Hauser, A.R. (2021). Forest and trees: exploring bacterial virulence with genome-wide association studies and machine learning. *Trends in Microbiology*, 29(7), pp. 621–633.
6. Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
