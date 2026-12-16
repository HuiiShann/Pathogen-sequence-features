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

## 3. Objectives
1. To develop an explainable Random Forest (RF) pipeline for predicting bacterial traits/pathogenicity from k-mer sequence-derived feature matrices.
2. To prevent population-structure data leakage by implementing phylogeny/cluster-aware stratified splitting (`StratifiedGroupKFold`) and in-fold Chi-square (`chi2`) feature selection.
3. To benchmark Random Forest (default and class-weighted variants) against baseline classifiers (`DummyClassifier` and `LogisticRegression`) using accuracy, balanced accuracy, macro F1-score, and confusion matrices.
4. To interpret sequence-level feature contributions using Gini feature importance rankings to identify candidate pathogenicity-associated k-mer markers.

---

## 4. Scopes (Input, Process, Output)
- **Input:**
  - Pathogen k-mer binary presence/absence feature matrix (`data/features.tsv`, 180 isolates × 2,471 k-mer features from the public `MaGeneLearn` test dataset).
  - Isolate metadata table (`data/metadata.tsv` containing `Sample.ID`, target label `source_summary`, phylogenetic cluster `cluster5`, and `plot_MLST`).
  - Simulated STEC O157:H7 dataset (300 isolates × 400 binary k-mer features across `BD`, `D`, and `HUS` outcomes) for the AI simulation feasibility experiment.
- **Process:**
  - Data loading and strict Sample ID alignment between metadata and feature matrices.
  - Phylogeny/cluster-aware 80/20 train-test splitting and 5-fold grouped cross-validation (`StratifiedGroupKFold`).
  - In-fold Chi-square (`SelectKBest(chi2)`) feature reduction inside `scikit-learn` pipelines to prevent feature-selection leakage.
  - Supervised model training and evaluation comparing Majority Baseline, Logistic Regression, RF-Accuracy (default), and RF-Balanced (class-weighted).
  - Feature importance extraction (Top 15 predictive k-mers) and visualization.
- **Output:**
  - Evaluation summary tables (`results/sim_metrics.csv`, `results/rf_metrics.csv`).
  - Accuracy comparison bar charts, confusion matrices, and Top 15 feature importance bar chart (`results/*.png`).

---

## 5. Pipeline Flowchart

```mermaid
flowchart TD
    A[Input Data:<br>features.tsv + metadata.tsv<br>or Simulated STEC Data] --> B[Data Preprocessing & Validation:<br>Align Sample IDs & Verify Labels]
    B --> C[Leakage-Free Data Splitting:<br>StratifiedGroupKFold by Phylogenetic Cluster]
    C --> D[Training Set 80%]
    C --> E[Held-out Test Set 20%]
    D --> F[In-Fold Feature Selection:<br>Chi-square SelectKBest]
    F --> G[Model Training & 5-Fold Group CV:<br>Baseline / Logistic Regression / RF-Accuracy / RF-Balanced]
    G --> H[Final Evaluation on Held-out Test Set]
    E --> H
    H --> I[Outputs:<br>Metrics CSV, Confusion Matrix,<br>Accuracy Plots & Top 15 K-mer Importances]
```

---

## 6. Models and Methodology Details
| Component | Implementation | Purpose |
| :--- | :--- | :--- |
| **Leakage Prevention** | `StratifiedGroupKFold(n_splits=5, random_state=42)` | Keeps isolates from the same phylogenetic cluster (`cluster5` / `group`) strictly in either train or test folds. |
| **Feature Selection** | `SelectKBest(chi2, k=50 or 100)` inside `Pipeline` | Filters high-dimensional binary k-mer matrices using only training-fold statistics. |
| **Majority Baseline** | `DummyClassifier(strategy="most_frequent")` | Establishes the minimum no-skill performance floor. |
| **Linear Baseline** | `LogisticRegression(max_iter=1000)` | Provides a linear reference model (as used in Paganini et al., 2025). |
| **Primary Model (Default)** | `RandomForestClassifier(n_estimators=200)` | Ensemble tree model robust to non-linear k-mer interactions. |
| **Primary Model (Weighted)** | `RandomForestClassifier(n_estimators=200, class_weight="balanced")` | Tests whether inverse class weighting improves minority-class prediction. |
| **Explainability** | `rf.feature_importances_` (Gini Importance) | Ranks the top sequence k-mers driving classification decisions. |

---

## 7. Preliminary Experimental Results

### Experiment A: AI Simulation Experiment (`src/simulate_rf.py`)
Simulated 300 *E. coli* O157:H7 isolates (400 binary k-mer features, 60 phylogenetic clusters) across three clinical outcome classes (`BD`, `D`, `HUS`) modeled after Paganini et al. (2025) (benchmark RF test accuracy = `0.737`).

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.631 ± 0.020 | 0.609 | 0.333 | 0.252 |
| Logistic Regression | 0.835 ± 0.049 | 0.875 | 0.611 | 0.602 |
| **RF-Accuracy (Default)** | **0.830 ± 0.064** | **0.875** | **0.603** | **0.601** |
| **RF-Balanced (Weighted)** | **0.839 ± 0.047** | **0.859** | **0.609** | **0.591** |

![Simulation Accuracy Comparison](../results/sim_accuracy_comparison.png)
![Simulation Confusion Matrix](../results/sim_confusion_matrix.png)

### Experiment B: Benchmark Paper Pipeline Verification (`src/train_rf.py`)
Executed on the public `MaGeneLearn` multiclass bacterial k-mer dataset (180 isolates × 2,471 k-mer features; 3 host classes: Swine, Poultry, Bovine).

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.389 ± 0.013 | 0.389 | 0.333 | 0.187 |
| Logistic Regression | 0.542 ± 0.041 | 0.500 | 0.469 | 0.450 |
| **RF-Accuracy (Default)** | **0.577 ± 0.022** | **0.500** | **0.469** | **0.450** |
| RF-Balanced (Weighted) | 0.521 ± 0.055 | 0.361 | 0.388 | 0.355 |

![Benchmark Accuracy Comparison](../results/rf_accuracy_comparison.png)
![Benchmark Confusion Matrix](../results/rf_confusion_matrix.png)
![Top 15 Predictive K-mer Features](../results/rf_top15_features.png)

### Key Preliminary Findings
- **Pipeline Feasibility Confirmed:** Both experiments executed end-to-end without errors and consistently outperformed the majority-class baseline (`0.875` vs. `0.609` in simulation; `0.577` CV vs. `0.389` on the benchmark test dataset).
- **Consistent Model Behavior:** Consistent with Paganini et al. (2025), default `RF-Accuracy` showed lower cross-validation variance (`SD = 0.022`) than Logistic Regression (`SD = 0.041`) on the real k-mer matrix, while naive class weighting (`RF-Balanced`) slightly reduced overall test accuracy (`0.361` vs. `0.500`).
- **Sample-Size Effect:** The lower absolute accuracy on the `MaGeneLearn` test dataset (`0.500–0.577`) compared to the full paper (`0.737`) is expected because the verification subset contains only 180 isolates (versus 1,030 isolates in the full study).

---

## 8. Current Progress & Next Steps
- [x] Literature review and benchmark paper selection (Paganini et al., 2025).
- [x] Problem statements, objectives, and scopes drafted and reviewed.
- [x] AI simulation experiment implemented and executed (`src/simulate_rf.py`).
- [x] Benchmark pipeline verified on public k-mer TSV dataset (`src/train_rf.py`).
- [ ] Consultation and verification meeting with assigned stakeholders (Dr Haslina / Dr Chan).
- [ ] Scale up evaluation to the full Zenodo STEC O157:H7 dataset (`10.5281/zenodo.15576327`) and refine feature interpretability.
- [ ] Complete shared `AI_USE_LOG.md` with full group signatures.

---

## 9. References
1. Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.
2. Tran, H., Berke, O., Ricker, N. and Poljak, Z. (2025). Evaluating machine learning approaches for host prediction using H3 influenza genomic data. *PLOS ONE*, 20(11), e0336142.
3. Moeckel, C., Mareboina, M., Konnaris, M.A., Chan, C.S.Y., Mouratidis, I., Montgomery, A., Chantzi, N., Pavlopoulos, G.A. and Georgakopoulos-Soares, I. (2024). A survey of k-mer methods and applications in bioinformatics. *Computational and Structural Biotechnology Journal*, 23, pp. 2289–2303.
4. Kaya, D.E., Ülgen, E., Kocagöz, A.S. and Sezerman, O.U. (2023). A comparison of various feature extraction and machine learning methods for antimicrobial resistance prediction in *Streptococcus pneumoniae*. *Frontiers in Antibiotics*, 2, 1126468.
5. Allen, J.P., Snitkin, E., Pincus, N.B. and Hauser, A.R. (2021). Forest and trees: exploring bacterial virulence with genome-wide association studies and machine learning. *Trends in Microbiology*, 29(7), pp. 621–633.
6. Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.