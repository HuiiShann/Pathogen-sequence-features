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
3. **Rare-Class Clinical Imbalance and Interpretability:** Severe outcomes such as Hemolytic Uremic Syndrome (`HUS`) are rare in clinical surveillance cohorts (`44 / 1,030` isolates, ~4.3%), causing standard 3-class classifiers to miss `HUS` cases unless evaluated carefully and paired with clinically actionable High/Low risk screening.

---

## 3. Objectives (Two-Stage Evaluation Formulation)
1. To develop a reproducible 7-stage Python pipeline (**Load → Validate → Clean → Analyze → Visualize → Interpret → Export**) for predicting *E. coli* O157:H7 clinical outcomes from binary k-mer feature matrices while keeping all raw `data/` files strictly read-only.
2. To run a **two-stage evaluation** on the real *E. coli* O157:H7 dataset (`jpaganini/rf_0157`, `1,030` isolates × `1,665` MUVR k-mers) alongside the controlled AI simulation (`src/simulate_rf.py`):
   - **Stage 1 — 3-Class Clinical Outcome (`SYMP`: `BD`, `D`, `HUS`):** Reproduces the rare-class bottleneck (`HUS` has only `35` train / `9` test isolates) and measures per-class `HUS` recall/F1 alongside macro metrics.
   - **Stage 2 — Binary Risk Assessment (`SYMP H/L`: `H` vs. `L`, where `H = BD + HUS`, `L = D`):** Uses the exact same features and cluster-isolated split to demonstrate clinically actionable High/Low risk screening.
3. To prevent population-structure and feature-selection data leakage via cluster-isolated splitting (official `t5` phylogenetic split with `0` train/test cluster overlap + inner 5-fold `StratifiedGroupKFold` grouped by `t5`) and in-fold Chi-square (`SelectKBest(chi2)`) feature selection inside `scikit-learn` `Pipeline` objects.
4. To benchmark Random Forest (default `RF-Accuracy` and class-weighted `RF-Balanced`) against `DummyClassifier(strategy="most_frequent")` and `LogisticRegression`, and to interpret sequence-level drivers via Top 15 Gini k-mer feature importances.

---

## 4. Scopes — Input / Process / Output Comparison

| Dimension | Real *E. coli* O157:H7 Pipeline (`src/train_rf.py`) | AI Simulation Pipeline (`src/simulate_rf.py`) |
| :--- | :--- | :--- |
| **Input** | Strictly read-only TSVs in `data/` (`jpaganini/rf_0157`):<br>• `data/2023_jp_complete_muvr_rf_max.tsv` (`1,030 × 1,665` binary MUVR DNA k-mers; R-style unnamed index loaded via `index_col=0` as `SRA`)<br>• `data/2023_train_set_jp.tsv` (`817` rows; `508` `t5` clusters; `SYMP`: `BD=476, D=306, HUS=35`; `SYMP H/L`: `H=511, L=306`)<br>• `data/2023_test_set_jp.tsv` (`213` rows; `119` `t5` clusters; `SYMP`: `BD=123, D=81, HUS=9`; `SYMP H/L`: `H=132, L=81`) | Deterministic in-memory synthetic dataset (`generate_simulated_data(n_samples=300, n_kmers=400, seed=42)`):<br>• `300` isolates × `400` binary k-mers (`kmer_001`–`kmer_030` planted outcome signal; `kmer_031`–`kmer_044` lineage confounders; `kmer_045`–`kmer_400` background noise)<br>• `60` phylogenetic clusters (`CLUST_01`–`CLUST_60`), `7` lineages<br>• `3` classes (`outcome`): `BD=188`, `D=96`, `HUS=16` |
| **Process** | 1. **Load:** Read 3 TSVs read-only (`index_col=0` for features).<br>2. **Validate:** Work on `.copy()` tables; strip whitespace on `SRA`, `t5`, `SYMP`, `SYMP H/L`; verify schema, nulls, duplicates, binary `{0, 1}` values, 100% ID alignment, and **0 overlap** on train/test `SRA` and `t5` (`ValueError` on violation).<br>3. **Clean:** Drop nulls/duplicates (`keep="first"`), align splits, export `rf_cleaning_log.csv`.<br>4. **Analyze (2 Stages):** Official `t5`-isolated split (`817/213`) + inner 5-fold `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `t5`; all 4 models inside `make_pipeline(SelectKBest(chi2, k=min(100, X.shape[1])), Model)` (`DummyClassifier`, `RF-Accuracy` `n_estimators=200`, `RF-Balanced` `class_weight="balanced"`, `LogisticRegression` `max_iter=1000`) run for **Stage 1 (`SYMP`)** and **Stage 2 (`SYMP H/L`)**.<br>5. **Visualize & 6. Interpret:** Matplotlib figures (`plt.close(fig)`), Top 15 Gini k-mers (full DNA sequences in CSV, compact `kmer_01 (PREFIX...)` plot labels), and side-by-side 3-class vs. binary gain analysis.<br>7. **Export:** Write all CSVs and PNGs to `results/`. | 1. **Load:** Generate synthetic metadata & binary k-mer DataFrames.<br>2. **Validate:** Work on `.copy()` tables; strip whitespace on `SRA`, `outcome`, `group`; verify schema, nulls, duplicates, binary `{0, 1}` values, and non-empty ID overlap.<br>3. **Clean:** Drop nulls/duplicates (`keep="first"`), align IDs, export `sim_cleaning_log.csv`.<br>4. **Analyze:** Outer `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` (`236` train / `64` test) + inner 5-fold `StratifiedGroupKFold` grouped by `group`; `DummyClassifier` + 3 supervised models inside `make_pipeline(SelectKBest(chi2, k=50), Model)` (`LogisticRegression`, `RF-Accuracy`, `RF-Balanced`).<br>5. **Visualize & 6. Interpret:** Matplotlib accuracy chart (with Paganini et al. 2025 `0.737` benchmark line), confusion matrix, and color-coded Top 15 Gini k-mers (Signal vs. Confounder vs. Noise).<br>7. **Export:** Write all CSVs and PNGs to `results/`. |
| **Output** | • `results/rf_cleaning_log.csv`<br>• **Stage 1 (`SYMP`):** `results/rf_3class_metrics.csv`, `results/rf_3class_accuracy_comparison.png`, `results/rf_3class_confusion_matrix.png`, `results/rf_3class_top15_features.csv`, `results/rf_3class_top15_features.png`<br>• **Stage 2 (`SYMP H/L`):** `results/rf_binary_metrics.csv`, `results/rf_binary_accuracy_comparison.png`, `results/rf_binary_confusion_matrix.png`, `results/rf_binary_top15_features.csv`, `results/rf_binary_top15_features.png`<br>• **Comparison:** `results/rf_3class_vs_binary_summary.csv` | • `results/sim_cleaning_log.csv`<br>• `results/sim_metrics.csv`<br>• `results/sim_accuracy_comparison.png`<br>• `results/sim_confusion_matrix.png`<br>• `results/sim_top15_features.csv`<br>• `results/sim_top15_features.png` |

---

## 5. Pipeline Flowchart

![Pipeline Flowchart](pipeline_flowchart.png)

> Standalone Mermaid source: [`docs/pipeline_flowchart.mmd`](pipeline_flowchart.mmd)

<details>
<summary>View Mermaid source</summary>

```mermaid
%%{init: {'theme': 'base', 'themeVariables': { 'lineColor': '#7f7f7f', 'fontFamily': 'Arial, sans-serif' }}}%%
flowchart TD
    START([Start])
    LOAD[/"<b>Load input data</b><br/>Real TSVs (1,030 × 1,665) or sim (300 × 400)"/]
    VAL["<b>Validate & clean</b><br/>Strip text, check {0, 1}, 0 SRA/t5 overlap"]
    VAL_Q{"<b>Validation passed?</b>"}
    VAL_ERR([Raise ValueError])
    SPLIT["<b>Split by cluster</b><br/>Official t5 (817/213) or 5-fold (236/64)"]
    STAGE["<b>Select evaluation stage</b><br/>Stage 1: 3-class SYMP | Stage 2: Binary H/L"]
    MODEL["<b>Take next model</b><br/>Dummy, RF-Acc, RF-Bal, LogReg"]
    CV["<b>Select k-mers & 5-fold CV</b><br/>SelectKBest(chi2) in StratifiedGroupKFold"]
    SCORE["<b>Train & score on test</b><br/>Acc, Bal. Acc, Macro F1, HUS/H recall"]
    MORE_M{"<b>More models?</b>"}
    VIZ["<b>Visualize & interpret</b><br/>Accuracy, confusion matrix, Top 15 k-mers"]
    MORE_S{"<b>More stages?</b>"}
    COMP["<b>Compare stages</b><br/>3-class vs. binary gain summary"]
    EXPORT[/"<b>Export results</b><br/>CSVs, cleaning logs & PNG plots in results/"/]
    END([End])

    START --> LOAD
    LOAD --> VAL
    VAL --> VAL_Q
    VAL_Q -- No --> VAL_ERR
    VAL_Q -- Yes --> SPLIT
    SPLIT --> STAGE
    STAGE --> MODEL
    MODEL --> CV
    CV --> SCORE
    SCORE --> MORE_M
    MORE_M -- "Yes (inner loop: 4 models)" --> MODEL
    MORE_M -- No --> VIZ
    VIZ --> MORE_S
    MORE_S -- "Yes (outer loop: 2 stages)" --> STAGE
    MORE_S -- No --> COMP
    COMP --> EXPORT
    EXPORT --> END

    classDef startEnd fill:#efefef,stroke:#bdbdbd,color:#333333,stroke-width:1px
    classDef io fill:#dff2ea,stroke:#78b89e,color:#166549,stroke-width:1px
    classDef process fill:#ecebff,stroke:#aca7e8,color:#3a3194,stroke-width:1px
    classDef decision fill:#ecebff,stroke:#d6d3f5,color:#3a3194,stroke-width:1px

    class START,END,VAL_ERR startEnd
    class LOAD,EXPORT io
    class VAL,SPLIT,STAGE,MODEL,CV,SCORE,VIZ,COMP process
    class VAL_Q,MORE_M,MORE_S decision
```

</details>

---

## 6. Models and Methodology Details
| Component | Implementation | Purpose |
| :--- | :--- | :--- |
| **Validate & Clean** | `validate_and_clean_data()` / `validate_and_clean_sim_data()` | Operates on `.copy()` tables (keeping `data/` read-only), strips whitespace, verifies schema, `{0, 1}` values, 100% ID alignment, and 0 train/test `SRA` and `t5` overlap, then exports cleaning logs. |
| **Leakage Prevention** | Official `t5`-isolated split (`817` / `213`) + inner `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` grouped by `t5` (`group` in simulation) | Guarantees isolates from the same phylogenetic cluster never cross between training and test or CV folds. |
| **Feature Selection** | `SelectKBest(chi2, k=min(100, X.shape[1]))` (`k=50` in simulation) inside `make_pipeline()` | Filters high-dimensional binary k-mer matrices using only training-fold statistics. |
| **Majority Baseline** | `DummyClassifier(strategy="most_frequent", random_state=42)` | Establishes the minimum no-skill performance floor. |
| **Primary Model (Default)** | `RandomForestClassifier(n_estimators=200, random_state=42)` | Ensemble tree model robust to non-linear k-mer interactions. |
| **Primary Model (Weighted)** | `RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42)` | Tests whether inverse class weighting improves minority-class and high-risk screening performance. |
| **Linear Baseline** | `LogisticRegression(max_iter=1000, random_state=42)` | Provides a linear reference model (as used in Paganini et al., 2025). |
| **Explainability** | `rf.feature_importances_` (Gini Importance) | Ranks the top 15 sequence k-mers per stage, exporting full DNA sequences to CSV and readable labels to PNG plots. |

---

## 7. Experimental Results

### Experiment A: Real *E. coli* O157:H7 Two-Stage Evaluation (`src/train_rf.py`)
Executed on the real *E. coli* O157:H7 dataset (`jpaganini/rf_0157`: `1,030` isolates × `1,665` MUVR k-mers; `817` train / `213` test; `627` unique `t5` clusters — `508` train, `119` test, `0` overlap).

- **Validation & Cleaning Log (`results/rf_cleaning_log.csv`):** `rows_in = 1030`, `rows_out = 1030`, `duplicates_removed = 0`, `missing_found = 0`, `non_binary_flagged = 0`, `validation_passed = True`.

#### Stage 1 — 3-Class Clinical Outcome (`SYMP`: `BD`, `D`, `HUS`)
*(From `results/rf_3class_metrics.csv`; Train: `BD=476, D=306, HUS=35` | Test: `BD=123, D=81, HUS=9`)*

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro Precision | Macro Recall | Macro F1 | `HUS` Recall | `HUS` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.583 ± 0.000 | 0.577 | 0.333 | 0.192 | 0.333 | 0.244 | 0.000 | 0.000 |
| **RF-Accuracy (Default)** | **0.656 ± 0.035** | **0.695** | **0.457** | **0.475** | **0.457** | **0.455** | **0.000** | **0.000** |
| **RF-Balanced (Weighted)** | **0.606 ± 0.029** | **0.648** | **0.500** | **0.503** | **0.500** | **0.494** | **0.222** | **0.174** |
| Logistic Regression | 0.647 ± 0.046 | 0.714 | 0.470 | 0.501 | 0.470 | 0.469 | 0.000 | 0.000 |

![Stage 1 — 3-Class Accuracy Comparison](../results/rf_3class_accuracy_comparison.png)
![Stage 1 — 3-Class Confusion Matrix](../results/rf_3class_confusion_matrix.png)
![Stage 1 — 3-Class Top 15 Predictive K-mer Features](../results/rf_3class_top15_features.png)

#### Stage 2 — Binary Risk Assessment (`SYMP H/L`: `H = BD + HUS` vs. `L = D`)
*(From `results/rf_binary_metrics.csv`; Train: `H=511, L=306` | Test: `H=132, L=81`)*

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro Precision | Macro Recall | Macro F1 | High-Risk `H` Recall | High-Risk `H` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.625 ± 0.002 | 0.620 | 0.500 | 0.310 | 0.500 | 0.383 | 1.000 | 0.765 |
| RF-Accuracy (Default) | 0.688 ± 0.020 | 0.695 | 0.623 | 0.706 | 0.623 | 0.617 | 0.924 | 0.790 |
| **RF-Balanced (Weighted)** | **0.700 ± 0.019** | **0.765** | **0.744** | **0.752** | **0.744** | **0.747** | **0.833** | **0.815** |
| Logistic Regression | 0.692 ± 0.019 | 0.695 | 0.623 | 0.706 | 0.623 | 0.617 | 0.924 | 0.790 |

![Stage 2 — Binary Accuracy Comparison](../results/rf_binary_accuracy_comparison.png)
![Stage 2 — Binary Confusion Matrix](../results/rf_binary_confusion_matrix.png)
![Stage 2 — Binary Top 15 Predictive K-mer Features](../results/rf_binary_top15_features.png)

#### Cross-Stage Comparison (`results/rf_3class_vs_binary_summary.csv`)
| Model | 3-Class Test Acc | Binary Test Acc | Test Acc Gain | 3-Class Bal. Acc | Binary Bal. Acc | Bal. Acc Gain | 3-Class Macro F1 | Binary Macro F1 | Macro F1 Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.577 | 0.620 | +0.043 | 0.333 | 0.500 | +0.167 | 0.244 | 0.383 | +0.139 |
| RF-Accuracy (Default) | 0.695 | 0.695 | +0.000 | 0.457 | 0.623 | +0.166 | 0.455 | 0.617 | +0.162 |
| **RF-Balanced (Weighted)** | **0.648** | **0.765** | **+0.117** | **0.500** | **0.744** | **+0.244** | **0.494** | **0.747** | **+0.253** |
| Logistic Regression | 0.714 | 0.695 | -0.019 | 0.470 | 0.623 | +0.153 | 0.469 | 0.617 | +0.148 |

#### Evaluation Metric Definitions & Formulas

1. **Test Accuracy (`Test Acc`):**

$$
\text{Test Accuracy} = \frac{\text{Number of Correctly Predicted Test Samples}}{\text{Total Test Samples}} = \frac{\sum_{c=1}^{K} TP_c}{N_{\text{test}}}
$$

   - Sample-weighted overall correctness across the held-out test set, which can be dominated by majority classes.

2. **Balanced Accuracy (`Bal. Acc`, equivalent to `Macro Recall`):**

$$
\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}, \qquad \text{Balanced Accuracy} = \frac{1}{K} \sum_{c=1}^{K} \text{Recall}_c
$$

   - Unweighted arithmetic mean of per-class recall across all $K$ classes, giving every class equal weight $1/K$ regardless of sample count.

3. **Macro F1:**

$$
\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}, \qquad F1_c = \frac{2 \times \text{Precision}_c \times \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}, \qquad \text{Macro F1} = \frac{1}{K} \sum_{c=1}^{K} F1_c
$$

   - Unweighted arithmetic mean of per-class F1 scores, ensuring rare-class failures (such as `0/9` `HUS` recall in Stage 1) are not masked by majority-class accuracy.

---

### Experiment B: AI Simulation Experiment (`src/simulate_rf.py`)
Simulated `300` *E. coli* O157:H7 isolates (`400` binary k-mer features, `60` phylogenetic clusters; `236` train / `64` test) across three clinical outcome classes (`BD=188`, `D=96`, `HUS=16`) modeled after Paganini et al. (2025) (benchmark RF test accuracy = `0.737`).

- **Validation & Cleaning Log (`results/sim_cleaning_log.csv`):** `rows_in = 300`, `rows_out = 300`, `duplicates_removed = 0`, `missing_found = 0`, `non_binary_flagged = 0`, `validation_passed = True`.
- **Planted Signal Recovery (`results/sim_top15_features.csv`):** **15 / 15** top-ranked RF Gini features are true `Planted Outcome Signal` k-mers (`kmer_010` at `0.066745` down to `kmer_011` at `0.023179`), with **0** `Lineage Confounder` and **0** `Background Noise` k-mers in the Top 15.
- **Rare-Class Bottleneck (`HUS`):** Despite `0.875` overall held-out test accuracy for `RF-Accuracy (Default)`, all **0 / 4** held-out `HUS` test isolates are missed (Balanced Accuracy = `0.603`), directly foreshadowing the real-data Stage 1 `HUS` bottleneck.

| Model | 5-Fold Group CV Acc (Mean ± SD) | Held-out Test Acc | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Baseline | 0.631 ± 0.020 | 0.609 | 0.333 | 0.203 | 0.333 | 0.252 |
| Logistic Regression | 0.835 ± 0.049 | 0.875 | 0.611 | 0.597 | 0.611 | 0.602 |
| **RF-Accuracy (Default)** | **0.830 ± 0.064** | **0.875** | **0.603** | **0.610** | **0.603** | **0.601** |
| **RF-Balanced (Weighted)** | **0.839 ± 0.047** | **0.859** | **0.609** | **0.574** | **0.609** | **0.591** |

![Simulation Accuracy Comparison](../results/sim_accuracy_comparison.png)
![Simulation Confusion Matrix](../results/sim_confusion_matrix.png)
![Simulation Top 15 Predictive K-mer Features](../results/sim_top15_features.png)

---

### Key Findings & Two-Stage Rationale
- **Stage 1 Reproduces the Rare-Class Bottleneck (`HUS`):** On the real 3-class `SYMP` task, `RF-Accuracy` (`0.695` test accuracy) and `Logistic Regression` (`0.714`) beat the majority baseline (`0.577`), but both record **0 / 9 `HUS` recall (`0.000`)** because `HUS` accounts for only `35` training and `9` test isolates. Class weighting (`RF-Balanced`) partially recovers `HUS` recall (`0.222`, Balanced Accuracy `0.500`), matching the **0 / 4 `HUS`** rare-class blind spot first exposed in `src/simulate_rf.py`.
- **Stage 2 Delivers Clinically Actionable High/Low Risk Screening:** Consolidating severe outcomes (`BD + HUS`) into High Risk (`H`) versus Diarrhea (`D`) as Low Risk (`L`) on the exact same features and `t5`-isolated split yields substantial gains across every balanced metric. `RF-Balanced (Weighted)` reaches **`0.765` held-out test accuracy**, **`0.744` Balanced Accuracy** (`+0.244`), **`0.747` Macro F1** (`+0.253`), and **`0.833` High-Risk `H` recall** (`0.815` F1) with low CV variance (`0.700 ± 0.019`).
- **True Phylogenetic Blocking & Signal Recovery:** With `627` multi-isolate `t5` clusters (`508` train / `119` test, `0` overlap) in the real dataset and **15 / 15** planted signal k-mer recovery in the simulation, both pipelines confirm leakage-free, interpretable sequence-feature modeling.

---

## 8. Current Progress & Next Steps
- [x] Literature review and benchmark paper selection (Paganini et al., 2025).
- [x] Real *E. coli* O157:H7 dataset (`jpaganini/rf_0157`, `1,030 × 1,665` k-mers) integrated read-only into `data/`.
- [x] Two-stage leakage-free evaluation (Stage 1: 3-class `SYMP` → Stage 2: binary `SYMP H/L`) implemented with cleaning log and side-by-side comparison summary (`src/train_rf.py`).
- [x] AI simulation experiment maintained intact with 15/15 planted signal vs. confounder feature importance analysis (`src/simulate_rf.py`).
- [x] Automated `pytest` unit test suite, `ruff` linting/formatting, pinned `requirements.txt`, and `AI_USE_LOG.md` draft completed.
- [ ] Consultation and verification meeting with assigned stakeholders (Dr Haslina / Dr Chan) and complete member names, matric numbers, and signatures in `AI_USE_LOG.md`.

---

## 9. References
1. Paganini, J.A., Khatun, S., McAteer, S., Cowley, L., Greig, D.R., Gally, D.L., Jenkins, C. and Dallman, T.J. (2025). Predicting clinical outcome of *Escherichia coli* O157:H7 infections using explainable machine learning. *Microbial Genomics*, 11(12), 001591.
2. Tran, H., Berke, O., Ricker, N. and Poljak, Z. (2025). Evaluating machine learning approaches for host prediction using H3 influenza genomic data. *PLOS ONE*, 20(11), e0336142.
3. Moeckel, C., Mareboina, M., Konnaris, M.A., Chan, C.S.Y., Mouratidis, I., Montgomery, A., Chantzi, N., Pavlopoulos, G.A. and Georgakopoulos-Soares, I. (2024). A survey of k-mer methods and applications in bioinformatics. *Computational and Structural Biotechnology Journal*, 23, pp. 2289–2303.
4. Kaya, D.E., Ülgen, E., Kocagöz, A.S. and Sezerman, O.U. (2023). A comparison of various feature extraction and machine learning methods for antimicrobial resistance prediction in *Streptococcus pneumoniae*. *Frontiers in Antibiotics*, 2, 1126468.
5. Allen, J.P., Snitkin, E., Pincus, N.B. and Hauser, A.R. (2021). Forest and trees: exploring bacterial virulence with genome-wide association studies and machine learning. *Trends in Microbiology*, 29(7), pp. 621–633.
6. Kapoor, S. and Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. *Patterns*, 4(9), 100804.
