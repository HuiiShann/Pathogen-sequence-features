# AI Use Log — SECB3203 Group 11 (Pathogen Sequence Features)

## 1. Project & Declaration Metadata
- **Course:** SECB3203 Programming for Bioinformatics
- **Group:** Group 11 — Pathogen Sequence Features
- **Repository:** `Pathogen-sequence-features`
- **Academic Integrity Statement:** Generative AI tools were used as programming, testing, and documentation assistants. All code, validation checks, metrics, and biological interpretations were executed, audited, and verified locally by the team against the read-only source datasets and automated test suite.

---

## 2. Log of Generative AI Assistance

| # | Area / Task | Files Touched | How AI Assisted | Team Verification Performed |
| :-: | :--- | :--- | :--- | :--- |
| 1 | Leakage-Free ML Pipeline Design | `src/train_rf.py`, `src/simulate_rf.py` | Helped structure the 7-stage pipeline (`Load -> Validate -> Clean -> Analyze -> Visualize -> Interpret -> Export`) using `StratifiedGroupKFold` grouped by phylogenetic cluster (`t5` / `group`) and in-fold `make_pipeline(SelectKBest(chi2, ...), Model)` to prevent data leakage. | Verified unfitted `SelectKBest` inside `Pipeline` via unit tests; confirmed 0 train/test cluster overlap. |
| 2 | AI Simulation Experiment | `src/simulate_rf.py`, `results/sim_*` | Assisted in building the deterministic synthetic STEC O157:H7 generator (`300` isolates × `400` binary k-mers, `60` clusters, planted outcome signals vs. lineage confounders vs. noise) and evaluation/plotting scripts. | Executed `python src/simulate_rf.py`; verified `results/sim_metrics.csv`, `sim_cleaning_log.csv`, 15/15 planted signal recovery, and the `0/4` `HUS` bottleneck. |
| 3 | Two-Stage *E. coli* O157:H7 Migration | `src/train_rf.py`, `results/rf_3class_*`, `results/rf_binary_*`, `results/rf_3class_vs_binary_summary.csv`, `results/rf_cleaning_log.csv` | Assisted in migrating from the Phase 1 test set to the real *E. coli* O157:H7 dataset (`jpaganini/rf_0157`: `1,030 × 1,665` MUVR k-mers, R-style `index_col=0` loading), enforcing strict train/test `SRA` and `t5` zero-overlap validation, and running Stage 1 (`SYMP`) and Stage 2 (`SYMP H/L`) via a shared `evaluate_stage()` function. | Executed `python src/train_rf.py`; inspected all generated CSVs and PNGs; confirmed raw `data/` files remained read-only (SHA-256 unchanged). |
| 4 | Automated Unit Tests & Code Quality | `tests/test_pipeline.py`, `pyproject.toml` | Assisted in writing `pytest` tests covering R-style index loading, SHA-256 read-only checks, whitespace/null/duplicate cleaning, cleaning idempotency, input immutability, boundary `ValueError` assertions (`t5` overlap, `SRA` overlap, missing IDs/columns, non-binary `{0, 1}` values), and leakage-free `Pipeline` structure. | Ran `pytest -q` (10/10 passed), `ruff check .` (0 errors), and `ruff format --check .` (all files formatted). |
| 5 | Documentation, Flowchart & Consistency Audit | `docs/project_overview.md`, `docs/pipeline_flowchart.mmd`, `README.md`, `AI_USE_LOG.md` | Assisted in drafting and syncing the Mermaid flowchart, Input/Process/Output comparison table, exact CSV metric tables, and running a full repository consistency audit for broken links and metric discrepancies. | Verified Mermaid verbatim sync, exact 3-decimal CSV tally across all tables, and 0 broken image links in `docs/project_overview.md` and `README.md`. |

---

## 3. Team Member Verification & Sign-Off

| Role | Full Name | Matric No. | Signature | Date |
| :--- | :--- | :--- | :--- | :--- |
| Member 1 | `[TO BE FILLED: Name / Matric No. / Signature]` | `[TO BE FILLED: Matric No.]` | `[TO BE FILLED: Signature]` | `[TO BE FILLED: Date]` |
| Member 2 | `[TO BE FILLED: Name / Matric No. / Signature]` | `[TO BE FILLED: Matric No.]` | `[TO BE FILLED: Signature]` | `[TO BE FILLED: Date]` |
