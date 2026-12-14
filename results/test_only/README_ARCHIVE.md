# Archived CPU Heuristic Pipeline Validation Runs (`test_only_mode`)

This directory contains legacy outputs moved out of `results/raw/`, `results/tables/`, and `results/figures/` from the initial October 2026 commit (`4606f28`).

- **Inference Mode:** `test_only_mode` (`model_loaded=false`, deterministic word-overlap/regex heuristic, **NOT** genuine `BioMistral-7B` inference).
- **Sample Size:** `N=50` per seed (with 13 leaked unit-test records in `seed=42`, plus MedMCQA/PubMedQA validation data leakage fixed in v2.1.0).
- **Status:** Retained strictly as quarantined pipeline-validation reference only. Never mix these files into genuine `results/raw/` statistical analyses or reports.
