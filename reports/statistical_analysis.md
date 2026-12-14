# Statistical Analysis Plan and Methodology

**Project:** Reasoning-Depth Budgets for Knowledge-Graph-Grounded Biomedical Reasoning  
**Implementation:** [`src/shared/metrics.py`](../src/shared/metrics.py) & [`src/evaluation/statistical_analysis.py`](../src/evaluation/statistical_analysis.py)

---

## 1. Accuracy & Uncertainty Estimation

- **Exact-Match Accuracy:**
  - MedMCQA: case-insensitive exact match over `{A, B, C, D}`.
  - PubMedQA: case-insensitive exact match over `{yes, no, maybe}`.
  - Failed inferences (`error_status == True`) and unextracted outputs (`predicted_answer is None`) are counted explicitly and scored `0` in overall accuracy, while also reporting `accuracy_on_valid` separately.
- **95% Wilson Score Confidence Intervals:**
  - Computed via `calculate_wilson_score_interval(successes, total, confidence=0.95)`.
  - **Aggregation Assumption:** Cross-seed confidence intervals are **never** formed by averaging per-seed CI bounds. Instead, `confidence_intervals.csv` deduplicates repeated evaluations by `question_id` within each `(dataset, method, depth)` cell so every unique question contributes one independent Bernoulli observation ($n_{\text{unique}}$), alongside `seed_mean_accuracy` and `seed_std_accuracy` across the three seeds (`42, 123, 999`).

---

## 2. Paired Hypothesis Testing & Multiple-Comparison Correction

- **Paired McNemar Test (with Edwards Continuity Correction):**
  - Every graph method (`biomedkai`, `kragen`, `hypergraph_rag`) is compared against `flat_control` on the exact intersection of matching `question_id`s per `(dataset, depth)`.
  - To prevent pseudoreplication across overlapping seed subsets, comparisons in `statistical_tests.csv` deduplicate by unique `question_id` per `(dataset, depth)`.
  - Reported quantities: `n_paired_questions`, `both_correct`, `method_only` ($b$), `control_only` ($c$), `both_incorrect`, `discordant_pairs` ($b+c$), `effect_direction`, Haldane-Anscombe smoothed `odds_ratio`, Cohen's $g$ ($b/(b+c) - 0.5$), McNemar $\chi^2$ statistic, and raw $p$-value.
- **Multiple-Comparison Adjustment (Holm-Bonferroni):**
  - Across all 18 `(dataset × depth × graph_method)` comparisons (2 datasets × 3 depths × 3 graph methods), step-down Holm-Bonferroni adjusted $p$-values (`holm_adjusted_p_value`) are calculated to control the family-wise error rate at $\alpha = 0.05$.

---

## 3. Reasoning-Depth Scaling & Cost Metrics

- **Depth Scaling:**
  - $\Delta(1 \to 2) = \text{Acc}(d=2) - \text{Acc}(d=1)$
  - $\Delta(2 \to 3) = \text{Acc}(d=3) - \text{Acc}(d=2)$
  - Ordinary least-squares regression slope across $d \in \{1, 2, 3\}$.
- **Computational Cost:**
  - Mean, median, and standard deviation (`ddof=1`) of total wall-clock latency, retrieval latency, LLM generation latency, prompt tokens, completion tokens, and total tokens.
  - Efficiency ratios: `tokens_per_correct_answer` and `seconds_per_correct_answer`.

---

## 4. Empirical Status

- **Genuine Milestone 6 Statistical Findings:** **Pending.** Genuine `BioMistral-7B` execution is currently blocked on the local 7.69 GB RAM CPU-only laptop (see [`reports/code_audit.md`](code_audit.md) and [`reports/experiment_report.md`](experiment_report.md)).
- The complete statistical and plotting pipeline (`src/evaluation/statistical_analysis.py`) has been verified end-to-end via automated integration tests ([`tests/test_statistical_pipeline.py`](../tests/test_statistical_pipeline.py)) producing all 8 summary CSVs, `question_level_results.csv`, and all 10 PNG+PDF figures.
